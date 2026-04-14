#!/usr/bin/env python3
from __future__ import annotations   # Annotationen lazy → kein NameError bei optionalen Imports
"""
forecast_executor.py  -  ForecastTrader Execution Layer
========================================================
Liest forecast_signals.json und führt Trades auf IBKR ForecastEx aus.

Sicherheitsregeln:
  EXECUTE:          Positionsgröße <= 150€  → autonome Ausführung
  PENDING_APPROVAL: Positionsgröße >  150€  → manuelle Bestätigung ('y'/'n')
  Edge < 10%:       Kein Trade

Excel-Export (forecast_trades.xlsx) — GETRENNT von trading_stats.xlsx:
  Sheet "Trades {datum}"       — alle ausgeführten Trades inkl. Markt-Prob vs AI-Prob
  Sheet "Kalibrierung {datum}" — Edge-Verteilung & AI-Prob vs Markt-Prob Analyse
  Sheet "KPIs {datum}"         — Tages-KPIs (Win-Rate, Profit-Factor, Avg-Edge)
  Sheet "Equity {datum}"       — kumulativer Kontostand & P&L-Kurve

Pakete: pip install ib_insync openpyxl
"""

import sys, os
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import asyncio, json, datetime, shutil, math, statistics
from pathlib import Path
from typing import Any

# ── Paper-Mode Config ─────────────────────────────────────────────────────────
try:
    from config import PAPER_MODE, EUR_USD_FALLBACK as _EUR_USD_CFG
except ImportError:
    PAPER_MODE       = False
    _EUR_USD_CFG     = 1.08

if not PAPER_MODE:
    try:
        from ib_insync import IB, Contract, Forex, LimitOrder, util
        util.patchAsyncio()
    except ImportError:
        print("[ERROR] pip install ib_insync")
        sys.exit(1)
else:
    IB = None  # type: ignore
    try:
        import paper_broker as _pb
        import market_data as _md
    except ImportError as e:
        print(f"[ERROR] paper_broker/market_data: {e}")
        sys.exit(1)

# ── Konfiguration ──────────────────────────────────────────────────────────────
IBKR_HOST           = "127.0.0.1"
IBKR_PORT           = 7497
CLIENT_ID           = 31
FORECAST_SIGNALS    = Path("forecast_signals.json")
SHUTDOWN_FLAG       = Path("shutdown.flag")
EXCEL_PATH          = Path("forecast_trades.xlsx")       # Strikt getrennt von trading_stats.xlsx
CONFIDENCE_MIN      = 0.75
AUTOPILOT_LIMIT_EUR = 150.0
POLL_S              = 3.0
EUR_USD_FALLBACK    = _EUR_USD_CFG if PAPER_MODE else 1.08
RECONNECT_DELAY_S   = 30

# ── In-Memory Trade-Log (täglich) ─────────────────────────────────────────────
# Wird bei jedem ausgeführten Trade befüllt; Export on shutdown / 22:00 CET
_forecast_trades: list[dict]  = []   # Trades des Tages
_equity_log:      list[dict]  = []   # Equity-Snapshots nach jedem Trade
_equity_start:    float       = 0.0
_daily_export_done: bool      = False

# ── State ──────────────────────────────────────────────────────────────────────
_last_mtime:       float       = 0.0
_ib:               "IB | None" = None
_pending_approval: list[dict]  = []


# ── Zeithelfer ─────────────────────────────────────────────────────────────────
def _ts() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]

def _now_cet() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=1)

def _is_eod() -> bool:
    """True ab 22:00 CET."""
    n = _now_cet()
    return n.weekday() < 5 and n.hour >= 22


# ── Logging (Console + Audit-TXT) ─────────────────────────────────────────────
def _audit_path() -> Path:
    return Path(f"forecast_audit_{_now_cet().strftime('%Y-%m-%d')}.txt")

def _log(tag: str, msg: str) -> None:
    line = f"[{_ts()}] [{tag}] {msg}"
    print(line)
    try:
        with open(_audit_path(), "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


# ── File I/O ───────────────────────────────────────────────────────────────────
def _atomic_write(path: Path, data: list | dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.move(str(tmp), str(path))

def _load_signals() -> list[dict]:
    if not FORECAST_SIGNALS.exists():
        return []
    try:
        return json.loads(FORECAST_SIGNALS.read_text(encoding="utf-8"))
    except Exception:
        return []

def _mark_confirmed(contract_id: int, order_id: int, status: str) -> None:
    signals = _load_signals()
    for s in signals:
        if s.get("contract_id") == contract_id:
            s["confirmed"]   = True
            s["order_id"]    = order_id
            s["exec_status"] = status
            s["exec_time"]   = datetime.datetime.now().isoformat()
    _atomic_write(FORECAST_SIGNALS, signals)


# ── Trade-Log Eintrag ──────────────────────────────────────────────────────────
def _record_trade(sig: dict, order_id: int, exec_status: str, eur_usd: float) -> None:
    """
    Schreibt einen ausgeführten Trade in _forecast_trades (In-Memory).
    Enthält Markt-Prob, AI-Prob und Edge für spätere Kalibrierungsanalyse.
    """
    global _equity_log, _equity_start

    mkt_prob   = float(sig.get("market_prob", 0))
    ai_prob    = float(sig.get("ai_prob", 0))
    edge       = float(sig.get("edge", 0))
    action     = sig.get("action", "?")
    qty        = int(sig.get("qty", 0))
    lmt        = float(sig.get("limit_price", 0))
    size_eur   = float(sig.get("position_size_eur", 0))
    confidence = float(sig.get("confidence", 0))

    # Kosten dieser Position (was wir zahlen um den Kontrakt zu halten)
    cost_per_unit = mkt_prob if action == "BUY" else (1.0 - mkt_prob)
    cost_usd      = cost_per_unit * qty
    cost_eur      = cost_usd / eur_usd

    # Max-Gewinn wenn Event eintritt (für BUY) bzw. nicht eintritt (für SELL)
    max_profit_usd  = (1.0 - mkt_prob) * qty if action == "BUY" else mkt_prob * qty
    max_profit_eur  = max_profit_usd / eur_usd

    # Implizierter Erwartungswert aus AI-Sicht
    if action == "BUY":
        ev_eur = (ai_prob * max_profit_eur) - ((1.0 - ai_prob) * cost_eur)
    else:
        ev_eur = ((1.0 - ai_prob) * max_profit_eur) - (ai_prob * cost_eur)

    trade = {
        "zeit":             _now_cet().strftime("%H:%M:%S"),
        "datum":            _now_cet().strftime("%Y-%m-%d"),
        "description":      sig.get("description", "?"),
        "expiry":           sig.get("expiry", "?"),
        "action":           action,
        "qty":              qty,
        "limit_price":      round(lmt, 4),
        "market_prob":      round(mkt_prob, 4),
        "ai_prob":          round(ai_prob, 4),
        "edge":             round(edge, 4),
        "cost_eur":         round(cost_eur, 2),
        "max_profit_eur":   round(max_profit_eur, 2),
        "ev_eur":           round(ev_eur, 2),
        "position_size_eur": round(size_eur, 2),
        "confidence":       round(confidence, 3),
        "order_id":         order_id,
        "exec_status":      exec_status,
        "contract_id":      sig.get("contract_id"),
        "reasoning":        sig.get("reasoning", ""),
        # Outcome wird nachträglich befüllt (None = noch offen)
        "outcome":          None,   # True/False nach Event-Eintreten
        "realized_pnl_eur": None,   # Wird von IBKR nach Settlement befüllt
    }

    _forecast_trades.append(trade)

    # Equity-Snapshot (kumulativer Erwartungswert als Proxy bis Settlement)
    cum_ev = sum(t.get("ev_eur", 0) for t in _forecast_trades)
    _equity_log.append({
        "zeit":       trade["zeit"],
        "cum_ev_eur": round(cum_ev, 2),
        "n_trades":   len(_forecast_trades),
    })

    _log(
        "TRADE-LOG",
        f"{trade['description'][:40]}  {action}  "
        f"mkt={mkt_prob:.3f}  ai={ai_prob:.3f}  edge={edge:+.3f}  "
        f"cost={cost_eur:.2f}EUR  ev={ev_eur:+.2f}EUR  conf={confidence:.0%}"
    )


# ── KPI-Berechnung ─────────────────────────────────────────────────────────────
def _calc_kpis() -> dict:
    trades = _forecast_trades
    if not trades:
        return {
            "total_trades": 0, "total_cost_eur": 0.0, "total_ev_eur": 0.0,
            "avg_edge": 0.0, "avg_ai_prob": 0.0, "avg_mkt_prob": 0.0,
            "avg_confidence": 0.0, "buy_count": 0, "sell_count": 0,
            "max_edge": 0.0, "min_edge": 0.0,
            "high_conf_trades": 0, "edge_gt_20pct": 0,
            "mdd": 0.0, "mdd_pct": 0.0,
            "sharpe_ratio": 0.0, "sharpe_label": "N/A",
        }

    edges      = [t["edge"] for t in trades]
    ai_probs   = [t["ai_prob"] for t in trades]
    mkt_probs  = [t["market_prob"] for t in trades]
    confs      = [t["confidence"] for t in trades]
    costs      = [t["cost_eur"] for t in trades]
    evs        = [t["ev_eur"] for t in trades]
    buys       = sum(1 for t in trades if t["action"] == "BUY")
    sells      = len(trades) - buys

    # ── MDD aus kumulativem Erwartungswert (EV als Proxy-P&L) ──────────────────
    cum_evs = [e.get("cum_ev_eur", 0.0) for e in _equity_log]
    mdd = 0.0
    if cum_evs:
        peak = cum_evs[0]
        for ev in cum_evs:
            if ev > peak:
                peak = ev
            dd = peak - ev
            if dd > mdd:
                mdd = dd
    total_cost = sum(costs)
    mdd_pct = round(mdd / total_cost * 100, 2) if total_cost > 0 else 0.0

    # ── Sharpe Ratio (annualisiert, rf=0%, basiert auf EV/Trade als Proxy-P&L) ─
    sharpe = 0.0
    if len(evs) >= 2:
        std_ev = statistics.stdev(evs)
        if std_ev > 0:
            sharpe = round(statistics.mean(evs) / std_ev * math.sqrt(252), 3)

    if sharpe >= 2.0:    sharpe_label = "Exzellent (>2.0)"
    elif sharpe >= 1.0:  sharpe_label = "Gut (1.0-2.0)"
    elif sharpe >= 0.0:  sharpe_label = "Moderat (0-1.0)"
    else:                sharpe_label = "Negativ (<0)"

    return {
        "total_trades":    len(trades),
        "total_cost_eur":  round(total_cost, 2),
        "total_ev_eur":    round(sum(evs), 2),
        "avg_edge":        round(sum(edges) / len(edges), 4),
        "avg_ai_prob":     round(sum(ai_probs) / len(ai_probs), 4),
        "avg_mkt_prob":    round(sum(mkt_probs) / len(mkt_probs), 4),
        "avg_confidence":  round(sum(confs) / len(confs), 3),
        "buy_count":       buys,
        "sell_count":      sells,
        "max_edge":        round(max(abs(e) for e in edges), 4),
        "min_edge":        round(min(abs(e) for e in edges), 4),
        "high_conf_trades": sum(1 for c in confs if c >= 0.90),
        "edge_gt_20pct":   sum(1 for e in edges if abs(e) >= 0.20),
        "mdd":             round(mdd, 2),
        "mdd_pct":         mdd_pct,
        "sharpe_ratio":    sharpe,
        "sharpe_label":    sharpe_label,
    }


# ── Excel-Export ───────────────────────────────────────────────────────────────
def export_excel() -> None:
    """
    Erstellt / aktualisiert forecast_trades.xlsx.
    STRIKT GETRENNT von trading_stats.xlsx (Aktien-Log).

    Sheets:
      Trades {datum}       — alle Trades mit Markt-Prob, AI-Prob, Edge
      Kalibrierung {datum} — Wahrscheinlichkeits-Analyse & Edge-Verteilung
      KPIs {datum}         — Tages-Zusammenfassung
      Equity {datum}       — kumulativer Erwartungswert & Chart
    """
    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side, numbers
        from openpyxl.chart import LineChart, BarChart, ScatterChart, Reference, Series
        from openpyxl.chart.series import SeriesLabel
    except ImportError:
        _log("EXCEL", "pip install openpyxl  — Export übersprungen")
        return

    if not _forecast_trades:
        _log("EXCEL", "Keine Trades heute — kein Export")
        return

    date_str = _now_cet().strftime("%Y-%m-%d")

    # Styles
    H_FONT   = Font(bold=True, color="FFFFFF", size=10)
    H_FILL   = PatternFill("solid", fgColor="1A3A5C")     # Dunkelblau (Forecast-Brand)
    H_FILL2  = PatternFill("solid", fgColor="3D1A5C")     # Dunkelviolett für Kalibrierung
    G_FILL   = PatternFill("solid", fgColor="C6EFCE")
    R_FILL   = PatternFill("solid", fgColor="FFC7CE")
    Y_FILL   = PatternFill("solid", fgColor="FFEB9C")
    CENTER   = Alignment(horizontal="center", vertical="center", wrap_text=True)
    LEFT     = Alignment(horizontal="left",   vertical="center", wrap_text=True)
    thin     = Side(style="thin", color="BBBBBB")
    BORDER   = Border(left=thin, right=thin, top=thin, bottom=thin)

    def _hdr(ws, row: int, cols: list[str], fill=None) -> None:
        f = fill or H_FILL
        for col_idx, label in enumerate(cols, start=1):
            c = ws.cell(row=row, column=col_idx, value=label)
            c.font, c.fill, c.alignment, c.border = H_FONT, f, CENTER, BORDER

    def _cell(ws, r: int, c: int, val, fmt: str | None = None,
              fill=None, align=None) -> None:
        cell = ws.cell(row=r, column=c, value=val)
        cell.border = BORDER
        cell.alignment = align or CENTER
        if fmt:
            cell.number_format = fmt
        if fill:
            cell.fill = fill

    def _make_sheet(wb, name: str):
        if name in wb.sheetnames:
            del wb[name]
        return wb.create_sheet(name)

    wb = openpyxl.load_workbook(EXCEL_PATH) if EXCEL_PATH.exists() else openpyxl.Workbook()

    # ══════════════════════════════════════════════════════════════════════════
    # SHEET 1 — Trades
    # ══════════════════════════════════════════════════════════════════════════
    ws1 = _make_sheet(wb, f"Trades {date_str}")

    trade_cols = [
        "Zeit", "Event Contract", "Fälligkeit", "Aktion", "Qty",
        "Markt-Prob", "AI-Prob", "Edge", "Richtigkeit*",
        "Limit-Preis", "Kosten (EUR)", "Max-Gewinn (EUR)", "Erw.-Wert (EUR)",
        "Konfidenz", "OrderID", "Status", "Begründung (KI)",
    ]
    _hdr(ws1, 1, trade_cols)

    for i, t in enumerate(_forecast_trades, start=2):
        edge = t["edge"]
        action = t["action"]

        # "Richtigkeit*" = ob die AI-Richtung mit dem Edge übereinstimmt
        # BUY = AI denkt Wahrscheinlichkeit ist höher als Markt → edge > 0 ✓
        # SELL = AI denkt Wahrscheinlichkeit ist niedriger → edge < 0 ✓
        direction_consistent = (
            (action == "BUY"  and edge > 0) or
            (action == "SELL" and edge < 0)
        )

        edge_fill = G_FILL if abs(edge) >= 0.20 else (Y_FILL if abs(edge) >= 0.10 else None)
        ev_fill   = G_FILL if t["ev_eur"] > 0 else R_FILL

        row_data = [
            (t["zeit"],             None,    None),
            (t["description"],      None,    LEFT),
            (t["expiry"],           None,    CENTER),
            (t["action"],           None,    CENTER),
            (t["qty"],              "#,##0", CENTER),
            (t["market_prob"],      "0.000", CENTER),
            (t["ai_prob"],          "0.000", CENTER),
            (t["edge"],             "+0.000;-0.000", CENTER),
            ("✓" if direction_consistent else "≈",  None,    CENTER),
            (t["limit_price"],      "0.0000", CENTER),
            (t["cost_eur"],         "#,##0.00", CENTER),
            (t["max_profit_eur"],   "#,##0.00", CENTER),
            (t["ev_eur"],           "+#,##0.00;-#,##0.00", CENTER),
            (t["confidence"],       "0%",    CENTER),
            (t["order_id"],         None,    CENTER),
            (t["exec_status"],      None,    CENTER),
            (t["reasoning"][:80],   None,    LEFT),
        ]
        for col_idx, (val, fmt, align) in enumerate(row_data, start=1):
            fill = None
            if col_idx == 8:  fill = edge_fill   # Edge-Spalte farbig
            if col_idx == 13: fill = ev_fill      # Erw.-Wert farbig
            if col_idx == 6:  fill = Y_FILL       # Markt-Prob hervorheben
            if col_idx == 7:  fill = PatternFill("solid", fgColor="D9EAF7")  # AI-Prob
            _cell(ws1, i, col_idx, val, fmt=fmt, fill=fill, align=align)

    # Spaltenbreiten
    widths = [10, 45, 12, 8, 6, 11, 11, 10, 12, 12, 13, 15, 15, 11, 10, 16, 50]
    for idx, w in enumerate(widths, start=1):
        ws1.column_dimensions[ws1.cell(1, idx).column_letter].width = w

    # Fußnote
    ws1.cell(row=len(_forecast_trades) + 3, column=1,
             value="* Richtigkeit: ✓ = AI-Richtung und Edge konsistent | ≈ = neutral | Outcome nach Settlement bekannt")
    ws1.cell(row=len(_forecast_trades) + 3, column=1).font = Font(italic=True, color="666666", size=9)

    # ══════════════════════════════════════════════════════════════════════════
    # SHEET 2 — Kalibrierung (AI-Prob vs Markt-Prob Analyse)
    # ══════════════════════════════════════════════════════════════════════════
    ws2 = _make_sheet(wb, f"Kalibrierung {date_str}")

    # Abschnitt A: Wahrscheinlichkeits-Vergleich
    _hdr(ws2, 1, ["Kalibrierungs-Analyse: Markt-Prob vs AI-Prob"], fill=H_FILL2)
    ws2.merge_cells(f"A1:H1")

    detail_cols = [
        "Event", "Markt-Prob", "AI-Prob", "Edge (AI-Mkt)",
        "Edge Abs.", "Edge-Kategorie", "Aktion", "Konfidenz",
    ]
    _hdr(ws2, 2, detail_cols, fill=H_FILL2)

    edge_categories = {"<10%": 0, "10-20%": 0, "20-30%": 0, ">30%": 0}

    for i, t in enumerate(_forecast_trades, start=3):
        abs_edge = abs(t["edge"])
        if abs_edge < 0.10:
            cat = "<10%"
        elif abs_edge < 0.20:
            cat = "10-20%"
        elif abs_edge < 0.30:
            cat = "20-30%"
        else:
            cat = ">30%"
        edge_categories[cat] += 1

        cat_fill = {
            "<10%":  Y_FILL,
            "10-20%": PatternFill("solid", fgColor="B8E4FF"),
            "20-30%": PatternFill("solid", fgColor="85CAFF"),
            ">30%":   PatternFill("solid", fgColor="4A90D9"),
        }.get(cat)

        row_vals = [
            (t["description"][:50], None,     LEFT),
            (t["market_prob"],      "0.000",  CENTER),
            (t["ai_prob"],          "0.000",  CENTER),
            (t["edge"],             "+0.000", CENTER),
            (abs_edge,              "0.000",  CENTER),
            (cat,                   None,     CENTER),
            (t["action"],           None,     CENTER),
            (t["confidence"],       "0%",     CENTER),
        ]
        for col_idx, (val, fmt, align) in enumerate(row_vals, start=1):
            fill = cat_fill if col_idx == 6 else None
            if col_idx == 2:
                fill = Y_FILL
            if col_idx == 3:
                fill = PatternFill("solid", fgColor="D9EAF7")
            _cell(ws2, i, col_idx, val, fmt=fmt, fill=fill, align=align)

    # Abschnitt B: Edge-Verteilungs-Zusammenfassung
    summary_row = len(_forecast_trades) + 5
    ws2.cell(row=summary_row, column=1, value="Edge-Verteilung").font = Font(bold=True, size=11)
    _hdr(ws2, summary_row + 1, ["Edge-Kategorie", "Anzahl Trades", "Anteil (%)"], fill=H_FILL2)

    total = len(_forecast_trades) or 1
    for j, (cat, count) in enumerate(edge_categories.items(), start=summary_row + 2):
        ws2.cell(j, 1, cat).border = BORDER
        ws2.cell(j, 2, count).border = BORDER
        ws2.cell(j, 3, round(count / total * 100, 1)).border = BORDER
        ws2.cell(j, 3).number_format = "0.0\"%\""

    # Balken-Chart: Edge-Verteilung
    if sum(edge_categories.values()) > 0:
        chart = BarChart()
        chart.type    = "col"
        chart.title   = f"Edge-Verteilung — {date_str}"
        chart.y_axis.title = "Anzahl Trades"
        chart.x_axis.title = "Edge-Kategorie"
        chart.style   = 10
        chart.width   = 16
        chart.height  = 10
        data_ref = Reference(ws2,
                             min_col=2, min_row=summary_row + 1,
                             max_row=summary_row + 4)
        cats_ref = Reference(ws2,
                             min_col=1, min_row=summary_row + 2,
                             max_row=summary_row + 5)
        chart.add_data(data_ref, titles_from_data=True)
        chart.set_categories(cats_ref)
        ws2.add_chart(chart, "J2")

    # Abschnitt C: AI vs Markt Scatter-Daten
    scatter_row = summary_row + 8
    ws2.cell(scatter_row, 1, "Scatter-Daten: Markt-Prob vs AI-Prob").font = Font(bold=True, size=11)
    _hdr(ws2, scatter_row + 1, ["Markt-Prob", "AI-Prob"], fill=H_FILL2)
    for j, t in enumerate(_forecast_trades, start=scatter_row + 2):
        ws2.cell(j, 1, t["market_prob"]).number_format = "0.000"
        ws2.cell(j, 2, t["ai_prob"]).number_format     = "0.000"
        ws2.cell(j, 1).border = BORDER
        ws2.cell(j, 2).border = BORDER

    # Scatter-Chart
    if len(_forecast_trades) >= 2:
        sc = ScatterChart()
        sc.title   = "Markt-Prob vs AI-Prob"
        sc.style   = 10
        sc.x_axis.title = "Markt-Wahrscheinlichkeit"
        sc.y_axis.title = "AI-Wahrscheinlichkeit"
        sc.x_axis.scaling.min, sc.x_axis.scaling.max = 0.0, 1.0
        sc.y_axis.scaling.min, sc.y_axis.scaling.max = 0.0, 1.0
        sc.width, sc.height = 16, 12

        n = len(_forecast_trades)
        xvals = Reference(ws2, min_col=1, min_row=scatter_row + 2, max_row=scatter_row + 1 + n)
        yvals = Reference(ws2, min_col=2, min_row=scatter_row + 2, max_row=scatter_row + 1 + n)
        series = Series(yvals, xvals, title="AI vs Markt")
        series.marker.symbol = "circle"
        series.marker.size   = 7
        series.graphicalProperties.line.noFill = True
        sc.series.append(series)
        ws2.add_chart(sc, "J14")

    # Spaltenbreiten Sheet 2
    ws2.column_dimensions["A"].width = 50
    for col in ["B", "C", "D", "E", "F", "G", "H"]:
        ws2.column_dimensions[col].width = 12

    # ══════════════════════════════════════════════════════════════════════════
    # SHEET 3 — KPIs
    # ══════════════════════════════════════════════════════════════════════════
    ws3 = _make_sheet(wb, f"KPIs {date_str}")
    kpis = _calc_kpis()

    _hdr(ws3, 1, ["Forecast-KPIs", date_str], fill=H_FILL2)
    ws3.merge_cells("A1:B1")

    kpi_rows = [
        ("── Trades ──────────────────",   None),
        ("Gesamt Trades",                  kpis["total_trades"]),
        ("davon BUY",                      kpis["buy_count"]),
        ("davon SELL",                     kpis["sell_count"]),
        ("Trades mit Edge > 20%",          kpis["edge_gt_20pct"]),
        ("Trades mit Konfidenz > 90%",     kpis["high_conf_trades"]),
        ("",                               None),
        ("── Wahrscheinlichkeiten ────",   None),
        ("Ø Markt-Prob",                   kpis["avg_mkt_prob"]),
        ("Ø AI-Prob",                      kpis["avg_ai_prob"]),
        ("Ø Edge (AI - Markt)",            kpis["avg_edge"]),
        ("Maximaler Edge (abs.)",          kpis["max_edge"]),
        ("Minimaler Edge (abs.)",          kpis["min_edge"]),
        ("",                               None),
        ("── Kapital ─────────────────",   None),
        ("Gesamt eingesetzt (EUR)",        kpis["total_cost_eur"]),
        ("Gesamt Erwartungswert (EUR)",    kpis["total_ev_eur"]),
        ("Ø Konfidenz",                    kpis["avg_confidence"]),
        ("",                               None),
        ("── Risiko (EV-basiert) ──────",   None),
        ("Max Drawdown – MDD (EUR)",        kpis["mdd"]),
        ("MDD als % eingesetztes Kapital",  kpis["mdd_pct"]),
        ("",                               None),
        ("── Sharpe Ratio (ann., rf=0%) ─", None),
        ("Sharpe Ratio",                   kpis["sharpe_ratio"]),
        ("Bewertung",                      kpis["sharpe_label"]),
        ("Berechnungsbasis",               "mean(EV/Trade) / std(EV) × √252"),
        ("Hinweis",                        "EV = AI-gewichteter Proxy-P&L bis Settlement"),
        ("",                               None),
        ("── Hinweis ─────────────────",   None),
        ("Realized P&L",                   "Nach Event-Settlement via IBKR"),
        ("Win-Rate / Profit-Factor",       "Nach Settlement berechenbar"),
        ("Kalibrierung",                   "Siehe Sheet 'Kalibrierung'"),
    ]

    for row_i, (label, val) in enumerate(kpi_rows, start=2):
        ws3.cell(row_i, 1, label).alignment = LEFT
        ws3.cell(row_i, 1).border = BORDER
        cell = ws3.cell(row_i, 2, val)
        cell.border = BORDER
        cell.alignment = CENTER

        # Zahlen-Formate
        if isinstance(val, float):
            if label.startswith("Ø Markt") or label.startswith("Ø AI") or "Edge" in label or "Konfidenz" in label:
                cell.number_format = "0.000"
            elif "EUR" in label:
                cell.number_format = "#,##0.00"
            elif "%" in label:
                cell.number_format = "0.00\"%\""
            elif label == "Sharpe Ratio":
                cell.number_format = "0.000"
                cell.fill = G_FILL if val >= 1.0 else (Y_FILL if val >= 0 else R_FILL)

        if label == "Max Drawdown – MDD (EUR)":
            cell.fill = G_FILL if kpis["mdd_pct"] < 5 else (Y_FILL if kpis["mdd_pct"] < 15 else R_FILL)
            cell.number_format = "#,##0.00"

        # Abschnitts-Überschriften fett
        if str(label).startswith("──"):
            ws3.cell(row_i, 1).font = Font(bold=True, color="1A3A5C")

    ws3.column_dimensions["A"].width = 35
    ws3.column_dimensions["B"].width = 30

    # ══════════════════════════════════════════════════════════════════════════
    # SHEET 4 — Equity (kumulativer Erwartungswert)
    # ══════════════════════════════════════════════════════════════════════════
    ws4 = _make_sheet(wb, f"Equity {date_str}")

    _hdr(ws4, 1, ["Zeit", "Kum. Erwartungswert (EUR)", "Anzahl offene Positionen"], fill=H_FILL2)

    for i, e in enumerate(_equity_log, start=2):
        ws4.cell(i, 1, e.get("zeit", "")).border          = BORDER
        ws4.cell(i, 2, e.get("cum_ev_eur", 0)).border      = BORDER
        ws4.cell(i, 2).number_format                        = "+#,##0.00;-#,##0.00"
        ws4.cell(i, 3, e.get("n_trades", 0)).border         = BORDER

    # Chart: kumulativer Erwartungswert
    if len(_equity_log) >= 2:
        chart = LineChart()
        chart.title        = f"Kumulativer Erwartungswert — {date_str}"
        chart.y_axis.title = "EUR"
        chart.x_axis.title = "Trade #"
        chart.style        = 10
        chart.width        = 22
        chart.height       = 12

        data_ref = Reference(ws4, min_col=2, min_row=1, max_row=len(_equity_log) + 1)
        chart.add_data(data_ref, titles_from_data=True)
        ws4.add_chart(chart, "E2")

    ws4.column_dimensions["A"].width = 12
    ws4.column_dimensions["B"].width = 28
    ws4.column_dimensions["C"].width = 28

    # Hinweis unter der Tabelle
    note_row = len(_equity_log) + 4
    ws4.cell(note_row, 1,
             "Hinweis: 'Erwartungswert' = gewichteter Profit/Loss basierend auf AI-Wahrscheinlichkeit. "
             "Realized P&L nach Event-Settlement via IBKR abrufbar."
             ).font = Font(italic=True, color="666666", size=9)

    # ══════════════════════════════════════════════════════════════════════════
    # Default-Sheet bereinigen & speichern
    # ══════════════════════════════════════════════════════════════════════════
    if "Sheet" in wb.sheetnames and len(wb.sheetnames) > 1:
        del wb["Sheet"]

    # Blatt-Reihenfolge: Trades → Kalibrierung → KPIs → Equity
    desired_order = [
        f"Trades {date_str}",
        f"Kalibrierung {date_str}",
        f"KPIs {date_str}",
        f"Equity {date_str}",
    ]
    existing = [s for s in desired_order if s in wb.sheetnames]
    for idx, name in enumerate(existing):
        wb.move_sheet(name, offset=idx - wb.sheetnames.index(name))

    wb.save(EXCEL_PATH)

    kpis_str = (
        f"Trades:{kpis['total_trades']}  "
        f"Ø-Edge:{kpis['avg_edge']:+.3f}  "
        f"Ø-AI:{kpis['avg_ai_prob']:.3f}  "
        f"Ø-Mkt:{kpis['avg_mkt_prob']:.3f}  "
        f"MDD:{kpis['mdd']:.2f}EUR ({kpis['mdd_pct']:.1f}%)  "
        f"Sharpe:{kpis['sharpe_ratio']:.2f} ({kpis['sharpe_label']})  "
        f"Kosten:{kpis['total_cost_eur']:.2f}EUR"
    )
    _log("EXCEL", f"Gespeichert: {EXCEL_PATH}  |  {kpis_str}")


# ── IBKR: Contract bauen ──────────────────────────────────────────────────────
def _build_contract(sig: dict) -> Contract:
    c = Contract()
    c.conId    = int(sig["contract_id"])
    c.secType  = "FORESCAST"
    c.exchange = "ForecastEx"
    return c


# ── Order platzieren (Paper / IBKR) ──────────────────────────────────────────
async def _place_order(sig: dict, ib, eur_usd: float) -> bool:
    direction = sig["action"]
    qty       = int(sig["qty"])
    lmt_price = round(float(sig["limit_price"]), 4)
    desc      = sig["description"]

    if PAPER_MODE:
        # ForecastEx-Kontrakte haben keinen Yahoo-Ticker — wir simulieren mit lmt_price
        result = await asyncio.to_thread(
            _pb.execute_order,
            sig.get("description", "FORECAST")[:12].replace(" ", "_"),
            "STK",
            direction,
            qty,
            lmt_price,
            "",
            desc[:45],
        )
        if result.get("status") == "REJECTED":
            _log("ORDER-ERR", f"{desc[:45]}: {result.get('error')}")
            return False
        order_id = hash(result.get("time", "0")) & 0x7FFFFFFF
        status   = "PAPER_FILLED"
        _log("ORDER",
             f"[PAPER] {desc[:45]}  {direction}  qty={qty}  price={lmt_price:.4f}  "
             f"fill={result.get('exec_price', lmt_price):.4f}")
        _mark_confirmed(sig["contract_id"], order_id, status)
        _record_trade(sig, order_id, status, eur_usd)
        return True

    try:
        contract = _build_contract(sig)
        await asyncio.to_thread(ib.qualifyContracts, contract)

        order = LimitOrder(
            action=direction,
            totalQuantity=qty,
            lmtPrice=lmt_price,
            tif="GTC",
            outsideRth=False,
        )

        trade    = ib.placeOrder(contract, order)
        await asyncio.sleep(1.0)

        order_id = trade.order.orderId
        status   = trade.orderStatus.status

        _log("ORDER",
             f"{desc[:45]}  {direction}  qty={qty}  lmt={lmt_price:.4f}  "
             f"orderId={order_id}  status={status}")

        _mark_confirmed(sig["contract_id"], order_id, status)
        _record_trade(sig, order_id, status, eur_usd)
        return True

    except Exception as exc:
        _log("ORDER-ERR", f"{desc[:45]}: {exc}")
        return False


# ── Signal-Verarbeitung ────────────────────────────────────────────────────────
async def process_signals(ib: IB, eur_usd: float) -> None:
    global _pending_approval

    signals = _load_signals()
    new_signals = [
        s for s in signals
        if isinstance(s, dict)
        and not s.get("confirmed", False)
        and s.get("action") in ("BUY", "SELL")
        and s.get("status") in ("EXECUTE", "PENDING_APPROVAL")
        and float(s.get("confidence", 0)) >= CONFIDENCE_MIN
        and abs(float(s.get("edge", 0))) >= 0.10
    ]

    for sig in new_signals:
        desc   = sig.get("description", "?")
        status = sig.get("status")
        size   = float(sig.get("position_size_eur", 0))
        edge   = float(sig.get("edge", 0))
        conf   = float(sig.get("confidence", 0))
        action = sig.get("action")
        mkt    = float(sig.get("market_prob", 0))
        ai_p   = float(sig.get("ai_prob", 0))

        if status == "EXECUTE":
            _log("AUTO",
                 f"{desc[:45]}  {action}  edge={edge:+.1%}  "
                 f"mkt={mkt:.3f}  ai={ai_p:.3f}  conf={conf:.0%}  size={size:.0f}EUR")
            await _place_order(sig, ib, eur_usd)

        elif status == "PENDING_APPROVAL":
            already = any(p.get("contract_id") == sig.get("contract_id")
                         for p in _pending_approval)
            if not already:
                _pending_approval.append(sig)
                print(
                    f"\n{'='*60}\n"
                    f"  [MANUELLE FREIGABE ERFORDERLICH]\n"
                    f"  Event:      {desc}\n"
                    f"  Aktion:     {action}\n"
                    f"  Markt-Prob: {mkt:.3f} ({mkt*100:.1f}%)\n"
                    f"  AI-Prob:    {ai_p:.3f} ({ai_p*100:.1f}%)\n"
                    f"  Edge:       {edge:+.1%}\n"
                    f"  Konfidenz:  {conf:.0%}\n"
                    f"  Größe:      {size:.0f} EUR\n"
                    f"  Grund:      {sig.get('reasoning', 'N/A')}\n"
                    f"  → 'y' = bestätigen  |  'n' = ablehnen\n"
                    f"{'='*60}"
                )


async def _handle_manual_approvals(ib: IB, eur_usd: float) -> None:
    global _pending_approval
    if not _pending_approval:
        return
    try:
        import msvcrt
        if msvcrt.kbhit():
            ch = msvcrt.getch()
            if ch.lower() == b"y" and _pending_approval:
                sig = _pending_approval.pop(0)
                _log("MANUAL-OK", f"{sig['description'][:45]}")
                await _place_order(sig, ib, eur_usd)
            elif ch.lower() == b"n" and _pending_approval:
                sig = _pending_approval.pop(0)
                _log("MANUAL-SKIP", f"{sig['description'][:45]}")
                _mark_confirmed(sig["contract_id"], -1, "MANUALLY_REJECTED")
    except ImportError:
        pass


# ── IBKR Verbindung ────────────────────────────────────────────────────────────
def _connect_ibkr_sync() -> "IB | None":
    try:
        ib = IB()
        ib.connect(IBKR_HOST, IBKR_PORT, clientId=CLIENT_ID, readonly=False)
        _log("IBKR", f"Verbunden  Account={ib.managedAccounts()[0]}  clientId={CLIENT_ID}")
        return ib
    except Exception as exc:
        _log("IBKR", f"Verbindung fehlgeschlagen: {exc}")
        return None

def _get_eur_usd_sync(ib: IB) -> float:
    try:
        forex = Forex("EURUSD")
        ib.qualifyContracts(forex)
        t = ib.reqMktData(forex, snapshot=False)
        ib.sleep(1.5)
        rate = t.last or t.close
        ib.cancelMktData(forex)
        return float(rate) if rate and rate > 0 else EUR_USD_FALLBACK
    except Exception:
        return EUR_USD_FALLBACK


# ── Hauptschleife ──────────────────────────────────────────────────────────────
async def main() -> None:
    global _ib, _equity_start, _daily_export_done

    mode_str = "PAPER (Paper-Broker)" if PAPER_MODE else f"LIVE (IBKR {IBKR_HOST}:{IBKR_PORT})"
    print("=" * 64)
    print("  GAMEBREAKING  –  ForecastTrader Executor")
    print(f"  Modus:       {mode_str}")
    print(f"  Autopilot:   <= {AUTOPILOT_LIMIT_EUR:.0f} EUR  |  Min-Edge: 10%  |  Min-Conf: {CONFIDENCE_MIN:.0%}")
    print(f"  Excel:       {EXCEL_PATH}  (getrennt von trading_stats.xlsx)")
    print(f"  Audit-Log:   {_audit_path()}")
    print("=" * 64)

    if PAPER_MODE:
        _ib = None
        summary = _pb.get_summary()
        _equity_start = summary["equity_usd"]
        _log("PAPER", f"Kein IBKR – Paper-Portfolio geladen  Equity={_equity_start:.2f} USD")
        eur_usd = EUR_USD_FALLBACK
    else:
        _ib = await asyncio.to_thread(_connect_ibkr_sync)
        if not _ib:
            _log("FATAL", "Kein IBKR – Executor beendet.")
            return
        eur_usd = await asyncio.to_thread(_get_eur_usd_sync, _ib)
        _log("IBKR", f"EUR/USD = {eur_usd:.4f}")

    _log("INFO", f"Überwache {FORECAST_SIGNALS} alle {POLL_S}s")
    _log("INFO", "Manuelle Freigabe: 'y' = bestätigen  |  'n' = ablehnen")

    while True:
        # Shutdown-Flag → Excel exportieren und beenden
        if SHUTDOWN_FLAG.exists():
            _log("SHUTDOWN", "shutdown.flag erkannt – exportiere Excel und beende...")
            SHUTDOWN_FLAG.unlink(missing_ok=True)
            export_excel()
            break

        # IBKR Reconnect (nur Live-Modus)
        if not PAPER_MODE and not _ib.isConnected():
            _log("RECONNECT", f"Verbindung verloren – Neuversuch in {RECONNECT_DELAY_S}s")
            await asyncio.sleep(RECONNECT_DELAY_S)
            _ib = await asyncio.to_thread(_connect_ibkr_sync)
            if not _ib:
                continue

        # EOD Export (22:00 CET, einmal pro Tag)
        if _is_eod() and not _daily_export_done and _forecast_trades:
            _log("EOD", "22:00 CET – starte Tages-Excel-Export")
            export_excel()
            _daily_export_done = True

        # Neue Signale verarbeiten (nur wenn Datei sich geändert hat)
        try:
            mtime = FORECAST_SIGNALS.stat().st_mtime if FORECAST_SIGNALS.exists() else 0
            global _last_mtime
            if mtime != _last_mtime:
                _last_mtime = mtime
                await process_signals(_ib, eur_usd)
        except Exception as exc:
            _log("ERR", f"Signal-Verarbeitung: {exc}")

        await _handle_manual_approvals(_ib, eur_usd)
        await asyncio.sleep(POLL_S)

    if not PAPER_MODE and _ib and _ib.isConnected():
        _ib.disconnect()
    _log("EXIT", "ForecastTrader Executor beendet.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[EXIT] Exportiere Excel vor Beenden...")
        export_excel()
        print("[EXIT] forecast_executor.py beendet.")
