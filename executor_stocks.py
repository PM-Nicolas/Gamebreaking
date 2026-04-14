#!/usr/bin/env python3
from __future__ import annotations   # Alle Annotationen lazy → kein NameError bei optionalen Imports
"""
executor_stocks.py  -  The Sniper  [Autonomous Edition]
========================================================
Autonomer Execution-Layer fuer Aktien & Krypto. Kein Trade-Limit.

Features:
  - 90% Confidence Auto-Strike (kein manuelles Limit)
  - Orderbook Intelligence (Level 2): Buy-Wall / Sell-Wall
  - Volume-Price Analysis (VPA): Divergenz blockiert Trade
  - Adaptive Slippage (Volatilitaet der letzten 60 Sek)
  - Millisekunden-Log: [Time][Ticker][Score][Wall][Action]
  - Audit-Log: daily_report_{datum}.txt (append pro Trade)
  - Equity-Log: Kontostand nach jedem Trade
  - Excel-Export: trades_stocks.xlsx nach 21:00 MEZ oder Shutdown
    Sheet 1 "Trades"      - Einzeltrades: Ticker, Entry, Stop, TP, P&L, Conf
    Sheet 2 "Performance" - Win-Rate, Profit-Factor, Average-Trade, Katalysatoren
    Sheet 3 "KPIs"        - MDD, Sharpe-Ratio (annualisiert, rf=0%), Live-Update
    Sheet 4 "Equity"      - Equity-Kurve + kumulativer P&L Chart
  - Reconnect: automatisch alle 30s bei Error 1100 / Verbindungsabbruch

Pakete: pip install ib_insync openpyxl
"""

import sys, os
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import asyncio, json, datetime, shutil, statistics, math, time as _time, uuid as _uuid
from collections import deque
from pathlib import Path
from typing import Any

TRADE_CONTEXT_FILE = Path("trade_context_history.json")

# ── Paper-Mode Config ─────────────────────────────────────────────────────────
try:
    from config import PAPER_MODE, PAPER_STARTING_CASH_USD
except ImportError:
    PAPER_MODE             = False
    PAPER_STARTING_CASH_USD = 10_000.0

if not PAPER_MODE:
    try:
        from ib_insync import IB, Stock, Crypto, Forex, ContFuture, Contract, LimitOrder, util
        util.patchAsyncio()
    except ImportError:
        print("[ERROR] pip install ib_insync")
        sys.exit(1)
else:
    # Paper-Modus: IBKR-Klassen als Stubs
    IB = None  # type: ignore
    try:
        import market_data as _md
        import paper_broker as _pb
    except ImportError as e:
        print(f"[ERROR] market_data/paper_broker: {e}")
        sys.exit(1)

# ── Konfiguration ─────────────────────────────────────────────────────────────
IBKR_HOST          = "127.0.0.1"
IBKR_PORT          = 7497
CLIENT_ID          = 30
TARGETS_FILE       = Path("targets.json")
SHUTDOWN_FLAG      = Path("shutdown.flag")
CONFIDENCE_MIN     = 0.50           # 50% — aligned mit analyst_stocks.py CONFIDENCE_THRESH
POLL_S             = 0.5
TICK_SLEEP_S       = 0.15
MAX_SUBS           = 25
MAX_DEPTH_SUBS     = 10
PENNYSTOCK_PRICE   = 5.0
PENNYSTOCK_MIN_QT  = 50
RECONNECT_DELAY_S  = 30            # Sekunden vor Reconnect-Versuch
L2_ROWS            = 20
WALL_RATIO_BLOCK   = 5.0
WALL_RATIO_WARN    = 3.0

# ── Globale Diversifikations-Grenzen ─────────────────────────────────────────
MAX_CONCURRENT_TRADES    = 5      # Maximal 5 gleichzeitige offene Positionen
MAX_CAPITAL_PCT_CLASS    = 0.20   # Sektor-Cap: max 20% des Kapitals pro Asset-Klasse
EUR_USD_APPROX           = 1.08   # Näherungswert für EUR→USD Konvertierung

# ── ATR-basierter Stop-Loss mit Max-Loss-Deckel ───────────────────────────────
ATR_MULTIPLIER           = 1.5    # Stop-Distanz = 1.5 × ATR vom Einstieg
MAX_RISK_USD_PER_TRADE   = 75.0   # Hartes Verlust-Limit pro Trade in USD
# Bei 2× Conviction: Positionsgröße verdoppelt, Stop enger → gleiches Max-Risiko

# ── VPA / Volatilitaet ────────────────────────────────────────────────────────
HISTORY_MAXLEN   = 400
HISTORY_WINDOW_S = 60.0
VPA_MIN_SAMPLES  = 10
VOL_BLOCK        = 0.030
VOL_HIGH         = 0.015
VOL_MED          = 0.005
SLIP_LOW         = 0.0010
SLIP_MED         = 0.0020
SLIP_HIGH        = 0.0050
VPA_VOL_DROP     = 0.20

# ── State ─────────────────────────────────────────────────────────────────────
_subs_l1:      dict[str, Any]   = {}
_subs_l2:      dict[str, Any]   = {}
_active:       dict[str, dict]  = {}
_history:      dict[str, deque] = {}
_last_mtime:   float            = 0.0
_ib:           "IB | None"      = None
_reconnecting: bool             = False
_excel_exported_today: bool     = False

# Tages-Tracking (in-memory, persistiert in Excel/TXT)
_daily_trades:  list[dict]  = []   # Alle Trades des Tages
_equity_log:    list[dict]  = []   # Equity nach jedem Trade
_pnl_realized_prev: float   = 0.0  # Letzter bekannter Realized PnL (fuer Delta)
_equity_start:  float       = 0.0  # Startwert des Tages
_live_kpis:     dict        = {}   # Live-KPIs (inkl. MDD, Sharpe) nach jedem Trade

# Stop-Loss Prozentsatz nach Risiko-Level (konservativ)
_STOP_PCT = {"LOW": 0.03, "MEDIUM": 0.05, "HIGH": 0.08}

# Excel-Ausgabedatei (GETRENNT von forecast_trades.xlsx)
EXCEL_PATH = Path("trades_stocks.xlsx")


# ── Marktzeiten ───────────────────────────────────────────────────────────────
def _now_cet() -> datetime.datetime:
    """Lokale PC-Zeit (Berlin/Heidelberg). Korrekt für CET und CEST."""
    return datetime.datetime.now()

def market_open() -> bool:
    """NYSE offen 14:30-21:00 Lokalzeit MEZ/MESZ."""
    n = _now_cet()
    if n.weekday() >= 5:
        return False
    return (n.replace(hour=14, minute=30, second=0, microsecond=0)
            <= n <= n.replace(hour=21, minute=0, second=0, microsecond=0))

def is_eod() -> bool:
    """True ab 21:00 Lokalzeit (End-of-Day)."""
    n = _now_cet()
    return n.weekday() < 5 and n.hour >= 21


# ── Millisekunden-Log ─────────────────────────────────────────────────────────
def ms_log(sym: str, score: int, wall: str, action: str, detail: str = "") -> None:
    ts = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(
        f"[{ts}] [{sym:<6s}] [S:{score:3d}] [{wall:<18s}] [{action}]"
        + (f"  {detail}" if detail else "")
    )


# ── Atomic File I/O ───────────────────────────────────────────────────────────
def _load_targets() -> list[dict]:
    if TARGETS_FILE.exists():
        try:
            return json.loads(TARGETS_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []

def _save_targets(data: list[dict]) -> None:
    tmp = TARGETS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.move(str(tmp), str(TARGETS_FILE))

def _patch_target(tid: str, patch: dict) -> None:
    data = _load_targets()
    for t in data:
        if t.get("id") == tid:
            t.update(patch)
            t["updated_at"] = datetime.datetime.now().isoformat()
            break
    _save_targets(data)


# ── Account Info (Paper / IBKR) ───────────────────────────────────────────────
def _get_equity(ib) -> float:
    """Net Liquidation Value (USD). Paper: aus paper_broker. Live: aus IBKR."""
    if PAPER_MODE:
        return _pb.get_equity()
    try:
        for v in ib.accountValues():
            if v.tag == "NetLiquidation" and v.currency == "USD":
                return float(v.value)
    except Exception:
        pass
    return 0.0

def _get_realized_pnl(ib) -> float:
    """Tages-Realized-PnL (USD). Paper: aus paper_broker. Live: aus IBKR."""
    if PAPER_MODE:
        return _pb.get_realized_pnl()
    try:
        for v in ib.accountValues():
            if v.tag == "RealizedPnL":
                return float(v.value)
    except Exception:
        pass
    return 0.0


# ── Audit-Log (daily_report.txt) ──────────────────────────────────────────────
def _report_path() -> Path:
    return Path(f"daily_report_{_now_cet().strftime('%Y-%m-%d')}.txt")

def _write_report_header() -> None:
    p = _report_path()
    if p.exists():
        return   # Bereits vorhanden
    hdr = (
        f"{'='*78}\n"
        f"  GAMEBREAKING DAILY REPORT  -  {_now_cet().strftime('%Y-%m-%d')}\n"
        f"  System-Start: {_now_cet().strftime('%H:%M:%S')} CET\n"
        f"{'='*78}\n"
        f"  {'Zeit':<12} {'Symbol':<8} {'Action':<6} {'Qty':>8}  "
        f"{'Preis (USD)':>12}  {'PnL-Delta':>10}  {'Score':>5}  {'Conf':>5}\n"
        f"{'─'*78}\n"
    )
    p.write_text(hdr, encoding="utf-8")

def _write_audit(trade: dict) -> None:
    """Haengt einen Trade-Eintrag an daily_report.txt an."""
    _write_report_header()
    line = (
        f"  [{trade['time']:<12s}] {trade['symbol']:<8s} {trade['action']:<6s} "
        f"{trade['qty']:>8}  "
        f"{trade.get('price', 0):>12.4f}  "
        f"{trade.get('pnl_delta', 0):>+10.2f}  "
        f"{trade.get('score', 0):>5d}  "
        f"{trade.get('confidence', 0):>4.0%}\n"
    )
    with open(_report_path(), "a", encoding="utf-8") as f:
        f.write(line)
    print(f"  [AUDIT] {line.strip()}")

def _write_trade_context(trade: dict, target: dict | None) -> None:
    """
    Speichert vollständigen Entscheidungskontext in trade_context_history.json.
    Enthält: KI-Reasoning, News-Kontext, Social-Daten, Ergebnis (PnL).
    Wird von review_intelligence.py für Self-Learning ausgewertet.
    """
    contexts: list[dict] = []
    if TRADE_CONTEXT_FILE.exists():
        try:
            contexts = json.loads(TRADE_CONTEXT_FILE.read_text(encoding="utf-8"))
        except Exception:
            contexts = []

    pnl = trade.get("pnl_delta", 0.0)
    entry: dict = {
        "trade_id":          str(trade.get("order_id", _uuid.uuid4())),
        "timestamp":         datetime.datetime.now().isoformat(),
        "symbol":            trade["symbol"],
        "action":            trade["action"],
        "qty":               trade["qty"],
        "price":             trade.get("price", 0.0),
        "ai_model":          "claude-opus-4-6",
        "opportunity_score": trade.get("score", 0),
        "confidence":        trade.get("confidence", 0.0),
        "reasoning":         trade.get("reasoning", ""),
        "sentiment":         trade.get("sentiment", ""),
        "risk_level":        trade.get("risk_level", ""),
        "gamechanger":       trade.get("gamechanger", False),
        "momentum_triggered": False,
        "catalysts":         [],
        "news_context":      "",
        "social_context":    {},
        "result": {
            "pnl_delta":     pnl,
            "outcome":       "WIN" if pnl > 0 else ("LOSS" if pnl < 0 else "FLAT"),
        },
        "reviewed":          False,
    }

    # Erweiterte Felder aus targets.json übernehmen
    if target:
        entry["catalysts"]          = target.get("catalysts", [])
        entry["news_context"]       = target.get("news_context", "")
        entry["social_context"]     = target.get("social_context", {})
        entry["momentum_triggered"] = bool(target.get("momentum_triggered", False))

    contexts.append(entry)
    tmp = TRADE_CONTEXT_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(contexts, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.move(str(tmp), str(TRADE_CONTEXT_FILE))


def _write_report_footer(kpis: dict) -> None:
    """Schreibt KPI-Zusammenfassung ans Ende der daily_report.txt."""
    footer = (
        f"{'─'*78}\n"
        f"  LIVE KPIs ({_now_cet().strftime('%H:%M:%S')} CET)\n"
        f"  Trades:        {kpis['total_trades']}\n"
        f"  Wins:          {kpis['wins']}  |  Losses: {kpis['losses']}\n"
        f"  Win-Rate:      {kpis['win_rate']:.1f}%\n"
        f"  Profit-Factor: {kpis['profit_factor']:.2f}x\n"
        f"  Max Drawdown:  -{kpis['mdd']:.2f} USD\n"
        f"  Sharpe Ratio:  {kpis['sharpe_ratio']:.3f}  ({kpis['sharpe_label']})\n"
        f"  Total P&L:     {kpis['total_pnl']:+.2f} USD\n"
        f"{'='*78}\n\n"
    )
    with open(_report_path(), "a", encoding="utf-8") as f:
        f.write(footer)


# ── KPI-Berechnung (live nach jedem Trade) ────────────────────────────────────
def calc_kpis() -> dict:
    """
    Berechnet alle KPIs aus _daily_trades und _equity_log.
    Wird nach jedem Fill aufgerufen -> immer aktuell.

    Sharpe Ratio (annualisiert, risikofreie Rate = 0%):
      Sharpe = mean(PnL_pro_Trade) / std(PnL_pro_Trade) * sqrt(252)
      sqrt(252): NYSE-Handelstage pro Jahr (konservative Annualisierung).
      Interpretation: > 1.0 = gut, > 2.0 = sehr gut, < 0 = schlechte Strategie.
    """
    trades = _daily_trades
    if not trades:
        return {
            "total_trades": 0, "wins": 0, "losses": 0, "scratch": 0,
            "win_rate": 0.0, "loss_rate": 0.0,
            "profit_factor": 0.0, "mdd": 0.0, "total_pnl": 0.0,
            "avg_win": 0.0, "avg_loss": 0.0, "avg_trade": 0.0,
            "largest_win": 0.0, "largest_loss": 0.0,
            "sharpe_ratio": 0.0, "sharpe_label": "N/A",
            "expectancy": 0.0,
        }

    pnls        = [t.get("pnl_delta", 0.0) for t in trades]
    wins_vals   = [p for p in pnls if p > 0]
    loss_vals   = [p for p in pnls if p < 0]
    scratch     = sum(1 for p in pnls if p == 0.0)
    n           = len(pnls)
    total_pnl   = sum(pnls)
    win_rate    = len(wins_vals) / n * 100 if n else 0.0
    loss_rate   = len(loss_vals) / n * 100 if n else 0.0
    gross_p     = sum(wins_vals)
    gross_l     = abs(sum(loss_vals))
    pf          = gross_p / gross_l if gross_l > 0 else (9999.0 if gross_p > 0 else 0.0)
    avg_win     = gross_p / len(wins_vals) if wins_vals else 0.0
    avg_loss    = gross_l / len(loss_vals) if loss_vals else 0.0
    avg_trade   = total_pnl / n if n else 0.0
    # Expectancy = (Win-Rate * Avg-Win) - (Loss-Rate * Avg-Loss)
    wr_frac     = len(wins_vals) / n if n else 0.0
    lr_frac     = len(loss_vals) / n if n else 0.0
    expectancy  = wr_frac * avg_win - lr_frac * avg_loss

    # ── Maximum Drawdown (Peak-to-Trough via Equity-Log) ──────────────────────
    mdd = 0.0
    if _equity_log:
        balances = [e["balance"] for e in _equity_log]
        peak = balances[0]
        for b in balances:
            if b > peak:
                peak = b
            dd = peak - b
            if dd > mdd:
                mdd = dd

    # ── Sharpe Ratio (annualisiert, rf = 0%) ──────────────────────────────────
    sharpe = 0.0
    if len(pnls) >= 2:
        std_pnl = statistics.stdev(pnls)
        if std_pnl > 0:
            mean_pnl = statistics.mean(pnls)
            sharpe   = round(mean_pnl / std_pnl * math.sqrt(252), 3)

    if sharpe >= 2.0:    sharpe_label = "Exzellent (>2.0)"
    elif sharpe >= 1.0:  sharpe_label = "Gut (1.0-2.0)"
    elif sharpe >= 0.0:  sharpe_label = "Moderat (0-1.0)"
    else:                sharpe_label = "Negativ (<0)"

    return {
        "total_trades":  n,
        "wins":          len(wins_vals),
        "losses":        len(loss_vals),
        "scratch":       scratch,
        "win_rate":      round(win_rate, 1),
        "loss_rate":     round(loss_rate, 1),
        "profit_factor": round(pf, 2),
        "mdd":           round(mdd, 2),
        "total_pnl":     round(total_pnl, 2),
        "avg_win":       round(avg_win, 2),
        "avg_loss":      round(avg_loss, 2),
        "avg_trade":     round(avg_trade, 2),
        "largest_win":   round(max(wins_vals, default=0.0), 2),
        "largest_loss":  round(min(loss_vals, default=0.0), 2),
        "sharpe_ratio":  sharpe,
        "sharpe_label":  sharpe_label,
        "expectancy":    round(expectancy, 2),
    }


def _update_live_kpis() -> None:
    """Nach jedem Trade aufrufen – hält _live_kpis aktuell."""
    global _live_kpis
    _live_kpis = calc_kpis()
    k = _live_kpis
    print(
        f"  [KPI] Trades:{k['total_trades']}  "
        f"WR:{k['win_rate']:.0f}%  PF:{k['profit_factor']:.2f}x  "
        f"MDD:-${k['mdd']:.2f}  Sharpe:{k['sharpe_ratio']:.2f} ({k['sharpe_label']})"
    )


# ── Excel-Export (trades_stocks.xlsx) ─────────────────────────────────────────
def export_excel() -> None:
    """
    Erstellt / aktualisiert trades_stocks.xlsx  (GETRENNT von forecast_trades.xlsx).

    Sheet 1 "Trades {datum}"      - Einzeltrades: Ticker, Entry, Stop, TP, P&L, Conf
    Sheet 2 "Performance {datum}" - Win-Rate, PF, Avg-Trade, P&L-Chart
    Sheet 3 "KPIs {datum}"        - MDD, Sharpe-Ratio (ann., rf=0%), Live-KPIs
    Sheet 4 "Equity {datum}"      - Equity-Kurve + kumulativer P&L Chart
    """
    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        from openpyxl.chart import LineChart, BarChart, Reference
    except ImportError:
        print("[EXCEL] pip install openpyxl  — Export übersprungen")
        return

    if not _daily_trades:
        print("[EXCEL] Keine Trades heute — kein Export")
        return

    date_str = _now_cet().strftime("%Y-%m-%d")
    kpis     = calc_kpis()

    # Styles
    H_FONT  = Font(bold=True, color="FFFFFF", size=10)
    H_FILL  = PatternFill("solid", fgColor="1F3864")    # Dunkelblau (Stocks)
    H_FILL2 = PatternFill("solid", fgColor="1F4E35")    # Dunkelgruen (Performance)
    H_FILL3 = PatternFill("solid", fgColor="3F1F64")    # Dunkelviolett (KPIs)
    G_FILL  = PatternFill("solid", fgColor="C6EFCE")
    R_FILL  = PatternFill("solid", fgColor="FFC7CE")
    Y_FILL  = PatternFill("solid", fgColor="FFEB9C")
    O_FILL  = PatternFill("solid", fgColor="FCE4D6")
    CENTER  = Alignment(horizontal="center", vertical="center", wrap_text=True)
    LEFT    = Alignment(horizontal="left",   vertical="center", wrap_text=True)
    thin    = Side(style="thin", color="BBBBBB")
    BORDER  = Border(left=thin, right=thin, top=thin, bottom=thin)

    def _hdr(ws, row: int, cols: list[str], fill=None) -> None:
        f = fill or H_FILL
        for col_idx, label in enumerate(cols, start=1):
            c = ws.cell(row=row, column=col_idx, value=label)
            c.font, c.fill, c.alignment, c.border = H_FONT, f, CENTER, BORDER

    def _cell(ws, r: int, c: int, val, fmt: str | None = None,
              fill=None, align=None) -> None:
        cell = ws.cell(row=r, column=c, value=val)
        cell.border    = BORDER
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
    # SHEET 1 — Trades (vollständig mit Stop-Loss & Take-Profit)
    # ══════════════════════════════════════════════════════════════════════════
    ws1 = _make_sheet(wb, f"Trades {date_str}")

    trade_cols = [
        "Zeit", "Symbol", "Typ", "Aktion", "Qty",
        "Einstiegspreis ($)", "Est. Stop-Loss ($)", "Take-Profit ($)",
        "P&L ($)", "P&L %",
        "News-Conf.", "Score", "Risiko", "Sentiment",
        "Gamechanger", "OrderID", "Begründung (KI)",
    ]
    _hdr(ws1, 1, trade_cols)

    for i, t in enumerate(_daily_trades, start=2):
        pnl    = t.get("pnl_delta", 0.0)
        price  = t.get("price", 0.0)
        stop   = t.get("stop_loss")
        tp     = t.get("take_profit")
        action = t.get("action", "?")
        qty    = float(t.get("qty", 0))
        conf   = t.get("confidence", 0.0)
        score  = t.get("score", 0)
        risk   = t.get("risk_level", "?")
        sent   = t.get("sentiment", "?")
        gc     = "✓" if t.get("gamechanger") else "–"

        pnl_pct   = pnl / (price * qty) * 100 if price and qty else 0.0
        pnl_fill  = G_FILL if pnl > 0 else (R_FILL if pnl < 0 else Y_FILL)
        risk_fill = {"LOW": G_FILL, "MEDIUM": Y_FILL, "HIGH": O_FILL}.get(risk)

        row_data = [
            (t.get("time",    ""),  None,          CENTER),
            (t.get("symbol",  ""),  None,          CENTER),
            (t.get("sec_type",""),  None,          CENTER),
            (action,                None,          CENTER),
            (qty,                   "#,##0.0####", CENTER),
            (price,                 "#,##0.0000",  CENTER),
            (stop  if stop  else "N/A", "#,##0.0000" if stop  else None, CENTER),
            (tp    if tp    else "N/A", "#,##0.0000" if tp    else None, CENTER),
            (pnl,                   "+#,##0.00;-#,##0.00", CENTER),
            (round(pnl_pct, 2),     "+0.00\"%\";-0.00\"%\"", CENTER),
            (conf,                  "0%",          CENTER),
            (score,                 "0",           CENTER),
            (risk,                  None,          CENTER),
            (sent,                  None,          CENTER),
            (gc,                    None,          CENTER),
            (t.get("order_id", ""), None,          CENTER),
            (t.get("reasoning", "")[:80], None,    LEFT),
        ]
        for col_idx, (val, fmt, align) in enumerate(row_data, start=1):
            fill = None
            if col_idx in (9, 10): fill = pnl_fill
            if col_idx == 13:      fill = risk_fill
            if col_idx == 15 and t.get("gamechanger"): fill = Y_FILL
            _cell(ws1, i, col_idx, val, fmt=fmt, fill=fill, align=align)

    widths = [10, 9, 8, 8, 10, 18, 18, 17, 14, 10, 11, 7, 9, 11, 12, 10, 50]
    for idx, w in enumerate(widths, start=1):
        ws1.column_dimensions[ws1.cell(1, idx).column_letter].width = w
    ws1.freeze_panes = "A2"

    # ══════════════════════════════════════════════════════════════════════════
    # SHEET 2 — Performance Analyse
    # ══════════════════════════════════════════════════════════════════════════
    ws2 = _make_sheet(wb, f"Performance {date_str}")

    _hdr(ws2, 1, ["Performance-Analyse — Stocks & Crypto", date_str], fill=H_FILL2)
    ws2.merge_cells("A1:B1")

    ws2.cell(3, 1, "── Trade-Statistik").font = Font(bold=True, color="1F4E35", size=11)
    perf_rows = [
        ("Gesamt Trades",         kpis["total_trades"]),
        ("Gewinner",              kpis["wins"]),
        ("Verlierer",             kpis["losses"]),
        ("Scratch (0$)",          kpis["scratch"]),
        ("Win-Rate",              kpis["win_rate"] / 100),
        ("Loss-Rate",             kpis["loss_rate"] / 100),
        ("Profit-Factor",         kpis["profit_factor"]),
        ("Avg. Gewinner ($)",     kpis["avg_win"]),
        ("Avg. Verlierer ($)",    kpis["avg_loss"]),
        ("Avg. Trade ($)",        kpis["avg_trade"]),
        ("Größter Gewinner ($)",  kpis["largest_win"]),
        ("Größter Verlierer ($)", kpis["largest_loss"]),
        ("Erwartungswert ($)",    kpis["expectancy"]),
        ("Total P&L ($)",         kpis["total_pnl"]),
    ]
    for row_i, (label, val) in enumerate(perf_rows, start=4):
        c1 = ws2.cell(row_i, 1, label)
        c1.alignment, c1.border = LEFT, BORDER
        c2 = ws2.cell(row_i, 2, val)
        c2.border, c2.alignment = BORDER, CENTER
        if isinstance(val, float):
            if "Rate" in label:
                c2.number_format = "0.0%"
            elif "$" in label:
                c2.number_format = "+#,##0.00;-#,##0.00"
            else:
                c2.number_format = "0.00"
        if label == "Win-Rate":
            c2.fill = G_FILL if kpis["win_rate"] >= 50 else R_FILL
        elif label == "Profit-Factor":
            c2.fill = G_FILL if kpis["profit_factor"] >= 1.5 else (Y_FILL if kpis["profit_factor"] >= 1.0 else R_FILL)
        elif label == "Total P&L ($)":
            c2.fill = G_FILL if kpis["total_pnl"] >= 0 else R_FILL

    # BUY vs SELL Aufschlüsselung
    sec_b = len(perf_rows) + 6
    ws2.cell(sec_b, 1, "── BUY vs SELL").font = Font(bold=True, color="1F4E35", size=11)
    _hdr(ws2, sec_b + 1, ["Kennzahl", "BUY", "SELL"], fill=H_FILL2)

    def _grp(grp):
        pnls = [t.get("pnl_delta", 0.0) for t in grp]
        if not pnls:
            return 0, 0.0, 0.0
        wr = sum(1 for p in pnls if p > 0) / len(pnls) * 100
        return len(grp), round(wr, 1), round(sum(pnls), 2)

    buys  = [t for t in _daily_trades if t.get("action") == "BUY"]
    sells = [t for t in _daily_trades if t.get("action") == "SELL"]
    b_n, b_wr, b_pnl = _grp(buys)
    s_n, s_wr, s_pnl = _grp(sells)

    for j, (label, bv, sv) in enumerate(
        [("Trades", b_n, s_n), ("Win-Rate (%)", b_wr, s_wr), ("Total P&L ($)", b_pnl, s_pnl)],
        start=sec_b + 2,
    ):
        ws2.cell(j, 1, label).border = BORDER
        ws2.cell(j, 1).alignment = LEFT
        cb = ws2.cell(j, 2, bv)
        cs = ws2.cell(j, 3, sv)
        for c in (cb, cs):
            c.border, c.alignment = BORDER, CENTER
        if label == "Total P&L ($)":
            cb.fill = G_FILL if b_pnl >= 0 else R_FILL
            cs.fill = G_FILL if s_pnl >= 0 else R_FILL

    # Top-5 Trades
    sec_c = sec_b + 7
    ws2.cell(sec_c, 1, "── Top-5 Trades (P&L)").font = Font(bold=True, color="1F4E35", size=11)
    _hdr(ws2, sec_c + 1, ["#", "Symbol", "Aktion", "P&L ($)", "News-Conf.", "Score"], fill=H_FILL2)
    for j, t in enumerate(sorted(_daily_trades, key=lambda x: x.get("pnl_delta", 0), reverse=True)[:5],
                           start=sec_c + 2):
        pnl = t.get("pnl_delta", 0.0)
        ws2.cell(j, 1, j - sec_c - 1).border = BORDER
        ws2.cell(j, 2, t.get("symbol", "")).border = BORDER
        ws2.cell(j, 3, t.get("action", "")).border = BORDER
        c4 = ws2.cell(j, 4, round(pnl, 2))
        c4.border, c4.number_format, c4.fill = BORDER, "+#,##0.00;-#,##0.00", (G_FILL if pnl >= 0 else R_FILL)
        c5 = ws2.cell(j, 5, round(t.get("confidence", 0), 2))
        c5.border, c5.number_format = BORDER, "0%"
        ws2.cell(j, 6, t.get("score", 0)).border = BORDER

    # P&L-pro-Trade Balken-Chart
    if len(_daily_trades) >= 2:
        chart_row = sec_c + 9
        _hdr(ws2, chart_row, ["Trade #", "P&L ($)"], fill=H_FILL2)
        for j, t in enumerate(_daily_trades, start=chart_row + 1):
            ws2.cell(j, 1, j - chart_row)
            ws2.cell(j, 2, round(t.get("pnl_delta", 0.0), 2))
        chart = BarChart()
        chart.type   = "col"
        chart.title  = f"P&L pro Trade — {date_str}"
        chart.y_axis.title = "USD"
        chart.style  = 10
        chart.width, chart.height = 20, 12
        data_ref = Reference(ws2, min_col=2, min_row=chart_row,
                             max_row=chart_row + len(_daily_trades))
        chart.add_data(data_ref, titles_from_data=True)
        ws2.add_chart(chart, "E3")

    ws2.column_dimensions["A"].width = 28
    ws2.column_dimensions["B"].width = 16
    ws2.column_dimensions["C"].width = 16

    # ══════════════════════════════════════════════════════════════════════════
    # SHEET 3 — KPIs (MDD + Sharpe live)
    # ══════════════════════════════════════════════════════════════════════════
    ws3 = _make_sheet(wb, f"KPIs {date_str}")
    _hdr(ws3, 1, ["Stocks & Crypto KPIs", date_str], fill=H_FILL3)
    ws3.merge_cells("A1:B1")

    kpi_sections = [
        ("── Rendite ──────────────────────", None),
        ("Total P&L (USD)",                  kpis["total_pnl"]),
        ("Avg. Trade P&L (USD)",             kpis["avg_trade"]),
        ("Erwartungswert / Trade (USD)",      kpis["expectancy"]),
        ("Equity Start (USD)",               _equity_start),
        ("Equity Ende (USD)",                _equity_log[-1]["balance"] if _equity_log else _equity_start),
        ("", None),
        ("── Risiko ───────────────────────", None),
        ("Max Drawdown – MDD (USD)",         kpis["mdd"]),
        ("MDD als % Equity-Start",           round(kpis["mdd"] / _equity_start * 100, 2) if _equity_start else 0.0),
        ("", None),
        ("── Sharpe Ratio (ann., rf=0%) ───", None),
        ("Sharpe Ratio",                     kpis["sharpe_ratio"]),
        ("Bewertung",                        kpis["sharpe_label"]),
        ("Berechnungsbasis",                 "mean(PnL) / std(PnL) × √252"),
        ("Risikofreie Rate",                 "0% (konservativ)"),
        ("", None),
        ("── Trefferquote ─────────────────", None),
        ("Gesamt Trades",                    kpis["total_trades"]),
        ("Gewinner",                         kpis["wins"]),
        ("Verlierer",                        kpis["losses"]),
        ("Win-Rate (%)",                     kpis["win_rate"]),
        ("Profit-Factor",                    kpis["profit_factor"]),
        ("Avg. Gewinner (USD)",              kpis["avg_win"]),
        ("Avg. Verlierer (USD)",             kpis["avg_loss"]),
        ("Größter Gewinner (USD)",           kpis["largest_win"]),
        ("Größter Verlierer (USD)",          kpis["largest_loss"]),
    ]

    for row_i, (label, val) in enumerate(kpi_sections, start=2):
        c1 = ws3.cell(row_i, 1, label)
        c1.alignment, c1.border = LEFT, BORDER
        c2 = ws3.cell(row_i, 2, val)
        c2.border, c2.alignment = BORDER, CENTER

        if str(label).startswith("──"):
            c1.font = Font(bold=True, color="3F1F64", size=10)
            continue
        if isinstance(val, float):
            if "%" in label:
                c2.number_format = "0.00\"%\""
            elif "USD" in label:
                c2.number_format = "#,##0.00"
            elif label == "Sharpe Ratio":
                c2.number_format = "0.000"
                c2.fill = G_FILL if val >= 1.0 else (Y_FILL if val >= 0 else R_FILL)
            else:
                c2.number_format = "0.00"

        if label == "Total P&L (USD)":
            c2.fill = G_FILL if kpis["total_pnl"] >= 0 else R_FILL
        elif label == "Max Drawdown – MDD (USD)":
            mdd_pct = kpis["mdd"] / _equity_start * 100 if _equity_start else 0
            c2.fill = G_FILL if mdd_pct < 2 else (Y_FILL if mdd_pct < 5 else R_FILL)
        elif label == "Win-Rate (%)":
            c2.fill = G_FILL if kpis["win_rate"] >= 50 else R_FILL
        elif label == "Profit-Factor":
            c2.fill = G_FILL if kpis["profit_factor"] >= 1.5 else (Y_FILL if kpis["profit_factor"] >= 1.0 else R_FILL)

    ws3.column_dimensions["A"].width = 36
    ws3.column_dimensions["B"].width = 28

    # ══════════════════════════════════════════════════════════════════════════
    # SHEET 4 — Equity Curve
    # ══════════════════════════════════════════════════════════════════════════
    ws4 = _make_sheet(wb, f"Equity {date_str}")
    _hdr(ws4, 1, ["Zeit", "Equity (USD)", "Kum. P&L (USD)", "Drawdown (USD)"], fill=H_FILL3)

    peak_eq = _equity_start
    for i, e in enumerate(_equity_log, start=2):
        bal = e.get("balance", 0.0)
        cum = e.get("cum_pnl", 0.0)
        if bal > peak_eq:
            peak_eq = bal
        dd = peak_eq - bal
        ws4.cell(i, 1, e.get("time", "")).border = BORDER
        c2 = ws4.cell(i, 2, round(bal, 2))
        c3 = ws4.cell(i, 3, round(cum, 2))
        c4 = ws4.cell(i, 4, round(dd,  2))
        for c in (c2, c3, c4):
            c.border, c.number_format = BORDER, "#,##0.00"
        c3.number_format = "+#,##0.00;-#,##0.00"
        c3.fill = G_FILL if cum >= 0 else R_FILL
        c4.fill = R_FILL if dd  >  0 else G_FILL

    if len(_equity_log) >= 2:
        chart = LineChart()
        chart.title        = f"Equity Curve & Kum. P&L — {date_str}"
        chart.y_axis.title = "USD"
        chart.x_axis.title = "Trade #"
        chart.style        = 10
        chart.width, chart.height = 24, 14
        n = len(_equity_log)
        eq_ref  = Reference(ws4, min_col=2, min_row=1, max_row=n + 1)
        pnl_ref = Reference(ws4, min_col=3, min_row=1, max_row=n + 1)
        chart.add_data(eq_ref,  titles_from_data=True)
        chart.add_data(pnl_ref, titles_from_data=True)
        chart.series[0].graphicalProperties.line.width = 20000   # 2pt
        ws4.add_chart(chart, "F2")

    ws4.column_dimensions["A"].width = 12
    ws4.column_dimensions["B"].width = 16
    ws4.column_dimensions["C"].width = 18
    ws4.column_dimensions["D"].width = 16

    # ── Bereinigen & Speichern ─────────────────────────────────────────────────
    if "Sheet" in wb.sheetnames and len(wb.sheetnames) > 1:
        del wb["Sheet"]

    desired = [f"Trades {date_str}", f"Performance {date_str}",
               f"KPIs {date_str}",   f"Equity {date_str}"]
    for idx, name in enumerate(n for n in desired if n in wb.sheetnames):
        try:
            wb.move_sheet(name, offset=idx - wb.sheetnames.index(name))
        except Exception:
            pass

    wb.save(EXCEL_PATH)

    kpi_str = (
        f"Trades:{kpis['total_trades']}  WR:{kpis['win_rate']:.0f}%  "
        f"PF:{kpis['profit_factor']:.2f}x  MDD:-${kpis['mdd']:.2f}  "
        f"Sharpe:{kpis['sharpe_ratio']:.2f}  PnL:${kpis['total_pnl']:+.2f}"
    )
    print(f"\n  [EXCEL] {EXCEL_PATH}  |  {kpi_str}")
    print(f"  [EXCEL] {_report_path()} finalisiert.\n")
    _write_report_footer(kpis)


# ── Contract Builder (Cross-Asset) ────────────────────────────────────────────
def _contract(t: dict) -> Contract:
    """Erstellt den korrekten IBKR-Kontrakt für alle Asset-Klassen."""
    st  = t.get("sec_type", "STK")
    sym = t["symbol"]
    if st == "CRYPTO":
        return Crypto(sym, "PAXOS", "USD")
    if st == "CASH":
        # Forex: Symbol ist Pair z.B. "EURUSD" → Forex("EURUSD")
        return Forex(sym)
    if st in ("FUT", "CMDTY"):
        # Continuous Front-Month Future
        exch = t.get("exchange", "SMART")
        cur  = t.get("currency", "USD")
        return ContFuture(sym, exchange=exch, currency=cur)
    # Default: Aktie
    return Stock(sym, t.get("exchange", "SMART"), t.get("currency", "USD"))

def _eff_qty(t: dict, px: float) -> int | float:
    """Berechnet effektive Order-Menge je nach Asset-Klasse."""
    q  = t.get("qty", 1)
    st = t.get("sec_type", "STK")
    if st == "CRYPTO":
        return max(float(q), 0.0001 if t["symbol"] == "BTC" else 0.001)
    if st == "CASH":
        # FX: Mindest-Lot 20.000 Einheiten der Basiswährung
        return max(int(q), 20_000)
    if st in ("FUT", "CMDTY"):
        # Futures: mind. 1 Kontrakt
        return max(int(q), 1)
    # STK: Pennystock-Mindestmenge
    if px and px < PENNYSTOCK_PRICE:
        return max(int(q), PENNYSTOCK_MIN_QT)
    return max(int(q), 1)


# ── Diversifikations-Check (2% pro Klasse, max 5 Trades) ─────────────────────
def _check_diversity(ib, t: dict) -> tuple[bool, str]:
    """
    Prüft ob der Trade die Diversifikationsgrenzen einhält:
      - Max 5 gleichzeitige offene Positionen
      - Max 2% des Kapitals pro Asset-Klasse
    Returns: (allowed: bool, reason: str)
    """
    # ── Max. gleichzeitige Trades ─────────────────────────────────────────────
    if len(_active) >= MAX_CONCURRENT_TRADES:
        return False, (f"DIVERSITY:MAX_TRADES "
                       f"{len(_active)}/{MAX_CONCURRENT_TRADES}")

    # ── 2%-Limit pro Asset-Klasse ─────────────────────────────────────────────
    equity = _get_equity(ib)
    if equity <= 0:
        return True, "OK (kein Equity-Wert)"

    cls = t.get("sec_type", "STK")
    class_usd = sum(
        float(x.get("position_size_eur", 0)) * EUR_USD_APPROX
        for x in _active.values()
        if x.get("sec_type", "STK") == cls
    )
    this_usd = float(t.get("position_size_eur", 0)) * EUR_USD_APPROX
    limit    = equity * MAX_CAPITAL_PCT_CLASS

    if class_usd + this_usd > limit:
        return False, (
            f"DIVERSITY:{cls} "
            f"({class_usd:.0f}+{this_usd:.0f}>${limit:.0f} "
            f"= 2% of ${equity:.0f})"
        )
    return True, "OK"

# ── ATR-Proxy aus Tick-History ────────────────────────────────────────────────
def _compute_atr(sym: str) -> float | None:
    """
    Berechnet einen ATR-Proxy aus den letzten 60s Tick-Daten.
    ATR-Proxy = Mittlere absolute Preisänderung zwischen aufeinanderfolgenden Ticks.
    Gibt None zurück wenn zu wenig Daten vorhanden.
    """
    pts = _window(sym)
    if len(pts) < 5:
        return None
    prices = [p[1] for p in pts]
    moves  = [abs(prices[i] - prices[i - 1]) for i in range(1, len(prices))
              if prices[i - 1] > 0]
    return sum(moves) / len(moves) if moves else None


def _atr_stop(sym: str, entry_px: float, qty: float, action: str,
              risk_level: str) -> tuple[float, float, str]:
    """
    Berechnet ATR-basierten Stop-Loss und die risikobereinigte Qty.

    Logik:
      stop_distance = ATR_MULTIPLIER × ATR
      max_qty       = MAX_RISK_USD_PER_TRADE / stop_distance
      Wenn qty × stop_distance > MAX_RISK_USD → qty wird gecappt.

    Returns: (final_qty, stop_price, detail_str)
    """
    atr = _compute_atr(sym)

    if atr is None or atr <= 0:
        # Fallback: Stop aus Risiko-Level
        pct  = _STOP_PCT.get(risk_level, 0.05)
        stop = round(entry_px * (1 - pct) if action == "BUY"
                     else entry_px * (1 + pct), 4)
        return qty, stop, f"ATR:N/A → fallback {pct:.0%}"

    stop_dist   = ATR_MULTIPLIER * atr
    risk_at_qty = qty * stop_dist

    if risk_at_qty > MAX_RISK_USD_PER_TRADE:
        # Qty enger setzen damit Verlust ≤ MAX_RISK_USD_PER_TRADE
        if isinstance(qty, float):
            qty_capped = max(MAX_RISK_USD_PER_TRADE / stop_dist, 0.0001)
        else:
            qty_capped = max(int(MAX_RISK_USD_PER_TRADE / stop_dist), 1)
        detail = (
            f"ATR={atr:.4f} stop_dist={stop_dist:.4f} "
            f"risk_cap: qty {qty}→{qty_capped} "
            f"(${qty * stop_dist:.0f}→${qty_capped * stop_dist:.0f})"
        )
        qty = qty_capped
    else:
        detail = (
            f"ATR={atr:.4f} stop_dist={stop_dist:.4f} "
            f"risk=${qty * stop_dist:.0f} OK"
        )

    stop = round(entry_px - stop_dist if action == "BUY"
                 else entry_px + stop_dist, 4)
    return qty, stop, detail


# ── Price History ─────────────────────────────────────────────────────────────
def _push(sym: str, px: float, sz: float) -> None:
    h = _history.setdefault(sym, deque(maxlen=HISTORY_MAXLEN))
    h.append((_time.monotonic(), px, sz or 0.0))

def _window(sym: str) -> list[tuple]:
    now = _time.monotonic()
    return [(ts, px, sz) for ts, px, sz in _history.get(sym, deque())
            if now - ts <= HISTORY_WINDOW_S]


# ── Adaptive Slippage ─────────────────────────────────────────────────────────
def adaptive_slippage(sym: str) -> tuple[float | None, str]:
    pts = _window(sym)
    if len(pts) < VPA_MIN_SAMPLES:
        return SLIP_MED, "slip=0.20% (no hist)"
    prices  = [p[1] for p in pts]
    returns = [(prices[i] - prices[i-1]) / prices[i-1]
               for i in range(1, len(prices)) if prices[i-1] > 0]
    if len(returns) < 3:
        return SLIP_MED, "slip=0.20% (few pts)"
    vol = statistics.stdev(returns)
    if vol > VOL_BLOCK: return None,      f"BLOCKED vol={vol:.2%}"
    if vol > VOL_HIGH:  return SLIP_HIGH, f"slip=0.50% vol={vol:.2%}"
    if vol > VOL_MED:   return SLIP_MED,  f"slip=0.20% vol={vol:.2%}"
    return SLIP_LOW,                       f"slip=0.10% vol={vol:.2%}"


# ── VPA Divergenz ─────────────────────────────────────────────────────────────
def vpa_divergence(sym: str) -> tuple[bool, str]:
    pts = _window(sym)
    if len(pts) < VPA_MIN_SAMPLES:
        return False, "VPA:no_data"
    mid = len(pts) // 2
    early, late = pts[:mid], pts[mid:]
    pe = sum(p[1] for p in early) / len(early)
    pl = sum(p[1] for p in late)  / len(late)
    ve = sum(p[2] for p in early) / len(early)
    vl = sum(p[2] for p in late)  / len(late)
    if pl > pe and ve > 0 and vl < ve * (1 - VPA_VOL_DROP):
        return True, f"VPA:DIV P+{(pl/pe-1)*100:.1f}% V{(vl/ve-1)*100:.0f}%"
    return False, "VPA:OK"


# ── Level 2 Wall Detection ────────────────────────────────────────────────────
def detect_walls(sym: str) -> tuple[bool, bool, str, float]:
    depth = _subs_l2.get(sym)
    if not depth:
        return False, False, "NO-L2         ", 0.0
    bids = getattr(depth, "domBids", []) or []
    asks = getattr(depth, "domAsks", []) or []

    def _wall(lvls):
        sizes = [l.size for l in lvls if getattr(l, "size", 0) > 0]
        if len(sizes) < 3:
            return False, 0.0
        avg = statistics.mean(sizes)
        if avg == 0:
            return False, 0.0
        ratio = max(sizes) / avg
        return ratio >= WALL_RATIO_BLOCK, round(ratio, 1)

    bw, br = _wall(bids)
    sw, sr = _wall(asks)
    mx     = max(br, sr)

    if not bids and not asks: return False, False, "L2:EMPTY      ", 0.0
    if sw and bw:             return bw, sw,  f"BOTH x{mx:.1f}        ", mx
    if sw:                    return False, True,  f"SELL-WALL x{sr:.1f}   ", sr
    if bw:                    return True,  False, f"BUY-WALL  x{br:.1f}   ", br
    mx2 = max(br, sr)
    if mx2 >= WALL_RATIO_WARN: return False, False, f"WALL-WARN x{mx2:.1f}  ", mx2
    return False, False, "NO-WALL       ", 0.0


# ── Subscription Management ───────────────────────────────────────────────────
def _sub_l1(ib: IB, t: dict) -> None:
    sym = t["symbol"]
    if sym in _subs_l1 or len(_subs_l1) >= MAX_SUBS:
        return
    try:
        c = _contract(t)
        ib.qualifyContracts(c)
        _subs_l1[sym] = ib.reqMktData(c, genericTickList="", snapshot=False,
                                       regulatorySnapshot=False)
        print(f"  [L1+]  {sym}")
    except Exception as exc:
        print(f"  [L1-ERR] {sym}: {exc}")

def _sub_l2(ib: IB, t: dict) -> None:
    sym = t["symbol"]
    if sym in _subs_l2 or len(_subs_l2) >= MAX_DEPTH_SUBS:
        return
    if t.get("sec_type") == "CRYPTO":
        return
    try:
        c = _contract(t)
        ib.qualifyContracts(c)
        _subs_l2[sym] = ib.reqMktDepth(c, numRows=L2_ROWS, isSmartDepth=True)
        print(f"  [L2+]  {sym}")
    except Exception as exc:
        print(f"  [L2-]  {sym}: {exc}")

def _unsub(ib: IB, sym: str) -> None:
    for store, cancel in ((_subs_l1, ib.cancelMktData),
                          (_subs_l2, ib.cancelMktDepth)):
        ticker = store.pop(sym, None)
        if ticker:
            try:
                cancel(ticker.contract)
            except Exception:
                pass
    _history.pop(sym, None)


# ── Targets Reload ────────────────────────────────────────────────────────────
def _reload(ib) -> None:
    global _active
    all_t  = _load_targets()
    # Nur ACTIVE Targets mit ausreichender Confidence
    active = [t for t in all_t
              if isinstance(t, dict)
              and t.get("status") == "ACTIVE"
              and float(t.get("confidence", 0)) >= CONFIDENCE_MIN]
    active.sort(key=lambda x: x.get("opportunity_score", 0), reverse=True)

    new_ids = {t["id"]: t for t in active}
    for tid in set(_active) - set(new_ids):
        sym = _active[tid]["symbol"]
        if not any(t["symbol"] == sym for t in new_ids.values()):
            _unsub(ib, sym)

    _active = new_ids
    if not PAPER_MODE:
        for t in active:
            _sub_l1(ib, t)
            _sub_l2(ib, t)

    if active:
        top = [(t["symbol"], t.get("opportunity_score", 0)) for t in active[:5]]
        print(f"  [RELOAD] {len(active)} ACTIVE (conf>={CONFIDENCE_MIN:.0%}) | Top-5: {top}")


# ── Order Execution ───────────────────────────────────────────────────────────
def _execute(ib, t: dict, px: float) -> None:
    global _pnl_realized_prev

    conf = float(t.get("confidence", 0))
    if conf < CONFIDENCE_MIN:
        ms_log(t["symbol"], t.get("opportunity_score", 0),
               "CONF-FAIL      ", "BLOCKED:CONF",
               f"conf={conf:.0%} < {CONFIDENCE_MIN:.0%}")
        return

    div_ok, div_reason = _check_diversity(_ib, t)
    if not div_ok:
        ms_log(t["symbol"], t.get("opportunity_score", 0),
               "DIVERSITY-BLOCK", "BLOCKED:DIVERSITY", div_reason)
        return

    action          = t.get("action", "BUY").upper()
    qty             = _eff_qty(t, px)
    sym             = t["symbol"]
    score           = t.get("opportunity_score", 0)
    conviction_tier = t.get("conviction_tier", "CONVICTION_1X")
    risk_level      = t.get("risk_level", "MEDIUM")
    sec_type        = t.get("sec_type", "STK")

    # ATR-basierter Stop-Loss
    qty, atr_stop_px, atr_detail = _atr_stop(sym, px, qty, action, risk_level)

    if PAPER_MODE:
        # ── Paper-Modus: sofortige Simulation via paper_broker ────────────────
        oid = f"PAPER-{int(_time.time()*1000)}"
        result = _pb.execute_order(
            symbol   = sym,
            sec_type = sec_type,
            action   = action,
            qty      = qty,
            price    = px,
            order_id = oid,
            note     = f"score={score} conf={conf:.0%} {conviction_tier}",
        )
        if "error" not in result:
            ms_log(sym, score, "PAPER-FILLED   ",
                   f"ORDER {action} {qty}@{px:.4f}",
                   f"id={oid} stop={atr_stop_px:.4f} {atr_detail}")

            # Trade-Daten für KPI-Tracking
            equity    = _pb.get_equity()
            pnl_delta = result.get("pnl_delta", 0.0)
            cum_pnl   = equity - PAPER_STARTING_CASH_USD
            now_str   = datetime.datetime.now().strftime("%H:%M:%S")

            trade_rec = {
                "time":        now_str,
                "symbol":      sym,
                "sec_type":    sec_type,
                "action":      action,
                "qty":         float(qty),
                "price":       px,
                "stop_loss":   atr_stop_px,
                "take_profit": float(t.get("target_price", px)),
                "pnl_delta":   pnl_delta,
                "score":       score,
                "confidence":  conf,
                "order_id":    oid,
                "risk_level":  risk_level,
                "sentiment":   t.get("sentiment", "?"),
                "gamechanger": bool(t.get("gamechanger", False)),
                "reasoning":   t.get("reasoning", ""),
                "conviction_tier": conviction_tier,
            }
            _daily_trades.append(trade_rec)
            _equity_log.append({"time": now_str, "balance": equity, "cum_pnl": cum_pnl})
            _update_live_kpis()
            _write_audit(trade_rec)
            _write_trade_context(trade_rec, t)

            _patch_target(t["id"], {
                "status":        "FILLED",
                "order_id":      oid,
                "submitted_at":  datetime.datetime.now().isoformat(),
                "filled_price":  px,
                "pnl_usd":       pnl_delta,
            })
        else:
            ms_log(sym, score, "PAPER-ERROR    ", "ERROR", result.get("error", ""))

        _active.pop(t["id"], None)
        return

    # ── Live-Modus: IBKR LimitOrder ───────────────────────────────────────────
    slip, slip_info = adaptive_slippage(sym)
    if slip is None:
        ms_log(sym, score, detect_walls(sym)[2], "BLOCKED:VOL", slip_info)
        return

    limit_px = round(
        t["target_price"] * (1 + slip) if action == "BUY"
        else t["target_price"] * (1 - slip), 4,
    )

    try:
        c           = _contract(t)
        ib.qualifyContracts(c)
        order       = LimitOrder(action, qty, limit_px)
        order.tif   = "DAY"
        trade       = ib.placeOrder(c, order)
        oid         = trade.order.orderId

        _, _, wall_str, _ = detect_walls(sym)
        ms_log(sym, score, wall_str,
               f"ORDER {action} {qty}@{limit_px:.4f}",
               f"id={oid} {slip_info} {conviction_tier} "
               f"stop={atr_stop_px:.4f} {atr_detail}")

        _patch_target(t["id"], {
            "status":        "SUBMITTED",
            "order_id":      oid,
            "submitted_at":  datetime.datetime.now().isoformat(),
            "submitted_qty": qty,
            "limit_price":   limit_px,
            "trigger_price": px,
            "atr_stop":      atr_stop_px,
            "conviction_tier": conviction_tier,
        })
        _active.pop(t["id"], None)
        _unsub(ib, sym)

    except Exception as exc:
        ms_log(sym, score, "ORDER-ERROR    ", "ERROR", str(exc))


# ── Fill Callback ─────────────────────────────────────────────────────────────
def _on_fill(trade) -> None:
    global _pnl_realized_prev

    if getattr(trade.orderStatus, "status", "") != "Filled":
        return

    fp   = trade.orderStatus.avgFillPrice
    oid  = trade.order.orderId
    sym  = trade.contract.symbol
    qty  = trade.order.totalQuantity
    act  = trade.order.action

    # PnL-Delta berechnen (Realized PnL Differenz)
    pnl_now   = _get_realized_pnl(_ib) if _ib else 0.0
    pnl_delta = pnl_now - _pnl_realized_prev
    _pnl_realized_prev = pnl_now

    # Equity abfragen
    equity    = _get_equity(_ib) if _ib else 0.0
    cum_pnl   = equity - _equity_start if _equity_start > 0 else 0.0

    now_str   = _now_cet().strftime("%H:%M:%S")

    # Trade merken
    trade_rec = {
        "time":        now_str,
        "symbol":      sym,
        "sec_type":    "",
        "action":      act,
        "qty":         float(qty),
        "price":       fp,
        "stop_loss":   None,     # berechnet aus risk_level unten
        "take_profit": None,     # target_price aus targets.json
        "pnl_delta":   pnl_delta,
        "score":       0,
        "confidence":  0.0,
        "order_id":    oid,
        "risk_level":  "?",
        "sentiment":   "?",
        "gamechanger": False,
        "reasoning":   "",
    }
    # Felder aus targets.json nachschlagen
    for t in _load_targets():
        if t.get("order_id") == oid:
            trade_rec["score"]       = t.get("opportunity_score", 0)
            trade_rec["confidence"]  = t.get("confidence", 0.0)
            trade_rec["sec_type"]    = t.get("sec_type", "")
            trade_rec["take_profit"] = float(t.get("target_price", 0)) or None
            trade_rec["risk_level"]  = t.get("risk_level", "MEDIUM")
            trade_rec["sentiment"]   = t.get("sentiment", "?")
            trade_rec["gamechanger"] = bool(t.get("gamechanger", False))
            trade_rec["reasoning"]   = t.get("reasoning", "")
            # Stop-Loss aus Risiko-Level ableiten (konservativ)
            pct  = _STOP_PCT.get(t.get("risk_level", "MEDIUM"), 0.05)
            if act == "BUY":
                trade_rec["stop_loss"] = round(fp * (1 - pct), 4)
            else:
                trade_rec["stop_loss"] = round(fp * (1 + pct), 4)
            break

    _daily_trades.append(trade_rec)
    _equity_log.append({"time": now_str, "balance": equity, "cum_pnl": cum_pnl})

    # KPIs live aktualisieren (MDD + Sharpe nach jedem Trade)
    _update_live_kpis()

    # Audit-Log
    _write_audit(trade_rec)

    # Trade-Memory: vollständigen Entscheidungskontext sichern
    matched_target = next(
        (t for t in _load_targets() if t.get("order_id") == oid), None
    )
    _write_trade_context(trade_rec, matched_target)

    # targets.json aktualisieren
    data = _load_targets()
    for t in data:
        if t.get("order_id") == oid:
            t["status"]       = "FILLED"
            t["filled_at"]    = datetime.datetime.now().isoformat()
            t["filled_price"] = fp
            t["pnl_usd"]      = pnl_delta
            break
    _save_targets(data)

    ms_log(sym, trade_rec["score"], "FILLED         ",
           f"@ {fp:.4f} USD", f"PnL-Delta={pnl_delta:+.2f}$ equity={equity:.0f}$")


# ── IBKR Error Handler ────────────────────────────────────────────────────────
def _on_error(reqId: int, code: int, msg: str, contract) -> None:
    global _reconnecting
    # Error 1100: Verbindung zu TWS/Gateway verloren
    # Error 1102: Automatisch wiederhergestellt
    if code in (1100, 1300, 2110):
        print(f"\n  [IBKR-ERR] Code {code}: {msg} -> Reconnect in {RECONNECT_DELAY_S}s")
        _reconnecting = True
    elif code == 1102:
        print(f"  [IBKR-ERR] Code {code}: {msg} -> Verbindung wiederhergestellt")
        _reconnecting = False


# ── Paper-Modus Tick Check (Yahoo Finance statt IBKR-Streaming) ───────────────
def _tick_check_paper() -> None:
    """
    Paper-Modus: holt aktuellen Preis via Yahoo Finance und prüft ob
    das Preis-Target erreicht wurde. Führt dann _execute(None, t, px) aus.
    """
    if not market_open():
        return
    for tid, t in list(_active.items()):
        sym      = t["symbol"]
        sec_type = t.get("sec_type", "STK")
        action   = t.get("action", "BUY").upper()
        target   = float(t["target_price"])
        score    = t.get("opportunity_score", 0)

        px = _md.get_price(sym, sec_type)
        if not px or px <= 0:
            continue

        _push(sym, px, 0.0)

        triggered = (action == "BUY"  and px <= target) or \
                    (action == "SELL" and px >= target)

        if not triggered:
            # Im Paper-Modus: auch bei "nahe am Target" ausführen (±2%)
            near = abs(px - target) / target < 0.02
            if not near:
                continue

        ms_log(sym, score, "PAPER-TRIGGER  ",
               f"{action} @ ${px:.4f}  target=${target:.4f}")
        _execute(None, t, px)
        break   # Anti-Burst: max 1 Trade pro Zyklus


# ── Core Tick Check ───────────────────────────────────────────────────────────
def _tick_check(ib) -> None:
    if not market_open():
        return
    for tid, t in list(_active.items()):
        sym    = t["symbol"]
        ticker = _subs_l1.get(sym)
        if not ticker:
            continue

        def _ok(v):
            return v is not None and v == v and v > 0

        if   _ok(ticker.last):                    px = ticker.last
        elif _ok(ticker.bid) and _ok(ticker.ask): px = (ticker.bid + ticker.ask) / 2
        elif _ok(ticker.close):                   px = ticker.close
        else:                                     continue

        _push(sym, px, ticker.lastSize or 0.0)

        action       = t.get("action", "BUY").upper()
        target_price = float(t["target_price"])
        score        = t.get("opportunity_score", 0)
        triggered    = (action == "BUY"  and px <= target_price) or \
                       (action == "SELL" and px >= target_price)
        if not triggered:
            continue

        bw, sw, wall_str, wall_ratio = detect_walls(sym)
        if action == "BUY" and sw:
            ms_log(sym, score, wall_str, "BLOCKED:WALL",
                   f"sell-wall x{wall_ratio:.1f} auf Ask")
            continue

        div, vpa_str = vpa_divergence(sym)
        if div:
            ms_log(sym, score, wall_str, "BLOCKED:VPA", vpa_str)
            continue

        _execute(ib, t, px)
        break  # Anti-Burst: max 1 Trade pro Zyklus


# ── Expire Check ──────────────────────────────────────────────────────────────
def _expire_check(ib) -> None:
    now = _now_cet().isoformat()
    for tid, t in list(_active.items()):
        if t.get("expires", "") and now > t["expires"]:
            ms_log(t["symbol"], t.get("opportunity_score", 0),
                   "EXPIRED        ", "EXPIRED", "nach 21:00 MEZ")
            _patch_target(tid, {"status": "EXPIRED"})
            _active.pop(tid, None)
            if not PAPER_MODE:
                _unsub(ib, t["symbol"])


# ── Hauptschleife ─────────────────────────────────────────────────────────────
async def main() -> None:
    global _ib, _last_mtime, _reconnecting
    global _equity_start, _pnl_realized_prev, _excel_exported_today

    mode_str = "PAPER (Paper-Broker + Yahoo Finance)" if PAPER_MODE else "LIVE (IBKR)"
    print("=" * 70)
    print(f"  executor.py  -  The Sniper  [{mode_str}]")
    print(f"  Confidence:    >= {CONFIDENCE_MIN:.0%}  (AUTO-STRIKE, kein Tageslimit)")
    if not PAPER_MODE:
        print(f"  L2 Wall:       x{WALL_RATIO_BLOCK:.0f} Block  |  VPA-Drop: -{VPA_VOL_DROP:.0%}")
        print(f"  Slippage:      {SLIP_LOW:.2%}/{SLIP_MED:.2%}/{SLIP_HIGH:.2%} adaptiv  "
              f"|  Block >{VOL_BLOCK:.0%}")
    else:
        print(f"  Slippage:      0.10% simuliert  |  Startkapital: ${PAPER_STARTING_CASH_USD:,.2f}")
    print(f"  Excel-Export:  {EXCEL_PATH}  (21:00 MEZ + Shutdown)")
    print("=" * 70)

    # ── Verbindung / Startwerte ───────────────────────────────────────────────
    ib = None

    if PAPER_MODE:
        print(f"\n[PAPER] Kein IBKR nötig — Paper-Portfolio geladen")
        summary = _pb.get_summary()
        print(f"[PAPER] Equity: ${summary['equity_usd']:,.2f}  "
              f"Cash: ${summary['cash_usd']:,.2f}  "
              f"P&L: ${summary['total_pnl_usd']:+,.2f}")
        _equity_start      = summary["equity_usd"]
        _pnl_realized_prev = summary["realized_pnl"]
    else:
        # ── IBKR verbinden ────────────────────────────────────────────────────
        async def _connect():
            ib_ = IB()
            ib_.errorEvent      += _on_error
            ib_.orderStatusEvent += _on_fill
            await ib_.connectAsync(IBKR_HOST, IBKR_PORT, clientId=CLIENT_ID, readonly=False)
            return ib_

        print(f"\n[IBKR] Verbinde {IBKR_HOST}:{IBKR_PORT} clientId={CLIENT_ID} ...")
        while True:
            try:
                ib = await _connect()
                break
            except Exception as exc:
                print(f"[IBKR] Fehler: {exc} -> retry in {RECONNECT_DELAY_S}s")
                await asyncio.sleep(RECONNECT_DELAY_S)

        _ib  = ib
        accs = ib.managedAccounts()
        print(f"[IBKR] Verbunden  Account: {accs[0] if accs else '?'}")

        _equity_start      = _get_equity(ib)
        _pnl_realized_prev = _get_realized_pnl(ib)

    _write_report_header()
    print(f"[START] Equity: ${_equity_start:,.2f}  Realized PnL-Start: ${_pnl_realized_prev:.2f}")

    print(f"\n{'─'*70}")
    print(f"{'[HH:MM:SS.mmm]':20s} {'[Sym]':9s} {'[Scr]':8s} "
          f"{'[Orderbook-Wall]':22s} [Action]")
    print(f"{'─'*70}")

    # ── Event-Loop ────────────────────────────────────────────────────────────
    while True:

        if not PAPER_MODE:
            # ── Live-Modus: Reconnect-Logik ───────────────────────────────────
            if _reconnecting or not ib.isConnected():
                print(f"[IBKR] Reconnect in {RECONNECT_DELAY_S}s ...")
                _subs_l1.clear()
                _subs_l2.clear()
                await asyncio.sleep(RECONNECT_DELAY_S)
                try:
                    ib = await _connect()
                    _ib = ib
                    _reconnecting = False
                    print("[IBKR] Wiederverbunden.")
                    ib.errorEvent       += _on_error
                    ib.orderStatusEvent += _on_fill
                except Exception as exc:
                    print(f"[IBKR] Reconnect fehlgeschlagen: {exc}")
                    continue

        # Shutdown-Flag pruefen (von main.py geschrieben)
        if SHUTDOWN_FLAG.exists():
            print("\n[SHUTDOWN] shutdown.flag erkannt -> Excel exportieren...")
            export_excel()
            SHUTDOWN_FLAG.unlink(missing_ok=True)
            print("[SHUTDOWN] Fertig. executor.py beendet.")
            break

        # End-of-Day Excel-Export (21:00 MEZ, einmal pro Tag)
        if is_eod() and not _excel_exported_today:
            print("\n[EOD] 21:00 MEZ -> Excel-Export...")
            export_excel()
            _excel_exported_today = True
        elif not is_eod():
            _excel_exported_today = False

        # targets.json auf Aenderungen pruefen
        try:
            mtime = TARGETS_FILE.stat().st_mtime if TARGETS_FILE.exists() else 0.0
        except Exception:
            mtime = 0.0
        if mtime != _last_mtime:
            _last_mtime = mtime
            _reload(ib)   # ib ist None im Paper-Modus → _reload ignoriert IBKR-Calls

        if PAPER_MODE:
            # Paper-Modus: Preise via Yahoo Finance (kein ib.sleep)
            _tick_check_paper()
            _expire_check(None)
            await asyncio.sleep(POLL_S)
        else:
            # Live-Modus: Ticks via IBKR-Streaming
            ib.sleep(TICK_SLEEP_S)
            _tick_check(ib)
            _expire_check(ib)
            await asyncio.sleep(POLL_S - TICK_SLEEP_S)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[EXIT] Ctrl+C -> Excel-Export...")
        export_excel()
        if _ib and _ib.isConnected():
            _ib.disconnect()
        print("[EXIT] Sniper beendet.")
