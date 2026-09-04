#!/usr/bin/env python3
"""
paper_broker.py — Internes Paper-Trading-Portfolio
===================================================
Simuliert Order-Ausführung mit realen Preisen von Yahoo Finance.
Persistiert Portfolio in paper_portfolio.json (atomar, thread-safe).

Features:
  · Long + Short-Positionen   (alle Asset-Klassen: STK, CRYPTO, FUT, CASH)
  · Crypto-Shorting simuliert  (negative qty = Short)
  · Futures mit 1+ Kontrakten
  · Slippage-Simulation        (Standard: 0.1%, konfigurierbar)
  · Vollständiges P&L-Tracking (unrealisiert + realisiert + Equity-Kurve)
  · Thread-safe via Lock       (parallel mit analyst + executor nutzbar)
  · Panic-Stop                 (schließt alle Positionen auf einmal)

Kompatibel mit dem Format von ib_insync-Positionen:
  get_positions() gibt Liste von dicts zurück mit denselben Feldern
  wie fetch_portfolio() im IBKR-Modus (symbol, qty, avg_cost, price, …).
"""

import json
import threading
import time
import shutil
from datetime import datetime
from pathlib import Path

import market_data as md

try:
    from config import (
        PAPER_STARTING_CASH_USD,
        PAPER_PORTFOLIO_FILE,
        PAPER_SLIPPAGE_PCT,
    )
except ImportError:
    PAPER_STARTING_CASH_USD = 10_000.0
    PAPER_PORTFOLIO_FILE    = "paper_portfolio.json"
    PAPER_SLIPPAGE_PCT      = 0.001

_lock = threading.Lock()
_path = Path(PAPER_PORTFOLIO_FILE)


# ── Portfolio-Struktur ────────────────────────────────────────────────────────
def _default() -> dict:
    return {
        "cash_usd":     PAPER_STARTING_CASH_USD,
        "positions":    {},          # {symbol: {qty, avg_cost, sec_type, exchange}}
        "realized_pnl": 0.0,
        "trades":       [],          # vollständige Trade-Liste
        "equity_log":   [],          # {time, balance, cum_pnl} nach jedem Trade
        "created_at":   datetime.now().isoformat(),
        "last_updated": datetime.now().isoformat(),
    }


def _load() -> dict:
    if _path.exists():
        try:
            return json.loads(_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return _default()


def _save(pf: dict) -> None:
    pf["last_updated"] = datetime.now().isoformat()
    tmp = _path.with_suffix(".tmp")
    tmp.write_text(json.dumps(pf, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.move(str(tmp), str(_path))


# ── Öffentliche API ───────────────────────────────────────────────────────────

def reset() -> None:
    """Setzt Paper-Portfolio auf Startwerte zurück."""
    with _lock:
        _save(_default())
    print(f"[PAPER] Portfolio zurueckgesetzt  ->  Kapital: ${PAPER_STARTING_CASH_USD:,.2f} USD")


def get_equity() -> float:
    """
    Net Liquidation Value = Cash + Marktwert aller offenen Positionen.
    Nutzt aktuelle Yahoo-Finance-Preise.
    """
    with _lock:
        pf = _load()

    cash = float(pf.get("cash_usd", PAPER_STARTING_CASH_USD))
    return cash + _calc_market_value(pf)


def get_realized_pnl() -> float:
    with _lock:
        pf = _load()
    return float(pf.get("realized_pnl", 0.0))


def get_unrealized_pnl() -> float:
    with _lock:
        pf = _load()
    return _calc_unrealized(pf)


def _calc_market_value(pf: dict) -> float:
    """Marktwert aller Positionen (Short = negativ)."""
    total = 0.0
    for sym, pos in pf.get("positions", {}).items():
        qty = float(pos.get("qty", 0))
        if qty == 0:
            continue
        avg_cost = float(pos.get("avg_cost", 0))
        price = md.get_price(sym, pos.get("sec_type", "STK")) or avg_cost
        total += price * qty
    return total


def _calc_unrealized(pf: dict) -> float:
    total = 0.0
    for sym, pos in pf.get("positions", {}).items():
        qty      = float(pos.get("qty", 0))
        avg_cost = float(pos.get("avg_cost", 0))
        sec_type = pos.get("sec_type", "STK")
        if qty == 0:
            continue
        price = md.get_price(sym, sec_type) or avg_cost
        total += (price - avg_cost) * qty
    return total


def get_positions() -> list[dict]:
    """
    Alle offenen Positionen im IBKR-kompatiblen Format.
    Sortiert nach absolutem unrealisiertem P&L (größte Bewegung oben).
    """
    with _lock:
        pf = _load()

    rows: list[dict] = []
    for sym, pos in pf.get("positions", {}).items():
        qty = float(pos.get("qty", 0))
        if qty == 0:
            continue

        avg_cost = float(pos.get("avg_cost", 0.0))
        sec_type = pos.get("sec_type", "STK")
        price    = md.get_price(sym, sec_type) or avg_cost
        pnl_abs  = (price - avg_cost) * qty
        pnl_pct  = (price - avg_cost) / avg_cost * 100.0 if avg_cost else 0.0

        rows.append({
            "symbol":   sym,
            "sec_type": sec_type,
            "exchange": pos.get("exchange", "PAPER"),
            "con_id":   hash(sym) % 999_999,
            "currency": "USD",
            "qty":      qty,
            "avg_cost": avg_cost,
            "price":    price,
            "src":      "Yahoo",
            "pnl_abs":  pnl_abs,
            "pnl_pct":  pnl_pct,
        })

    return sorted(rows, key=lambda r: abs(r["pnl_abs"]), reverse=True)


def get_today_trades() -> list[dict]:
    with _lock:
        pf = _load()
    return pf.get("trades", [])


def get_summary() -> dict:
    """Kompakte Portfolio-Übersicht für Logging und Dashboard-Panels."""
    pf        = _load()
    cash      = float(pf.get("cash_usd", PAPER_STARTING_CASH_USD))
    unrealized = _calc_unrealized(pf)
    realized  = float(pf.get("realized_pnl", 0.0))
    equity    = cash + _calc_market_value(pf)
    total_pnl = equity - PAPER_STARTING_CASH_USD
    return {
        "equity_usd":     round(equity, 2),
        "start_usd":      PAPER_STARTING_CASH_USD,
        "cash_usd":       round(cash, 2),
        "total_pnl_usd":  round(total_pnl, 2),
        "realized_pnl":   round(realized, 2),
        "unrealized_pnl": round(unrealized, 2),
        "open_positions": sum(1 for p in pf.get("positions", {}).values()
                              if float(p.get("qty", 0)) != 0),
        "total_trades":   len(pf.get("trades", [])),
    }


# ── Order-Ausführung ──────────────────────────────────────────────────────────
def execute_order(
    symbol:   str,
    sec_type: str,
    action:   str,        # "BUY" oder "SELL"
    qty:      float,
    price:    float | None = None,
    order_id: str  = "",
    note:     str  = "",
) -> dict:
    """
    Führt eine Paper-Order aus.

    BUY  → Long eröffnen / Short schließen / Long erhöhen
    SELL → Short eröffnen / Long schließen / Short erhöhen

    Negative qty im Portfolio = Short-Position.
    Slippage wird auf Ausführungspreis aufgeschlagen.
    Returns dict mit allen Trade-Details (IBKR-Fill-kompatibel).
    """
    # Preis bestimmen
    exec_price = price or md.get_price(symbol, sec_type)
    if not exec_price or exec_price <= 0:
        msg = f"[PAPER] Kein Preis für {symbol} verfügbar – Order abgelehnt"
        print(msg)
        return {"error": msg, "status": "REJECTED"}

    # Slippage simulieren (realistisch: BUY teurer, SELL billiger)
    if action.upper() == "BUY":
        exec_price *= (1.0 + PAPER_SLIPPAGE_PCT)
    else:
        exec_price *= (1.0 - PAPER_SLIPPAGE_PCT)
    exec_price = round(exec_price, 6)

    signed_qty   = +abs(qty) if action.upper() == "BUY" else -abs(qty)
    trade_value  = exec_price * abs(qty)

    with _lock:
        pf        = _load()
        positions = pf.setdefault("positions", {})
        pos       = positions.get(symbol, {
            "qty": 0.0, "avg_cost": 0.0,
            "sec_type": sec_type, "exchange": "PAPER",
        })

        old_qty  = float(pos.get("qty", 0.0))
        old_avg  = float(pos.get("avg_cost", 0.0))
        new_qty  = old_qty + signed_qty
        realized = 0.0

        # ── Realized P&L berechnen ─────────────────────────────────────────────
        if old_qty != 0 and (old_qty > 0) != (new_qty >= 0):
            # Position wechselt Seite → vollständig geschlossen
            closed_qty = -old_qty
            realized   = (exec_price - old_avg) * closed_qty
        elif old_qty != 0 and abs(new_qty) < abs(old_qty):
            # Position wird reduziert
            reduced_qty = old_qty - new_qty
            realized    = (exec_price - old_avg) * reduced_qty

        pf["realized_pnl"] = float(pf.get("realized_pnl", 0.0)) + realized

        # ── Neue Position / Avg-Cost berechnen ────────────────────────────────
        if new_qty == 0:
            positions.pop(symbol, None)
        else:
            same_dir = (old_qty == 0) or (old_qty > 0) == (signed_qty > 0)
            if same_dir and old_qty != 0:
                # Aufstocken in gleiche Richtung → neuen Avg-Cost berechnen
                total_cost = old_avg * abs(old_qty) + exec_price * abs(signed_qty)
                new_avg    = total_cost / abs(new_qty)
            else:
                # Erste Position oder Richtungswechsel → neuer Einstiegspreis
                new_avg = exec_price

            positions[symbol] = {
                "qty":      new_qty,
                "avg_cost": round(new_avg, 6),
                "sec_type": sec_type,
                "exchange": "PAPER",
            }

        # ── Cash anpassen ─────────────────────────────────────────────────────
        pf["cash_usd"] = float(pf.get("cash_usd", PAPER_STARTING_CASH_USD)) \
                         - signed_qty * exec_price

        # ── Equity für Log ────────────────────────────────────────────────────
        cash       = float(pf["cash_usd"])
        equity     = cash + _calc_market_value(pf)
        cum_pnl    = equity - PAPER_STARTING_CASH_USD
        now_str    = datetime.now().strftime("%H:%M:%S")

        # ── Trade-Eintrag ─────────────────────────────────────────────────────
        trade: dict = {
            "time":       now_str,
            "timestamp":  datetime.now().isoformat(),
            "symbol":     symbol,
            "sec_type":   sec_type,
            "action":     action.upper(),
            "qty":        abs(qty),
            "price":      exec_price,
            "value_usd":  round(trade_value, 2),
            "pnl_delta":  round(realized, 2),
            "order_id":   order_id or f"PAPER-{int(time.time()*1000)}",
            "note":       note,
            "status":     "FILLED",
        }
        pf.setdefault("trades", []).append(trade)

        eq_entry = {
            "time":    now_str,
            "balance": round(equity, 2),
            "cum_pnl": round(cum_pnl, 2),
        }
        pf.setdefault("equity_log", []).append(eq_entry)

        _save(pf)

    direction = "LONG" if signed_qty > 0 else "SHORT"
    print(
        f"  [PAPER] {action.upper()} {abs(qty):.4f} {symbol} ({direction})"
        f" @ ${exec_price:.4f}  Wert=${trade_value:,.2f}"
        f"  PnL-Delta=${realized:+.2f}  Equity=${equity:,.2f}"
    )
    return trade


# ── Panic-Stop ────────────────────────────────────────────────────────────────
def panic_close_all() -> list[dict]:
    """
    Schließt sofort ALLE offenen Positionen zu aktuellen Yahoo-Finance-Preisen.
    Entspricht reqGlobalCancel() im IBKR-Modus.
    Returns Liste aller ausgeführten Schließungs-Trades.
    """
    positions = get_positions()
    if not positions:
        print("[PAPER] Panic-Stop: keine offenen Positionen.")
        return []

    print(f"[PAPER] !! PANIC-STOP !! Schließe {len(positions)} Positionen …")
    trades = []
    for pos in positions:
        sym   = pos["symbol"]
        qty   = pos["qty"]
        stype = pos["sec_type"]
        # Schließen = Gegenrichtung
        close_action = "SELL" if qty > 0 else "BUY"
        t = execute_order(sym, stype, close_action, abs(qty), note="PANIC_STOP")
        trades.append(t)

    summary = get_summary()
    print(
        f"[PAPER] Panic-Stop abgeschlossen.  "
        f"Total P&L: ${summary['total_pnl_usd']:+,.2f}"
    )
    return trades
