#!/usr/bin/env python3
"""
live_core_trader.py — Regelbasierter Daily-Core-Runner
=======================================================
Ersetzt den RL-Daily-Agent (OOS-Fail 2026) durch die Strategie, die in
honest_eval.py mit Kosten gegen SPY Buy&Hold bestanden hat.

Kernprinzip: "What you backtest is what you trade."
  · Signal-Logik wird 1:1 aus honest_eval importiert (strat_sma_filter,
    strat_vol_target, strat_buy_hold) — kein zweiter Code-Pfad.
  · Signal am Close von Tag t (nur abgeschlossene Tagesbars), Ausfuehrung
    beim naechsten Lauf (Open/Intraday t+1) = lag 1 wie im Backtest.
  · Pro Signaltag wird hoechstens einmal gehandelt (State-Datei).
  · Eigenes Kapital-Budget (CORE_CAPITAL_USD), damit der Core neben dem
    Pennystock-Executor im selben Paper-Portfolio laufen kann.

Aufruf:
  python live_core_trader.py --once            einmal pruefen & handeln
  python live_core_trader.py --interval 900    Endlosschleife (Standard)
  python live_core_trader.py --status          Zustand anzeigen
  python live_core_trader.py --reset-state     State loeschen (Positionen bleiben)
"""

from __future__ import annotations

import csv
import json
import logging
import math
import signal
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

import honest_eval as he
from config import PAPER_MODE

try:
    from config import (CORE_STRATEGY, CORE_CAPITAL_USD, CORE_MAX_LEVERAGE,
                        CORE_MIN_TRADE_USD)
except ImportError:                      # config.py aelter als dieser Runner
    CORE_STRATEGY      = "qqq_sma200_band2"
    CORE_CAPITAL_USD   = 5_000.0
    CORE_MAX_LEVERAGE  = 1.0
    CORE_MIN_TRADE_USD = 25.0

logger = logging.getLogger("core_trader")

ET          = ZoneInfo("America/New_York")
LOGS_DIR    = Path("logs")
STATE_FILE  = LOGS_DIR / "core_trader_state.json"
TRADES_FILE = LOGS_DIR / "core_trades.csv"
EQUITY_FILE = LOGS_DIR / "core_equity.csv"
DEFAULT_INTERVAL = 900          # Sekunden zwischen Pruefungen
HISTORY_DAYS     = 500          # genug fuer SMA200 + Puffer

# ── Strategie-Katalog (identisch zu honest_eval.build_strategies) ────────────
# Kennzahlen: honest_eval 2016-01..2026-08 mit Kosten, CAGR / Sharpe / MaxDD
STRATEGIES: Dict[str, Dict] = {
    "qqq_sma200_band2": dict(                      # 15.9 % / 0.83 / -21.7 %
        fn=he.strat_sma_filter, kw=dict(sym="QQQ", n=200, band=0.02),
        syms=["QQQ"], desc="Long QQQ wenn QQQ > SMA200 (+-2 % Hysterese), sonst Cash"),
    "qqq_sma200": dict(                            # 16.1 % / 0.84 / -23.0 %
        fn=he.strat_sma_filter, kw=dict(sym="QQQ", n=200),
        syms=["QQQ"], desc="Long QQQ wenn QQQ > SMA200, sonst Cash"),
    "qqq_vt20_max2": dict(                         # 17.6 % / 0.81 / -21.8 % (2010+: -37 %)
        fn=he.strat_vol_target, kw=dict(sym="QQQ", target_vol=0.20, max_lev=2.0),
        syms=["QQQ"], desc="QQQ Vol-Targeting 20 %, max 2x, SMA200-Gate (braucht Margin)"),
    "spy_sma200_band2": dict(                      # 11.4 % / 0.76 / -18.2 %
        fn=he.strat_sma_filter, kw=dict(sym="SPY", n=200, band=0.02),
        syms=["SPY"], desc="Long SPY wenn SPY > SMA200 (+-2 % Hysterese), sonst Cash"),
    "qqq_buy_hold": dict(                          # 20.0 % / 0.83 / -35.1 %
        fn=he.strat_buy_hold, kw=dict(sym="QQQ"),
        syms=["QQQ"], desc="QQQ Buy & Hold"),
    "spy_buy_hold": dict(                          # 15.1 % / 0.76 / -33.7 %  (Benchmark)
        fn=he.strat_buy_hold, kw=dict(sym="SPY"),
        syms=["SPY"], desc="SPY Buy & Hold"),
}


# ── State ────────────────────────────────────────────────────────────────────
class CoreState:
    def __init__(self):
        self.strategy         = CORE_STRATEGY
        self.core_cash        = float(CORE_CAPITAL_USD)   # Budget-Ledger des Core
        self.shares: Dict[str, float] = {}                # vom Core gehaltene Stuecke
        self.last_signal_date: Optional[str] = None       # letzter verarbeiteter Signaltag
        self.last_weights: Dict[str, float] = {}
        self.last_run: Optional[str] = None
        self.n_trades         = 0

    def to_dict(self) -> Dict:
        return dict(self.__dict__)

    def save(self) -> None:
        LOGS_DIR.mkdir(exist_ok=True)
        STATE_FILE.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls) -> "CoreState":
        s = cls()
        if STATE_FILE.exists():
            try:
                d = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                for k, v in d.items():
                    if hasattr(s, k):
                        setattr(s, k, v)
            except Exception as e:
                logger.warning("State nicht lesbar (%s) — starte frisch", e)
        if s.strategy != CORE_STRATEGY:
            logger.warning("Strategie gewechselt: %s -> %s (Positionen werden auf "
                           "neue Zielgewichte rebalanciert)", s.strategy, CORE_STRATEGY)
            s.strategy = CORE_STRATEGY
            s.last_signal_date = None
        return s


# ── Broker-Abstraktion ───────────────────────────────────────────────────────
class Broker:
    """Paper: paper_broker.execute_order (gemeinsames Paper-Portfolio).
       Live:  ib_insync MarketOrder (clientId 10)."""

    def __init__(self, paper: bool):
        self.paper = paper
        self._ib = None

    def connect(self) -> bool:
        if self.paper:
            return True
        try:
            from ib_insync import IB
            from config import IBKR_HOST, IBKR_PORT
            self._ib = IB()
            self._ib.connect(IBKR_HOST, IBKR_PORT, clientId=10, timeout=15)
            return True
        except Exception as e:
            logger.error("IBKR-Verbindung fehlgeschlagen: %s", e)
            return False

    def disconnect(self) -> None:
        if self._ib is not None:
            try:
                self._ib.disconnect()
            except Exception:
                pass
            self._ib = None

    def price(self, sym: str) -> Optional[float]:
        import market_data as md
        p = md.get_price(sym, "STK")
        return float(p) if p and p > 0 else None

    def order(self, sym: str, action: str, qty: int, note: str) -> Optional[float]:
        """Gibt Fill-Preis zurueck oder None."""
        if self.paper:
            import paper_broker as pb
            t = pb.execute_order(sym, "STK", action, qty, note=note)
            if t.get("status") != "FILLED":
                logger.error("Paper-Order abgelehnt: %s", t.get("error"))
                return None
            return float(t["price"])
        try:
            from ib_insync import Stock, MarketOrder
            c = Stock(sym, "SMART", "USD")
            self._ib.qualifyContracts(c)
            trade = self._ib.placeOrder(c, MarketOrder(action, qty))
            self._ib.sleep(5)
            if trade.fills:
                return float(trade.fills[-1].execution.price)
            logger.warning("IBKR: kein Fill innerhalb 5 s (%s %s x%d) — Status %s",
                           action, sym, qty, trade.orderStatus.status)
            return None
        except Exception as e:
            logger.error("IBKR-Order Fehler %s %s x%d: %s", action, sym, qty, e)
            return None


# ── Signal ───────────────────────────────────────────────────────────────────
def completed_daily_closes(syms: List[str], refresh: bool = True) -> pd.DataFrame:
    """Tagesschlusskurse aus dem honest_eval-Cache, ohne die noch laufende
    Tagesbar (yfinance liefert waehrend der Session eine unvollstaendige Bar)."""
    now_et = datetime.now(ET)
    end    = now_et.strftime("%Y-%m-%d")
    start  = (now_et - timedelta(days=HISTORY_DAYS)).strftime("%Y-%m-%d")
    bars   = he.load_daily(syms, start, end, refresh=refresh)
    close  = pd.DataFrame({s: b["close"] for s, b in bars.items()}).sort_index().dropna(how="all")
    if close.empty:
        return close
    last = close.index[-1].date()
    session_open = now_et.weekday() < 5 and now_et.time() < datetime.strptime("16:05", "%H:%M").time()
    if last == now_et.date() and session_open:
        close = close.iloc[:-1]                 # heutige Bar ist noch nicht fertig
    return close


def target_weights(strategy: str, close: pd.DataFrame) -> Dict[str, float]:
    spec = STRATEGIES[strategy]
    w = spec["fn"](close, **spec["kw"]).iloc[-1]
    out = {}
    for sym, v in w.items():
        v = float(v)
        if math.isnan(v):
            v = 0.0
        out[sym] = max(0.0, min(v, CORE_MAX_LEVERAGE))     # long-only, gekappt
    return out


# ── Trader ───────────────────────────────────────────────────────────────────
class CoreTrader:
    def __init__(self, interval: int = DEFAULT_INTERVAL):
        if CORE_STRATEGY not in STRATEGIES:
            raise SystemExit(f"Unbekannte CORE_STRATEGY '{CORE_STRATEGY}'. "
                             f"Verfuegbar: {', '.join(STRATEGIES)}")
        self.spec     = STRATEGIES[CORE_STRATEGY]
        self.syms     = list(self.spec["syms"])
        self.interval = interval
        self.state    = CoreState.load()
        self.broker   = Broker(paper=PAPER_MODE)
        self._stop    = False
        signal.signal(signal.SIGINT, self._shutdown)
        signal.signal(signal.SIGTERM, self._shutdown)

    def _shutdown(self, *_):
        logger.info("Shutdown angefordert ...")
        self._stop = True

    # -- Buchhaltung ---------------------------------------------------------
    def core_equity(self, prices: Dict[str, float]) -> float:
        return self.state.core_cash + sum(q * prices.get(s, 0.0)
                                          for s, q in self.state.shares.items())

    def _log_trade(self, ts: str, sym: str, action: str, qty: int, fill: float,
                   w: float, sig_date: str) -> None:
        LOGS_DIR.mkdir(exist_ok=True)
        new = not TRADES_FILE.exists()
        with TRADES_FILE.open("a", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            if new:
                wr.writerow(["timestamp", "signal_date", "strategy", "symbol", "action",
                             "qty", "fill", "value_usd", "target_weight", "mode"])
            wr.writerow([ts, sig_date, CORE_STRATEGY, sym, action, qty, f"{fill:.4f}",
                         f"{qty * fill:.2f}", f"{w:.3f}", "PAPER" if PAPER_MODE else "LIVE"])

    def _log_equity(self, ts: str, equity: float, prices: Dict[str, float]) -> None:
        LOGS_DIR.mkdir(exist_ok=True)
        new = not EQUITY_FILE.exists()
        with EQUITY_FILE.open("a", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            if new:
                wr.writerow(["timestamp", "strategy", "core_equity", "core_cash", "positions", "weights"])
            wr.writerow([ts, CORE_STRATEGY, f"{equity:.2f}", f"{self.state.core_cash:.2f}",
                         json.dumps(self.state.shares), json.dumps(self.state.last_weights)])

    # -- Ein Zyklus -----------------------------------------------------------
    def run_once(self, refresh: bool = True) -> None:
        now = datetime.now()
        close = completed_daily_closes(self.syms, refresh=refresh)
        if close.empty or len(close) < 210:
            logger.warning("Zu wenig Tagesdaten (%d Bars) — ueberspringe", len(close))
            return
        sig_date = str(close.index[-1].date())
        weights  = target_weights(CORE_STRATEGY, close)
        self.state.last_run = now.isoformat(timespec="seconds")

        if self.state.last_signal_date == sig_date:
            logger.info("Signal %s bereits ausgefuehrt (w=%s). Naechste Bar abwarten.",
                        sig_date, weights)
            self.state.save()
            return

        prices = {s: self.broker.price(s) for s in self.syms}
        if any(p is None for p in prices.values()):
            logger.warning("Kein Live-Preis fuer %s — Zyklus abgebrochen",
                           [s for s, p in prices.items() if p is None])
            return

        equity = self.core_equity(prices)
        logger.info("Signal %s | %s | Zielgewichte %s | Core-Equity $%.2f",
                    sig_date, CORE_STRATEGY, weights, equity)

        for sym in self.syms:
            w, px = weights[sym], prices[sym]
            tgt_qty = int(math.floor(w * equity / px))
            cur_qty = int(self.state.shares.get(sym, 0))
            d = tgt_qty - cur_qty
            if d == 0 or abs(d) * px < CORE_MIN_TRADE_USD:
                logger.info("  %s: halte %d Stk (Ziel %d, w=%.2f)", sym, cur_qty, tgt_qty, w)
                continue
            action = "BUY" if d > 0 else "SELL"
            fill = self.broker.order(sym, action, abs(d), note=f"CORE {CORE_STRATEGY} sig {sig_date}")
            if fill is None:
                logger.error("  %s %s x%d NICHT ausgefuehrt", action, sym, abs(d))
                continue
            self.state.core_cash -= d * fill
            self.state.shares[sym] = cur_qty + d
            if self.state.shares[sym] == 0:
                del self.state.shares[sym]
            self.state.n_trades += 1
            ts = now.isoformat(timespec="seconds")
            self._log_trade(ts, sym, action, abs(d), fill, w, sig_date)
            logger.info("  %s %s x%d @ %.2f  (w=%.2f, Cash danach $%.2f)",
                        action, sym, abs(d), fill, w, self.state.core_cash)

        self.state.last_signal_date = sig_date
        self.state.last_weights     = weights
        self.state.save()
        self._log_equity(now.isoformat(timespec="seconds"), self.core_equity(prices), prices)

    # -- Schleife -------------------------------------------------------------
    def start(self) -> None:
        logger.info("=" * 60)
        logger.info("  CORE TRADER — %s", CORE_STRATEGY)
        logger.info("  %s", self.spec["desc"])
        logger.info("  Paper: %s | Budget: $%.0f | Max-Hebel: %.1fx | Intervall: %ds",
                    PAPER_MODE, CORE_CAPITAL_USD, CORE_MAX_LEVERAGE, self.interval)
        logger.info("=" * 60)
        if not self.broker.connect():
            return
        try:
            while not self._stop:
                try:
                    self.run_once()
                except Exception as e:           # Netz/Daten-Fehler: weiterlaufen
                    logger.exception("Zyklus-Fehler: %s", e)
                for _ in range(self.interval):
                    if self._stop:
                        break
                    time.sleep(1)
        finally:
            self.broker.disconnect()
            self.state.save()
            logger.info("Core Trader beendet.")


def print_status() -> None:
    s = CoreState.load()
    print(json.dumps(s.to_dict(), indent=2))
    if TRADES_FILE.exists():
        print("\nLetzte Trades:")
        print(TRADES_FILE.read_text(encoding="utf-8").strip().splitlines()[-6:])


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Gamebreaking Daily Core Trader (regelbasiert)")
    ap.add_argument("--interval", type=int, default=DEFAULT_INTERVAL)
    ap.add_argument("--once", action="store_true", help="einmal ausfuehren und beenden")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--reset-state", action="store_true")
    ap.add_argument("--no-refresh", action="store_true", help="nur Cache, kein Download")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
                        datefmt="%H:%M:%S")
    if args.reset_state:
        if STATE_FILE.exists():
            STATE_FILE.unlink()
        logger.info("State geloescht.")
        return
    if args.status:
        print_status()
        return

    trader = CoreTrader(interval=args.interval)
    if args.once:
        if trader.broker.connect():
            try:
                trader.run_once(refresh=not args.no_refresh)
            finally:
                trader.broker.disconnect()
    else:
        trader.start()


if __name__ == "__main__":
    main()
