#!/usr/bin/env python3
"""
live_rl_trader.py  --  RL-Agent Live Trading Integration
=========================================================
Stufe 4: Live-Integration

Verbindet den trainierten PPO RL-Agenten mit dem Live-Markt:
  1. Baut Observation Space aus Live-Daten (Features, Regime, Portfolio)
  2. RL-Agent gibt Action -> wird in IBKR/Paper Orders uebersetzt
  3. Alle Trades geloggt in trades_rl.csv
  4. Fallback auf ML v4 bei Degradation (5 Verlusttrades oder DD >10%)

Aufruf:
  python live_rl_trader.py                  # Standard (Paper-Modus aus config.py)
  python live_rl_trader.py --interval 60    # Alle 60 Sekunden
  python live_rl_trader.py --once           # Einmal ausfuehren und beenden
"""

from __future__ import annotations

import os
import sys
import csv
import json
import time
import signal
import logging
import traceback
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import numpy as np
import pandas as pd

from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    PAPER_MODE, ML_VERSION, IBKR_HOST, IBKR_PORT,
    CLIENT_ID_EXECUTOR, MAX_CONCURRENT_TRADES, AUTOPILOT_LIMIT_EUR,
)
from analyst_ml import FeatureEngineer, FEATURE_COLS
from regime_detector import RegimeDetector
from trading_env import (
    N_FEATURES, N_PORTFOLIO_FEATS, N_GLOBAL_FEATS,
    HOLD, BUY_25, BUY_50, BUY_100, SELL_50, SELL_100, SHORT_25, SHORT_50,
    MAX_POS_PCT,
)
from rl_agent import MODELS_DIR, get_wf_folds, RLPolicy

# ── Konfiguration ────────────────────────────────────────────────────────────

DEFAULT_INTERVAL    = 30        # Sekunden zwischen Zyklen
FALLBACK_CONSEC     = 5         # Verluste in Folge -> Fallback
FALLBACK_DD_PCT     = 10.0      # Max Drawdown % -> Fallback
TRADES_LOG          = Path("trades_rl.csv")
STATE_FILE          = Path("live_rl_state.json")
DEFAULT_TICKERS     = ["AAPL", "TSLA", "NVDA", "AMD", "GME", "AMC",
                        "SH", "SQQQ"]

# Observation-Shape-Konstanten des trainierten Modells (unveraenderlich)
MODEL_N_FEATURES = 42   # FEATURE_COLS-Laenge zum Trainingszeitpunkt (vor Stufe 5)
MODEL_N_TICKERS  = 10   # Ticker-Slots im trainierten Modell

RL_BUY_ACTIONS  = {BUY_25, BUY_50, BUY_100}
RL_SELL_ACTIONS = {SELL_50, SELL_100}

logger = logging.getLogger("live_rl")


# ── State Management ─────────────────────────────────────────────────────────

class TraderState:
    """Persistenter Zustand des Live-Traders."""

    def __init__(self):
        self.mode:            str   = "rl"      # "rl" oder "ml_v4_fallback"
        self.consecutive_losses: int = 0
        self.peak_equity:     float = 0.0
        self.current_dd_pct:  float = 0.0
        self.total_trades:    int   = 0
        self.winning_trades:  int   = 0
        self.last_cycle:      str   = ""
        self.fallback_reason: str   = ""

    def save(self) -> None:
        STATE_FILE.write_text(json.dumps(self.__dict__, indent=2), encoding="utf-8")

    @classmethod
    def load(cls) -> "TraderState":
        state = cls()
        if STATE_FILE.exists():
            try:
                data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                for k, v in data.items():
                    if hasattr(state, k):
                        setattr(state, k, v)
            except Exception:
                pass
        return state


# ── Trade Logger ─────────────────────────────────────────────────────────────

def _log_trade(
    timestamp: str, ticker: str, action: str, qty: int, price: float,
    confidence: float, regime: str, pnl: float, mode: str,
) -> None:
    """Schreibt einen Trade in trades_rl.csv."""
    header_needed = not TRADES_LOG.exists()
    with open(TRADES_LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if header_needed:
            writer.writerow([
                "timestamp", "ticker", "action", "qty", "price",
                "confidence", "regime", "pnl", "mode",
            ])
        writer.writerow([
            timestamp, ticker, action, qty, round(price, 4),
            round(confidence, 3), regime, round(pnl, 2), mode,
        ])


# ── RL Model Loader ─────────────────────────────────────────────────────────

class LiveRLModel:
    """Laedt und verwaltet das aktive RL-Modell."""

    def __init__(self, tickers: List[str]):
        self.tickers = tickers
        self.model = None
        self._loaded_fold: Optional[int] = None

    def load_latest(self) -> bool:
        """Laedt das neueste verfuegbare Modell (hoechster Fold-Index)."""
        from stable_baselines3 import PPO

        # Finde das neueste Modell
        model_files = sorted(MODELS_DIR.glob("rl_agent_fold_*.zip"))
        if not model_files:
            logger.error("Keine RL-Modelle gefunden in %s", MODELS_DIR)
            return False

        latest = model_files[-1]
        fold_n = int(latest.stem.split("_")[-1])

        try:
            # RLPolicy = PPO + VecNormalize-Stats (Obs werden wie im Training normalisiert)
            self.model = RLPolicy.load(fold_n)
            if self.model is None:
                raise FileNotFoundError(latest)
            self._loaded_fold = fold_n
            logger.info("RL-Modell geladen: %s (Fold %d, VecNormalize=%s)",
                        latest.name, fold_n, self.model.normalized)
            return True
        except Exception as e:
            logger.error("Fehler beim Laden: %s", e)
            return False

    def predict(self, obs: np.ndarray) -> np.ndarray:
        """Gibt Actions fuer alle Ticker zurueck."""
        if self.model is None:
            return np.array([HOLD] * len(self.tickers))

        try:
            action, _ = self.model.predict(obs.reshape(1, -1), deterministic=True)
            return np.array(action).flatten()
        except Exception as e:
            logger.warning("Predict-Fehler: %s", e)
            return np.array([HOLD] * len(self.tickers))


# ── Observation Builder ──────────────────────────────────────────────────────

class LiveObservationBuilder:
    """Baut RL-Observations aus Live-Marktdaten."""

    def __init__(self, tickers: List[str]):
        self.tickers = tickers
        self.feat_eng = FeatureEngineer()
        self.regime_det: Optional[RegimeDetector] = None
        self._load_regime()

    def _load_regime(self) -> None:
        regime_path = MODELS_DIR / "regime_detector.pkl"
        if regime_path.exists():
            try:
                import pickle
                with open(regime_path, "rb") as f:
                    self.regime_det = pickle.load(f)
                logger.info("Regime-Detektor geladen")
            except Exception as e:
                logger.warning("Regime-Detektor nicht ladbar: %s", e)

    def build_obs(
        self,
        prices: Dict[str, float],
        positions: Dict[str, dict],
        cash: float,
        equity: float,
        peak_equity: float,
        bars_history: Dict[str, pd.DataFrame],
    ) -> Tuple[np.ndarray, str]:
        """
        Baut Observation-Vektor + aktuellen Regime-String.

        Args:
            prices:       {symbol: current_price}
            positions:    {symbol: {qty, avg_cost, is_short}}
            cash:         Verfuegbares Cash
            equity:       Gesamtportfolio-Wert
            peak_equity:  Bisheriger Hoechststand
            bars_history: {symbol: DataFrame mit OHLCV der letzten 60+ Tage}

        Returns:
            (obs_vector, regime_string)
        """
        tot_eq = max(equity, 1.0)
        ticker_parts: List[np.ndarray] = []
        regime = "bull"

        for sym in self.tickers:
            # Feature-Vektor: nur die ersten MODEL_N_FEATURES Spalten (Trainings-Stand)
            feats = np.zeros(MODEL_N_FEATURES, dtype=np.float32)
            hist = bars_history.get(sym)
            if hist is not None and len(hist) >= 20:
                try:
                    feat_row = self.feat_eng.compute_single(hist, sym)
                    if feat_row is not None:
                        feats = np.array(
                            [float(feat_row.get(c, 0.0))
                             for c in FEATURE_COLS[:MODEL_N_FEATURES]],
                            dtype=np.float32,
                        )
                except Exception:
                    pass

            # Portfolio-Features
            pos = positions.get(sym, {})
            if pos:
                price = prices.get(sym, pos.get("avg_cost", 1.0))
                qty = pos.get("qty", 0)
                pos_pct    = (qty * price) / tot_eq
                avg_cost   = pos.get("avg_cost", price)
                unreal_pnl = ((price - avg_cost) * qty) / tot_eq
                is_short   = pos.get("is_short", False)
                is_long_f  = 0.0 if is_short else 1.0
                is_short_f = 1.0 if is_short else 0.0
                days_norm  = 0.5   # Approximation fuer Live
            else:
                pos_pct = unreal_pnl = days_norm = is_long_f = is_short_f = 0.0

            pf = np.array([pos_pct, unreal_pnl, days_norm, is_long_f, is_short_f],
                          dtype=np.float32)
            ticker_parts.append(np.concatenate([feats, pf]))

        # Auf MODEL_N_TICKERS auffuellen (fehlende Slots = Null-Vektor)
        pad_slot = np.zeros(MODEL_N_FEATURES + N_PORTFOLIO_FEATS, dtype=np.float32)
        while len(ticker_parts) < MODEL_N_TICKERS:
            ticker_parts.append(pad_slot.copy())

        # Globale Features
        cash_pct = cash / tot_eq
        dd = (tot_eq - peak_equity) / max(peak_equity, 1.0)
        global_feats = np.array([cash_pct, dd], dtype=np.float32)

        obs = np.concatenate(ticker_parts + [global_feats])
        obs = np.nan_to_num(obs, nan=0.0, posinf=5.0, neginf=-5.0).astype(np.float32)
        return obs, regime


# ── Market Data Provider ─────────────────────────────────────────────────────

class MarketDataProvider:
    """Abstrahiert Marktdaten-Zugriff (Paper=Yahoo, Live=IBKR)."""

    def __init__(self, tickers: List[str], paper_mode: bool = True):
        self.tickers = tickers
        self.paper_mode = paper_mode
        self._ib = None

    def connect(self) -> bool:
        if self.paper_mode:
            logger.info("Paper-Modus: Yahoo Finance fuer Marktdaten")
            return True
        try:
            from ib_insync import IB
            self._ib = IB()
            self._ib.connect(IBKR_HOST, IBKR_PORT, clientId=CLIENT_ID_EXECUTOR + 5)
            logger.info("IBKR verbunden: %s:%d", IBKR_HOST, IBKR_PORT)
            return True
        except Exception as e:
            logger.error("IBKR-Verbindung fehlgeschlagen: %s", e)
            return False

    def disconnect(self) -> None:
        if self._ib and self._ib.isConnected():
            self._ib.disconnect()

    def get_prices(self) -> Dict[str, float]:
        """Aktuelle Preise fuer alle Ticker."""
        if self.paper_mode:
            return self._prices_yahoo()
        return self._prices_ibkr()

    def get_bars_history(self, days: int = 65) -> Dict[str, pd.DataFrame]:
        """Historische Bars fuer Feature-Berechnung."""
        if self.paper_mode:
            return self._history_yahoo(days)
        return self._history_ibkr(days)

    def get_account(self) -> Dict:
        """Konto-Info: cash, equity, positions."""
        if self.paper_mode:
            return self._account_paper()
        return self._account_ibkr()

    # ── Yahoo Finance (Paper) ────────────────────────────────────────

    def _prices_yahoo(self) -> Dict[str, float]:
        try:
            import yfinance as yf
            data = yf.download(self.tickers, period="1d", progress=False)
            prices = {}
            if "Close" in data.columns:
                for sym in self.tickers:
                    try:
                        p = float(data["Close"][sym].iloc[-1])
                        if p > 0:
                            prices[sym] = p
                    except Exception:
                        pass
            return prices
        except Exception as e:
            logger.warning("Yahoo-Preise Fehler: %s", e)
            return {}

    def _history_yahoo(self, days: int = 65) -> Dict[str, pd.DataFrame]:
        try:
            import yfinance as yf
            result = {}
            for sym in self.tickers:
                try:
                    df = yf.download(sym, period=f"{days + 10}d", progress=False)
                    if not df.empty:
                        df.columns = [c.lower() if isinstance(c, str) else c[0].lower()
                                      for c in df.columns]
                        result[sym] = df.tail(days)
                except Exception:
                    pass
            return result
        except Exception as e:
            logger.warning("Yahoo-History Fehler: %s", e)
            return {}

    def _account_paper(self) -> Dict:
        from config import PAPER_PORTFOLIO_FILE, PAPER_STARTING_CASH_USD
        portfolio_path = Path(PAPER_PORTFOLIO_FILE)
        if portfolio_path.exists():
            try:
                data = json.loads(portfolio_path.read_text(encoding="utf-8"))
                return {
                    "cash":      data.get("cash", PAPER_STARTING_CASH_USD),
                    "equity":    data.get("equity", PAPER_STARTING_CASH_USD),
                    "positions": data.get("positions", {}),
                }
            except Exception:
                pass
        return {
            "cash":      PAPER_STARTING_CASH_USD,
            "equity":    PAPER_STARTING_CASH_USD,
            "positions": {},
        }

    # ── IBKR (Live) ─────────────────────────────────────────────────

    def _prices_ibkr(self) -> Dict[str, float]:
        if not self._ib:
            return {}
        from ib_insync import Stock, util
        prices = {}
        for sym in self.tickers:
            try:
                contract = Stock(sym, "SMART", "USD")
                self._ib.qualifyContracts(contract)
                ticker = self._ib.reqMktData(contract, snapshot=True)
                self._ib.sleep(1)
                p = ticker.last or ticker.close
                if p and p > 0:
                    prices[sym] = float(p)
                self._ib.cancelMktData(contract)
            except Exception:
                pass
        return prices

    def _history_ibkr(self, days: int = 65) -> Dict[str, pd.DataFrame]:
        if not self._ib:
            return {}
        from ib_insync import Stock, util
        result = {}
        for sym in self.tickers:
            try:
                contract = Stock(sym, "SMART", "USD")
                self._ib.qualifyContracts(contract)
                bars = self._ib.reqHistoricalData(
                    contract, endDateTime="",
                    durationStr=f"{days} D", barSizeSetting="1 day",
                    whatToShow="ADJUSTED_LAST", useRTH=True,
                )
                if bars:
                    df = util.df(bars)
                    df.columns = [c.lower() for c in df.columns]
                    result[sym] = df
            except Exception:
                pass
        return result

    def _account_ibkr(self) -> Dict:
        if not self._ib:
            return {"cash": 0, "equity": 0, "positions": {}}
        try:
            acct = self._ib.accountSummary()
            cash = 0.0
            equity = 0.0
            for item in acct:
                if item.tag == "AvailableFunds":
                    cash = float(item.value)
                elif item.tag == "NetLiquidation":
                    equity = float(item.value)

            positions = {}
            for pos in self._ib.positions():
                sym = pos.contract.symbol
                positions[sym] = {
                    "qty": int(pos.position),
                    "avg_cost": float(pos.avgCost),
                    "is_short": pos.position < 0,
                }
            return {"cash": cash, "equity": equity, "positions": positions}
        except Exception as e:
            logger.error("IBKR-Account Fehler: %s", e)
            return {"cash": 0, "equity": 0, "positions": {}}

    # ── Order Execution ──────────────────────────────────────────────

    def place_order(
        self, symbol: str, action: str, qty: int, price: float,
    ) -> Optional[float]:
        """Platziert eine Order. Returns: Fill-Preis oder None."""
        if self.paper_mode:
            return self._order_paper(symbol, action, qty, price)
        return self._order_ibkr(symbol, action, qty, price)

    def _order_paper(
        self, symbol: str, action: str, qty: int, price: float,
    ) -> Optional[float]:
        from config import PAPER_SLIPPAGE_PCT
        slip = price * PAPER_SLIPPAGE_PCT
        fill_price = price + slip if action == "BUY" else price - slip
        logger.info("[PAPER] %s %s x%d @ %.2f (fill: %.2f)",
                    action, symbol, qty, price, fill_price)
        return fill_price

    def _order_ibkr(
        self, symbol: str, action: str, qty: int, price: float,
    ) -> Optional[float]:
        if not self._ib:
            return None
        from ib_insync import Stock, MarketOrder
        try:
            contract = Stock(symbol, "SMART", "USD")
            self._ib.qualifyContracts(contract)
            order = MarketOrder(action, qty)
            trade = self._ib.placeOrder(contract, order)
            self._ib.sleep(3)
            if trade.fills:
                return float(trade.fills[-1].execution.price)
            return price  # Fallback: angenommener Fill
        except Exception as e:
            logger.error("IBKR-Order Fehler: %s %s x%d: %s", action, symbol, qty, e)
            return None


# ── Fallback-Mechanismus ─────────────────────────────────────────────────────

def _check_fallback(state: TraderState, equity: float) -> bool:
    """Prueft ob Fallback auf ML v4 noetig ist. Returns: True wenn Fallback."""
    if state.mode == "ml_v4_fallback":
        return True  # Bereits im Fallback

    # Peak-Equity aktualisieren
    if equity > state.peak_equity:
        state.peak_equity = equity

    # Drawdown berechnen
    if state.peak_equity > 0:
        state.current_dd_pct = (state.peak_equity - equity) / state.peak_equity * 100

    # Fallback-Bedingungen
    if state.consecutive_losses >= FALLBACK_CONSEC:
        state.mode = "ml_v4_fallback"
        state.fallback_reason = f"{FALLBACK_CONSEC} Verlusttrades in Folge"
        logger.warning("FALLBACK auf ML v4: %s", state.fallback_reason)
        return True

    if state.current_dd_pct >= FALLBACK_DD_PCT:
        state.mode = "ml_v4_fallback"
        state.fallback_reason = f"Drawdown {state.current_dd_pct:.1f}% >= {FALLBACK_DD_PCT}%"
        logger.warning("FALLBACK auf ML v4: %s", state.fallback_reason)
        return True

    return False


# ── Hauptloop ────────────────────────────────────────────────────────────────

class LiveRLTrader:
    """Live RL Trading Loop."""

    def __init__(
        self,
        tickers:  List[str] = DEFAULT_TICKERS,
        interval: int = DEFAULT_INTERVAL,
    ):
        self.tickers  = tickers
        self.interval = interval
        self.running  = True

        self.state    = TraderState.load()
        self.rl_model = LiveRLModel(tickers)
        self.obs_builder = LiveObservationBuilder(tickers)
        self.market   = MarketDataProvider(tickers, paper_mode=PAPER_MODE)

        signal.signal(signal.SIGINT, self._handle_shutdown)
        signal.signal(signal.SIGTERM, self._handle_shutdown)

    def _handle_shutdown(self, signum, frame):
        logger.info("Shutdown-Signal empfangen. Stoppe nach aktuellem Zyklus.")
        self.running = False

    def start(self) -> None:
        """Startet den Trading-Loop."""
        logger.info("=" * 50)
        logger.info("  GAMEBREAKING RL LIVE TRADER")
        logger.info("  Modus: %s | Interval: %ds", self.state.mode, self.interval)
        logger.info("  Tickers: %s", ", ".join(self.tickers))
        logger.info("  Paper: %s", PAPER_MODE)
        logger.info("=" * 50)

        if not self.market.connect():
            logger.error("Marktdaten-Verbindung fehlgeschlagen. Abbruch.")
            return

        if not self.rl_model.load_latest():
            logger.error("Kein RL-Modell geladen. Abbruch.")
            self.market.disconnect()
            return

        try:
            while self.running:
                try:
                    self._cycle()
                except Exception as e:
                    logger.error("Zyklus-Fehler: %s", e)
                    traceback.print_exc()

                self.state.last_cycle = datetime.now().isoformat()
                self.state.save()

                if self.running:
                    time.sleep(self.interval)
        finally:
            self.market.disconnect()
            self.state.save()
            logger.info("Live-Trader gestoppt.")

    def run_once(self) -> None:
        """Fuehrt einen einzelnen Zyklus aus."""
        if not self.market.connect():
            return
        if not self.rl_model.load_latest():
            self.market.disconnect()
            return
        try:
            self._cycle()
            self.state.save()
        finally:
            self.market.disconnect()

    def _cycle(self) -> None:
        """Ein Trading-Zyklus."""
        now = datetime.now()
        logger.info("[%s] Zyklus Start", now.strftime("%H:%M:%S"))

        # 1. Marktdaten holen
        prices = self.market.get_prices()
        if not prices:
            logger.warning("Keine Preise verfuegbar. Ueberspringe Zyklus.")
            return

        account = self.market.get_account()
        equity = account.get("equity", 0)
        cash = account.get("cash", 0)
        positions = account.get("positions", {})

        if self.state.peak_equity == 0:
            self.state.peak_equity = equity

        # 2. Fallback pruefen
        in_fallback = _check_fallback(self.state, equity)
        if in_fallback:
            logger.info("  Im ML v4 Fallback-Modus. RL-Signale ignoriert.")
            # TODO: ML v4 Fallback-Logik hier integrieren wenn benoetigt
            return

        # 3. Observation bauen
        bars_history = self.market.get_bars_history(days=65)
        obs, regime = self.obs_builder.build_obs(
            prices=prices, positions=positions,
            cash=cash, equity=equity,
            peak_equity=self.state.peak_equity,
            bars_history=bars_history,
        )

        # 4. RL-Agent befragen
        actions = self.rl_model.predict(obs)

        # 5. Actions ausfuehren
        for i, sym in enumerate(self.tickers):
            if i >= len(actions):
                break

            action = int(actions[i])
            price = prices.get(sym)
            if not price or price <= 0:
                continue

            has_pos = sym in positions

            # BUY-Actions
            if action in RL_BUY_ACTIONS and not has_pos:
                frac = {BUY_25: 0.25, BUY_50: 0.50, BUY_100: 1.00}.get(action, 0.25)
                frac = min(frac, MAX_POS_PCT)  # Konzentrationslimit
                capital = min(equity * frac, cash * 0.95)
                qty = int(capital / price)
                if qty <= 0:
                    continue

                # Positionslimit
                if len(positions) >= MAX_CONCURRENT_TRADES:
                    continue

                fill = self.market.place_order(sym, "BUY", qty, price)
                if fill:
                    _log_trade(
                        now.isoformat(), sym, "BUY", qty, fill,
                        confidence=frac, regime=regime, pnl=0.0,
                        mode=self.state.mode,
                    )
                    logger.info("  BUY %s x%d @ %.2f (frac=%.0f%%)",
                                sym, qty, fill, frac * 100)

            # SELL-Actions
            elif action in RL_SELL_ACTIONS and has_pos:
                pos = positions[sym]
                qty = pos.get("qty", 0)
                if qty <= 0:
                    continue

                if action == SELL_50:
                    qty = max(1, qty // 2)

                fill = self.market.place_order(sym, "SELL", qty, price)
                if fill:
                    avg_cost = pos.get("avg_cost", fill)
                    pnl = (fill - avg_cost) * qty
                    _log_trade(
                        now.isoformat(), sym, "SELL", qty, fill,
                        confidence=1.0, regime=regime, pnl=pnl,
                        mode=self.state.mode,
                    )
                    logger.info("  SELL %s x%d @ %.2f P&L=%.2f",
                                sym, qty, fill, pnl)

                    # Consecutive-Loss Tracking
                    self.state.total_trades += 1
                    if pnl > 0:
                        self.state.winning_trades += 1
                        self.state.consecutive_losses = 0
                    else:
                        self.state.consecutive_losses += 1

        logger.info("  Equity: $%.2f | Cash: $%.2f | DD: %.1f%% | Mode: %s",
                    equity, cash, self.state.current_dd_pct, self.state.mode)


# ── CLI ──────────────────────────────────────────────────────────────────────

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Gamebreaking RL Live Trader")
    parser.add_argument("--interval", type=int, default=DEFAULT_INTERVAL,
                        help=f"Sekunden zwischen Zyklen (Standard: {DEFAULT_INTERVAL})")
    parser.add_argument("--once", action="store_true",
                        help="Einmal ausfuehren und beenden")
    parser.add_argument("--tickers", nargs="*", default=DEFAULT_TICKERS)
    parser.add_argument("--reset-state", action="store_true",
                        help="State zuruecksetzen (Fallback aufheben)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.reset_state:
        state = TraderState()
        state.save()
        logger.info("State zurueckgesetzt.")

    tickers = [t.upper() for t in args.tickers]
    trader = LiveRLTrader(tickers=tickers, interval=args.interval)

    if args.once:
        trader.run_once()
    else:
        trader.start()


if __name__ == "__main__":
    main()
