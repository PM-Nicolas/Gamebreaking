#!/usr/bin/env python3
"""
hybrid_strategy.py  --  Hybrid ML v4 + RL Agent Meta-Strategie
===============================================================
Stufe 3: Deep Reinforcement Learning (Phase 3.0)

Kombiniert LightGBM ML v4 mit dem PPO RL-Agenten:

  Meta-Entscheidungs-Logik (Gewichtetes Scoring):
    combined_score = 0.60 * rl_score + 0.40 * ml_score
    - BUY  wenn combined > 0.50, Position Size proportional zum Score
    - SELL wenn combined < 0.30
    - HOLD sonst

  Regime-Override: Crash-Regeln aus RegimeRiskFilter ueberschreiben alles.

5-Way Vergleich (Backtest):
  1. Hybrid (ML v4 + RL)
  2. RL-Only
  3. ML v4 (Long + Regime)      <- Produktionsversion
  4. Rule-Based
  5. Buy-and-Hold SPY

Aufruf:
  python hybrid_strategy.py --tickers AAPL TSLA NVDA AMD GME AMC SAVA \\
         --start 2016-01-01 --end 2026-03-26 --capital 10000

  # Nur Report ausgeben (Modelle bereits trainiert):
  python hybrid_strategy.py --report-only
"""

from __future__ import annotations

import os
import sys
import json
import argparse
import traceback
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import numpy as np
import pandas as pd

from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, str(Path(__file__).parent))

from analyst_ml import FeatureEngineer, FEATURE_COLS
from signal_model import WalkForwardModel
from regime_detector import RegimeDetector
from risk_ml import (MLRiskManager, RegimeRiskFilter, compute_atr,
                     PositionSizing, ShortPositionTracker)
from backtest_broker import BacktestBroker, ClosedTrade
from backtest_ml import (
    load_all_bars, build_features, run_wf_training, run_simulation,
    compute_metrics, trades_to_dicts, _safe_print, _to_datetime,
    _get_price_and_volume, _bar_ts, RESULTS_DIR, ML_REPORT_JSON,
    SIGNAL_THRESHOLD, MAX_HOLD_DAYS, DEFAULT_WATCHLIST,
)
from trading_env import MultiTickerTradingEnv, N_ACTIONS, HOLD, BUY_25, BUY_50
from trading_env import BUY_100, SELL_50, SELL_100, SHORT_25, SHORT_50
from rl_agent import get_wf_folds, WalkForwardRL, MODELS_DIR, LOGS_DIR, RLPolicy

# ── Konfiguration ─────────────────────────────────────────────────────────────

# Gewichtetes Scoring: RL 60%, ML 40%
RL_WEIGHT             = 0.60
ML_WEIGHT             = 0.40
HYBRID_BUY_THRESH     = 0.50   # Gewichteter Score > 0.5 -> Trade ausfuehren
HYBRID_SELL_THRESH    = 0.30   # Gewichteter Score < 0.3 -> Sell/Short

# RL-Aktionen die als "BUY" gewertet werden
RL_BUY_ACTIONS  = {BUY_25, BUY_50, BUY_100}
RL_SELL_ACTIONS = {SELL_50, SELL_100}

# RL-Aktion -> Bullishness-Score (0-1)
RL_ACTION_SCORE = {
    BUY_100:  1.00,
    BUY_50:   0.85,
    BUY_25:   0.70,
    HOLD:     0.50,
    SELL_50:  0.25,
    SELL_100: 0.10,
    SHORT_25: 0.20,
    SHORT_50: 0.10,
}


# ── Meta-Entscheidung (Gewichtetes Scoring) ──────────────────────────────────

def meta_decision(
    ml_score:    float,
    ml_thresh:   float,
    rl_action:   int,
    ml_mag:      float = 1.5,
) -> Tuple[str, float]:
    """
    Kombiniert ML-Signal und RL-Aktion per gewichtetem Scoring.

    Gewichtung: RL 60% + ML 40%.
    BUY wenn Score > 0.5, SELL wenn Score < 0.3.
    Position Size proportional zum Score.

    Returns:
        (action_str, capital_fraction)
        action_str:       'BUY' | 'SELL' | 'SHORT' | 'HOLD'
        capital_fraction: 0.0 - 1.0 (Anteil des verfuegbaren Kapitals)
    """
    rl_score = RL_ACTION_SCORE.get(rl_action, 0.50)
    combined = RL_WEIGHT * rl_score + ML_WEIGHT * ml_score

    # BUY: Score > Threshold
    if combined > HYBRID_BUY_THRESH:
        # Position Size: linear von 20% (bei 0.5) bis 100% (bei 1.0)
        frac = float(np.clip((combined - HYBRID_BUY_THRESH) / (1.0 - HYBRID_BUY_THRESH), 0.2, 1.0))
        return "BUY", frac

    # SELL/SHORT: Score < Sell-Threshold
    if combined < HYBRID_SELL_THRESH:
        rl_short = rl_action in {SHORT_25, SHORT_50}
        if rl_short:
            frac = float(np.clip((HYBRID_SELL_THRESH - combined) / HYBRID_SELL_THRESH, 0.2, 0.50))
            return "SHORT", frac
        return "SELL", 1.0

    return "HOLD", 0.0


# ── RL-Aktions-Vorhersage ─────────────────────────────────────────────────────

class RLPredictor:
    """
    Laedt fold-spezifische RL-Modelle und macht Vorhersagen.
    """

    def __init__(self, tickers: List[str]):
        self.tickers  = tickers
        self._models:  Dict[int, object] = {}   # fold_idx -> model
        self._folds:   List[Dict] = []

    def load_all(self, start_year=2016, end_year=2026) -> int:
        """
        Laedt alle verfuegbaren Fold-Modelle als RLPolicy (Modell + VecNormalize-
        Stats, Observations werden wie im Training normalisiert).
        Returns: Anzahl geladener Modelle.
        """
        self._folds = get_wf_folds(start_year, end_year)
        count = 0
        for fold in self._folds:
            fn = fold["fold"]
            try:
                pol = RLPolicy.load(fn)
            except Exception as e:
                _safe_print(f"  [RL] WARN: Modell Fold {fn} nicht ladbar: {e}")
                continue
            if pol is not None:
                self._models[fn] = pol
                count += 1
        return count

    def get_action(
        self,
        sim_date:   date,
        symbol:     str,
        obs_vector: np.ndarray,
    ) -> int:
        """
        Gibt die RL-Aktion fuer ein gegebenes Datum und Symbol zurueck.
        Waehlt automatisch den passenden Fold.
        """
        model = self._get_model_for_date(sim_date)
        if model is None:
            return HOLD

        try:
            action, _ = model.predict(
                obs_vector.reshape(1, -1), deterministic=True
            )
            # action ist MultiDiscrete fuer alle Ticker -> Index fuer diesen Ticker
            ticker_idx = self.tickers.index(symbol) if symbol in self.tickers else 0
            acts = np.array(action).flatten()
            return int(acts[ticker_idx]) if ticker_idx < len(acts) else HOLD
        except Exception:
            return HOLD

    def _get_model_for_date(self, sim_date: date) -> Optional[object]:
        for fold in self._folds:
            if fold["test_start"] <= sim_date <= fold["test_end"]:
                return self._models.get(fold["fold"])
        return None

    def has_model(self, sim_date: date) -> bool:
        return self._get_model_for_date(sim_date) is not None


# ── Buy-and-Hold SPY Benchmark ────────────────────────────────────────────────

def compute_bah_spy(
    ticker_bars: Dict,
    start_date:  str,
    end_date:    str,
    initial_capital: float,
) -> Dict:
    """Berechnet Buy-and-Hold SPY Performance."""
    spy_bars = ticker_bars.get("SPY")
    if spy_bars is None or spy_bars.empty:
        return {}

    start_d = date.fromisoformat(start_date)
    end_d   = date.fromisoformat(end_date)

    # Erster und letzter SPY-Kurs
    prices = []
    for ts, row in spy_bars.iterrows():
        d = ts.date() if hasattr(ts, "date") else pd.Timestamp(ts).date()
        if start_d <= d <= end_d:
            prices.append((d, float(row["close"])))

    if len(prices) < 2:
        return {}

    prices.sort()
    entry_price = prices[0][1]
    exit_price  = prices[-1][1]

    # Equity-Kurve
    equity_log = []
    qty = initial_capital / entry_price
    for d, price in prices:
        equity_log.append({"date": d.isoformat(), "equity": round(qty * price, 2)})

    n_years = (prices[-1][0] - prices[0][0]).days / 365.25
    total_ret = (exit_price / entry_price - 1) * 100
    cagr      = ((exit_price / entry_price) ** (1 / max(n_years, 0.01)) - 1) * 100

    eq = pd.Series([e["equity"] for e in equity_log])
    daily_ret = eq.pct_change().dropna()
    sharpe  = float(daily_ret.mean() / daily_ret.std() * np.sqrt(252)) if daily_ret.std() > 0 else 0.0
    roll_max = eq.cummax()
    max_dd   = float(((eq - roll_max) / roll_max).min() * 100)

    return {
        "total_return_pct": round(total_ret, 2),
        "cagr_pct":         round(cagr, 2),
        "sharpe":           round(sharpe, 3),
        "max_drawdown_pct": round(max_dd, 2),
        "final_equity":     round(qty * exit_price, 2),
        "n_trades":         1,
    }


# ── Hybrid-Simulation ─────────────────────────────────────────────────────────

def run_hybrid_simulation(
    predictions_df:  pd.DataFrame,
    ticker_bars:     Dict,
    feature_df:      pd.DataFrame,
    rl_predictor:    RLPredictor,
    initial_capital: float = 10_000.0,
    verbose:         bool  = True,
    model:           Optional[object] = None,
    regime_df:       Optional[pd.DataFrame] = None,
) -> Tuple[List[dict], List[ClosedTrade], List[dict]]:
    """
    Hybrid-Simulation: ML v4 Signale kombiniert mit RL-Aktionen.

    Returns:
        (equity_log, closed_trades, rl_only_log)
        rl_only_log: Equity-Log wenn nur RL-Signale verwendet werden
    """
    broker      = BacktestBroker(initial_cash=initial_capital)
    risk_mgr    = MLRiskManager(portfolio_value=initial_capital, verbose=False)
    regime_filt = RegimeRiskFilter()

    # RL-Only Broker (separates Tracking)
    broker_rl   = BacktestBroker(initial_cash=initial_capital)
    risk_rl     = MLRiskManager(portfolio_value=initial_capital, verbose=False)
    regime_rl   = RegimeRiskFilter()

    regime_lookup: Dict = {}
    regime_prob_lookup: Dict = {}
    if regime_df is not None and not regime_df.empty:
        for ts, row in regime_df.iterrows():
            d = ts.date() if hasattr(ts, "date") else pd.Timestamp(ts).date()
            regime_lookup[d] = row.get("regime", "bull")
            regime_prob_lookup[d] = {
                "bull":     float(row.get("prob_bull",     0.25)),
                "bear":     float(row.get("prob_bear",     0.25)),
                "crash":    float(row.get("prob_crash",    0.25)),
            }

    # Feature-Lookup fuer RL-Observation
    feat_lookup: Dict = {}
    fd = feature_df.copy()
    fd["_d"] = pd.to_datetime(fd["date"]).dt.date
    for _, row in fd.iterrows():
        sym = row["symbol"]
        d   = row["_d"]
        feat_lookup[(sym, d)] = np.array(
            [float(row.get(c, 0.0)) if not pd.isna(row.get(c, np.nan)) else 0.0
             for c in FEATURE_COLS],
            dtype=np.float32,
        )

    all_dates = sorted(predictions_df["date"].dt.date.unique())
    equity_log:  List[dict] = []
    rl_only_log: List[dict] = []

    # RL-Differenz-Log: Trades die RL gemacht haette, ML nicht
    rl_divergence: List[dict] = []

    for sim_date in all_dates:
        day_prices:  Dict[str, float] = {}
        day_volumes: Dict[str, float] = {}
        for sym, bars in ticker_bars.items():
            price, vol = _get_price_and_volume(bars, sim_date)
            if price is not None:
                day_prices[sym]  = price
                day_volumes[sym] = vol

        sim_dt = _to_datetime(sim_date)
        regime = regime_lookup.get(sim_date, "bull")
        regime_probs = regime_prob_lookup.get(sim_date, {"bull": 0.25, "bear": 0.25, "crash": 0.25})

        # ── Regime-Exits (Hybrid) ─────────────────────────────────────
        action_h = regime_filt.update(regime, sim_date)
        if action_h["close_all_longs"] and risk_mgr.positions:
            for sym in list(risk_mgr.positions.keys()):
                ep = day_prices.get(sym)
                if ep and broker.has_position(sym):
                    broker.close_position(sym, ep, day_volumes.get(sym, 100_000), sim_dt, "REGIME_EXIT")
                    risk_mgr.close_position(sym)

        # ── Regime-Exits (RL-Only) ────────────────────────────────────
        action_r = regime_rl.update(regime, sim_date)
        if action_r["close_all_longs"] and risk_rl.positions:
            for sym in list(risk_rl.positions.keys()):
                ep = day_prices.get(sym)
                if ep and broker_rl.has_position(sym):
                    broker_rl.close_position(sym, ep, day_volumes.get(sym, 100_000), sim_dt, "REGIME_EXIT")
                    risk_rl.close_position(sym)

        # ── ATR-Stops (Hybrid) ────────────────────────────────────────
        for ex in risk_mgr.check_exits(day_prices):
            ep = day_prices.get(ex.symbol, ex.exit_price)
            if broker.has_position(ex.symbol):
                broker.close_position(ex.symbol, ep, day_volumes.get(ex.symbol, 100_000), sim_dt, ex.reason.upper())
                risk_mgr.close_position(ex.symbol)

        # ── ATR-Stops (RL-Only) ───────────────────────────────────────
        for ex in risk_rl.check_exits(day_prices):
            ep = day_prices.get(ex.symbol, ex.exit_price)
            if broker_rl.has_position(ex.symbol):
                broker_rl.close_position(ex.symbol, ep, day_volumes.get(ex.symbol, 100_000), sim_dt, ex.reason.upper())
                risk_rl.close_position(ex.symbol)

        # ── Max Hold (beide) ──────────────────────────────────────────
        for t in broker.close_old_positions(MAX_HOLD_DAYS, sim_dt, day_prices, day_volumes):
            risk_mgr.close_position(t.symbol)
        for t in broker_rl.close_old_positions(MAX_HOLD_DAYS, sim_dt, day_prices, day_volumes):
            risk_rl.close_position(t.symbol)

        # ── ML-Signale + RL-Aktionen (Hybrid) ────────────────────────
        day_preds = predictions_df[predictions_df["date"].dt.date == sim_date]

        # RL-Observation fuer diesen Tag aufbauen
        rl_obs = _build_rl_obs(
            sim_date, rl_predictor.tickers, feat_lookup,
            broker, day_prices, initial_capital,
        )

        for _, row in day_preds.iterrows():
            symbol   = row["symbol"]
            ml_score = float(row["ensemble_score"])
            fold_idx = int(row.get("fold_idx", -1))
            ml_mag   = float(row.get("predicted_magnitude", 1.5))
            ml_thresh = (
                model.get_threshold(fold_idx)
                if model is not None and fold_idx >= 0
                else SIGNAL_THRESHOLD
            )

            # RL-Aktion fuer dieses Symbol
            rl_action = rl_predictor.get_action(sim_date, symbol, rl_obs) \
                        if rl_predictor.has_model(sim_date) else HOLD

            # Meta-Entscheidung
            meta_act, cap_frac = meta_decision(ml_score, ml_thresh, rl_action, ml_mag)

            if meta_act == "HOLD":
                continue
            if broker.has_position(symbol) or symbol not in day_prices:
                continue

            price  = day_prices[symbol]
            volume = day_volumes.get(symbol, 100_000.0)
            if price <= 0:
                continue

            bars = ticker_bars.get(symbol)
            atr  = 0.0
            if bars is not None:
                idx  = bars.index.searchsorted(_bar_ts(bars, sim_date))
                hist = bars.iloc[max(0, idx - 50):idx]
                atr  = compute_atr(hist, period=14)
            if atr <= 0:
                atr = price * 0.02

            # Kelly-Sizing + Regime-Filter
            risk_mgr.update_portfolio_value(broker.get_equity(day_prices))
            sizing = risk_mgr.compute_position_size(symbol, ml_score, price, atr)
            if sizing.blocked or sizing.qty <= 0:
                continue

            sizing = regime_filt.apply_rules(
                regime=regime, score=ml_score, sizing=sizing,
                n_open_longs=len(risk_mgr.positions), sim_date=sim_date,
                symbol=symbol,
            )
            if sizing.blocked or sizing.qty <= 0:
                continue

            # Cap-Fraction-Skalierung: Hybrid-Entscheidung skaliert die Groesse
            new_qty = max(1, int(sizing.qty * cap_frac))
            if new_qty != sizing.qty:
                sizing = PositionSizing(
                    symbol=sizing.symbol, qty=new_qty,
                    capital_fraction=sizing.capital_fraction * cap_frac,
                    stop_price=sizing.stop_price, trail_trigger=sizing.trail_trigger,
                    kelly_edge=sizing.kelly_edge, ensemble_score=sizing.ensemble_score,
                )

            fill = broker.place_order(
                symbol=symbol, action="BUY", qty=sizing.qty,
                bar_close=price, daily_volume=volume, sec_type="STK",
                timestamp=sim_dt, stop_loss=sizing.stop_price,
            )
            if fill:
                risk_mgr.open_position(symbol, fill.fill_price, int(fill.qty), atr,
                                       stop_price=sizing.stop_price,
                                       trail_trigger=sizing.trail_trigger)

                # Score-Log
                rl_s = RL_ACTION_SCORE.get(rl_action, 0.50)
                combined_s = RL_WEIGHT * rl_s + ML_WEIGHT * ml_score
                rl_divergence.append({
                    "date":      str(sim_date),
                    "symbol":    symbol,
                    "ml_score":  round(ml_score, 3),
                    "rl_action": rl_action,
                    "rl_score":  round(rl_s, 2),
                    "combined":  round(combined_s, 3),
                    "meta":      meta_act,
                    "cap_frac":  round(cap_frac, 2),
                })
                if verbose:
                    _safe_print(
                        f"  [Hybrid] {sim_date} {meta_act} {symbol:<8} "
                        f"qty={int(fill.qty):<4} ML={ml_score:.3f} RL={rl_action} "
                        f"score={combined_s:.3f} frac={cap_frac:.0%}"
                    )

        # ── RL-Only Simulation ────────────────────────────────────────
        if rl_predictor.has_model(sim_date):
            rl_obs_full = _build_rl_obs(
                sim_date, rl_predictor.tickers, feat_lookup,
                broker_rl, day_prices, initial_capital,
            )
            for i, sym in enumerate(rl_predictor.tickers):
                rl_act = rl_predictor.get_action(sim_date, sym, rl_obs_full)
                if rl_act in RL_BUY_ACTIONS and not broker_rl.has_position(sym):
                    price = day_prices.get(sym)
                    if not price or price <= 0:
                        continue
                    frac  = {BUY_25: 0.25, BUY_50: 0.50, BUY_100: 1.00}.get(rl_act, 0.25)
                    bars  = ticker_bars.get(sym)
                    atr   = 0.0
                    if bars is not None:
                        idx  = bars.index.searchsorted(_bar_ts(bars, sim_date))
                        hist = bars.iloc[max(0, idx - 50):idx]
                        atr  = compute_atr(hist, period=14)
                    if atr <= 0:
                        atr = price * 0.02

                    risk_rl.update_portfolio_value(broker_rl.get_equity(day_prices))
                    sizing = risk_rl.compute_position_size(sym, 0.60, price, atr)
                    if not sizing.blocked and sizing.qty > 0:
                        new_qty = max(1, int(sizing.qty * frac))
                        sizing = PositionSizing(
                            symbol=sym, qty=new_qty,
                            capital_fraction=sizing.capital_fraction * frac,
                            stop_price=sizing.stop_price, trail_trigger=sizing.trail_trigger,
                            kelly_edge=sizing.kelly_edge, ensemble_score=sizing.ensemble_score,
                        )
                        fill = broker_rl.place_order(
                            symbol=sym, action="BUY", qty=sizing.qty,
                            bar_close=price, daily_volume=day_volumes.get(sym, 100_000),
                            sec_type="STK", timestamp=sim_dt, stop_loss=sizing.stop_price,
                        )
                        if fill:
                            risk_rl.open_position(sym, fill.fill_price, int(fill.qty), atr,
                                                  stop_price=sizing.stop_price,
                                                  trail_trigger=sizing.trail_trigger)

                elif rl_act in RL_SELL_ACTIONS and broker_rl.has_position(sym):
                    price = day_prices.get(sym)
                    if price:
                        broker_rl.close_position(sym, price, day_volumes.get(sym, 100_000), sim_dt, "RL_SELL")
                        risk_rl.close_position(sym)

        # ── Equity Logging ────────────────────────────────────────────
        eq_hybrid = broker.get_equity(day_prices)
        eq_rl     = broker_rl.get_equity(day_prices)

        equity_log.append({
            "date":   sim_date.isoformat(),
            "equity": round(eq_hybrid, 2),
        })
        rl_only_log.append({
            "date":   sim_date.isoformat(),
            "equity": round(eq_rl, 2),
        })

    # Alle Positionen am Ende schliessen
    if all_dates:
        last_date = all_dates[-1]
        last_dt   = _to_datetime(last_date)
        final_p   = {s: _get_price_and_volume(b, last_date)[0]
                     for s, b in ticker_bars.items()}
        final_p   = {s: p for s, p in final_p.items() if p}
        final_v   = {s: 100_000.0 for s in final_p}
        broker.close_all_positions(final_p, final_v, last_dt, "BACKTEST_END")
        broker_rl.close_all_positions(final_p, final_v, last_dt, "BACKTEST_END")

    # Divergenz-Report speichern
    if rl_divergence:
        div_path = RESULTS_DIR / "rl_ml_divergence.json"
        with open(div_path, "w", encoding="utf-8") as f:
            json.dump(rl_divergence, f, indent=2)
        _safe_print(f"  [Hybrid] {len(rl_divergence)} Divergenz-Events -> {div_path}")

    return equity_log, broker.closed_trades, rl_only_log


def _build_rl_obs(
    sim_date:   date,
    tickers:    List[str],
    feat_lookup: Dict,
    broker:     BacktestBroker,
    day_prices: Dict,
    initial_capital: float,
) -> np.ndarray:
    """Baut einen Observations-Vektor fuer den RL-Agenten auf."""
    from trading_env import N_FEATURES, N_PORTFOLIO_FEATS, N_GLOBAL_FEATS

    parts = []
    total_equity = max(broker.get_equity(day_prices), 1.0)

    for sym in tickers:
        feats = feat_lookup.get((sym, sim_date), np.zeros(N_FEATURES, dtype=np.float32))
        has_pos = broker.has_position(sym)
        if has_pos:
            price = day_prices.get(sym, 1.0)
            pos_pct    = (broker.get_position_qty(sym) * price) / total_equity \
                         if hasattr(broker, "get_position_qty") else 0.0
        else:
            pos_pct = 0.0
        pf = np.array([pos_pct, 0.0, 0.0, float(has_pos), 0.0], dtype=np.float32)
        parts.append(np.concatenate([feats, pf]))

    cash_pct = broker.cash / total_equity
    parts.append(np.array([cash_pct, 0.0], dtype=np.float32))

    obs = np.concatenate(parts)
    return np.nan_to_num(obs, nan=0.0, posinf=5.0, neginf=-5.0).astype(np.float32)


# ── 5-Way Report ─────────────────────────────────────────────────────────────

def print_5way_comparison(
    hybrid:  dict,
    rl_only: dict,
    ml_v4:   dict,
    rb:      Optional[dict],
    bah_spy: Optional[dict],
) -> None:
    metrics = [
        ("Gesamtrendite",   "total_return_pct",  "%"),
        ("CAGR",            "cagr_pct",          "%"),
        ("Sharpe Ratio",    "sharpe",             ""),
        ("Max Drawdown",    "max_drawdown_pct",   "%"),
        ("Win Rate",        "win_rate_pct",       "%"),
        ("Profit Factor",   "profit_factor",      ""),
        ("Anzahl Trades",   "n_trades",           ""),
        ("End-Kapital",     "final_equity",      "$"),
    ]

    def fmt(v, u):
        if isinstance(v, float):
            return f"{v:>8.2f} {u}"
        return f"{str(v):>8} {u}"

    w = 96
    _safe_print("\n" + "=" * w)
    _safe_print("  5-WAY BACKTEST-VERGLEICH")
    _safe_print("=" * w)
    _safe_print(
        f"  {'Metrik':<20} {'Hybrid(ML+RL)':>16}  {'RL-Only':>16}  "
        f"{'ML v4':>16}  {'Rule-Based':>14}  {'Buy&Hold SPY':>14}"
    )
    _safe_print("  " + "-" * (w - 2))
    for label, key, unit in metrics:
        _safe_print(
            f"  {label:<20} "
            f"{fmt(hybrid.get(key,'n/a'),  unit):>18}  "
            f"{fmt(rl_only.get(key,'n/a'), unit):>18}  "
            f"{fmt(ml_v4.get(key,'n/a'),   unit):>18}  "
            f"{fmt((rb or {}).get(key,'n/a'), unit):>16}  "
            f"{fmt((bah_spy or {}).get(key,'n/a'), unit):>16}"
        )
    _safe_print("=" * w + "\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hybrid ML v4 + RL Backtest"
    )
    parser.add_argument("--tickers",     nargs="*")
    parser.add_argument("--start",       default="2016-01-01")
    parser.add_argument("--end",         default=date.today().strftime("%Y-%m-%d"))
    parser.add_argument("--capital",     type=float, default=10_000.0)
    parser.add_argument("--n-timesteps", type=int,   default=500_000)
    parser.add_argument("--n-seeds",     type=int,   default=5)
    parser.add_argument("--report-only", action="store_true",
                        help="Nur Report ausgeben, kein Neu-Training")
    parser.add_argument("--skip-rl-training", action="store_true",
                        help="RL-Training ueberspringen (nutze vorhandene Modelle)")
    parser.add_argument("--quiet",       action="store_true")
    args = parser.parse_args()

    polygon_key = os.getenv("POLYGON_API_KEY", "")
    if not polygon_key:
        _safe_print("FEHLER: POLYGON_API_KEY nicht gesetzt.")
        sys.exit(1)

    tickers = [t.upper() for t in args.tickers] if args.tickers else DEFAULT_WATCHLIST
    for inv in ["SH", "SQQQ", "SPY"]:
        if inv not in tickers:
            tickers.append(inv)

    verbose    = not args.quiet
    start_year = int(args.start[:4])
    end_year   = int(args.end[:4])

    _safe_print("\n" + "=" * 66)
    _safe_print("  GAMEBREAKING HYBRID BACKTEST (Phase 3.0 -- ML v4 + RL)")
    _safe_print(f"  Zeitraum: {args.start} bis {args.end}")
    _safe_print(f"  Ticker:   {len(tickers)}")
    _safe_print("=" * 66)

    # ── 1. Daten ─────────────────────────────────────────────────────
    _safe_print("\n[1/6] Bars laden ...")
    ticker_bars, market_bars = load_all_bars(tickers, args.start, args.end,
                                              polygon_key, verbose)
    if not ticker_bars:
        _safe_print("FEHLER: Keine Bars.")
        sys.exit(1)

    # ── 2. Regime ────────────────────────────────────────────────────
    _safe_print("\n[2/6] Regime Detection ...")
    regime_df = None
    try:
        rd = RegimeDetector(n_states=4, random_state=42)
        rd.fit(market_bars, ticker_bars, verbose=verbose)
        regime_df = rd.predict(market_bars, ticker_bars)
    except Exception as e:
        _safe_print(f"  WARN: {e}")

    # ── 3. Features ──────────────────────────────────────────────────
    _safe_print("\n[3/6] Feature Engineering ...")
    feature_df = build_features(ticker_bars, market_bars, regime_df=regime_df,
                                 verbose=verbose)
    if feature_df.empty:
        _safe_print("FEHLER: Keine Features.")
        sys.exit(1)

    # ── 4. ML v4 Training (Long + Regime) ────────────────────────────
    _safe_print("\n[4/6] ML v4 Walk-Forward Training ...")
    model, predictions_df = run_wf_training(feature_df, verbose=verbose)
    model.print_fold_summary(predictions_df)

    # ── 5. RL Walk-Forward Training ───────────────────────────────────
    available_tickers = [t for t in tickers if t in ticker_bars]
    rl_predictor = RLPredictor(available_tickers)

    if not args.report_only and not args.skip_rl_training:
        _safe_print("\n[5/6] RL Walk-Forward Training (PPO) ...")
        _safe_print(f"  [!] Laeuft im Hintergrund. Logs in {LOGS_DIR}/rl_training_fold_*.log")
        wf_rl = WalkForwardRL(
            tickers         = available_tickers,
            feature_df      = feature_df,
            ticker_bars     = ticker_bars,
            start_year      = start_year,
            end_year        = end_year,
            initial_capital = args.capital,
            n_timesteps     = args.n_timesteps,
            n_seeds         = args.n_seeds,
            verbose         = verbose,
        )
        try:
            wf_rl.run()
        except KeyboardInterrupt:
            _safe_print("  RL-Training unterbrochen.")
    else:
        _safe_print("\n[5/6] RL-Training uebersprungen -> lade vorhandene Modelle ...")

    n_loaded = rl_predictor.load_all(start_year, end_year)
    _safe_print(f"  [RL] {n_loaded} Fold-Modelle geladen.")

    # ── 6. Hybrid-Simulation + Vergleich ─────────────────────────────
    _safe_print("\n[6/6] Hybrid-Simulation (ML v4 + RL) ...")
    hybrid_equity, hybrid_trades, rl_only_log = run_hybrid_simulation(
        predictions_df  = predictions_df,
        ticker_bars     = ticker_bars,
        feature_df      = feature_df,
        rl_predictor    = rl_predictor,
        initial_capital = args.capital,
        verbose         = verbose,
        model           = model,
        regime_df       = regime_df,
    )

    # ML v4 standalone (gleiche Simulation wie backtest_ml.py)
    _safe_print("  ML v4 standalone Simulation ...")
    ml_equity, _, ml_trades = run_simulation(
        predictions_df  = predictions_df,
        ticker_bars     = ticker_bars,
        initial_capital = args.capital,
        verbose         = False,
        model           = model,
        regime_df       = regime_df,
    )

    # Metriken berechnen
    hybrid_metrics = compute_metrics(hybrid_equity, hybrid_trades, args.capital)
    rl_dummy_trades: List[ClosedTrade] = []   # RL-Only ohne Closed-Trade-Tracking
    rl_metrics = compute_metrics(rl_only_log, rl_dummy_trades, args.capital)
    ml_metrics = compute_metrics(ml_equity, ml_trades, args.capital)
    bah        = compute_bah_spy(ticker_bars, args.start, args.end, args.capital)

    # Rule-Based aus altem Report
    rb_metrics = None
    rb_report  = RESULTS_DIR / "report.json"
    if rb_report.exists():
        try:
            raw = json.load(open(rb_report, encoding="utf-8"))
            rb_metrics = {
                "total_return_pct": raw.get("total_return_pct"),
                "cagr_pct":         raw.get("cagr_pct"),
                "sharpe":           raw.get("sharpe_ratio", raw.get("sharpe")),
                "max_drawdown_pct": raw.get("max_drawdown_pct"),
                "win_rate_pct":     raw.get("win_rate_pct"),
                "profit_factor":    raw.get("profit_factor"),
                "n_trades":         raw.get("n_trades"),
                "final_equity":     raw.get("final_equity"),
            }
        except Exception:
            pass

    print_5way_comparison(hybrid_metrics, rl_metrics, ml_metrics, rb_metrics, bah)

    # Speichern
    report = {
        "generated":      datetime.now().isoformat(),
        "start_date":     args.start,
        "end_date":       args.end,
        "tickers":        tickers,
        "hybrid_metrics": hybrid_metrics,
        "rl_metrics":     rl_metrics,
        "ml_v4_metrics":  ml_metrics,
        "bah_spy":        bah,
    }
    out = RESULTS_DIR / "hybrid_report.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    pd.DataFrame(hybrid_equity).to_csv(RESULTS_DIR / "hybrid_equity.csv", index=False)
    pd.DataFrame(rl_only_log).to_csv(RESULTS_DIR / "rl_equity.csv", index=False)
    pd.DataFrame(trades_to_dicts(hybrid_trades)).to_csv(
        RESULTS_DIR / "hybrid_trades.csv", index=False
    )

    _safe_print(f"  Reports gespeichert in: {RESULTS_DIR}/")
    _safe_print(f"  hybrid_report.json | hybrid_equity.csv | hybrid_trades.csv\n")


if __name__ == "__main__":
    main()
