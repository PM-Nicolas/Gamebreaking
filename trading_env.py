#!/usr/bin/env python3
"""
trading_env.py  --  OpenAI Gymnasium-kompatible Multi-Ticker Trading Environment
=================================================================================
Stufe 3: Deep Reinforcement Learning (Phase 3.0)

Design:
  - Ein Agent handelt alle Watchlist-Ticker gleichzeitig
  - Observation: Feature-Vektor pro Ticker (42 Features) + Portfolio-State
  - Action: MultiDiscrete([8] * N_tickers)  -- 8 Aktionen pro Ticker
  - Reward: Risk-adjusted daily return (Sharpe-Proxy) + Drawdown-Penalty + Bear-Bonus
  - Episode: 1 Handelsjahr (252 Tage), zufaelliger Startpunkt innerhalb Trainingsperiode

Actions pro Ticker:
  0 = Hold
  1 = Buy  25% des Portfolios
  2 = Buy  50% des Portfolios
  3 = Buy 100% des Portfolios (alles Cash in diesen Ticker)
  4 = Sell / Close 50%  (Long oder Short)
  5 = Sell / Close 100% (schliesst Position vollstaendig)
  6 = Short 25% des Portfolios
  7 = Short 50% des Portfolios

Kosten: identisch mit backtest_broker.py (5 bps Kommission + 4 bps Slippage)

Installation:
  pip install stable-baselines3 gymnasium shimmy
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from datetime import date as date_type
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass, field

from analyst_ml import FEATURE_COLS

# ── Konstanten ───────────────────────────────────────────────────────────────

N_FEATURES        = len(FEATURE_COLS)      # 50 nach Stufe 5 (war 42)
N_PORTFOLIO_FEATS = 5   # pos_pct, unreal_pnl_pct, days_norm, is_long, is_short
N_GLOBAL_FEATS    = 2   # cash_pct, portfolio_drawdown
N_ACTIONS         = 8   # Aktionen pro Ticker

COMMISSION_BPS    = 5.0
SLIPPAGE_BPS      = 4.0
COST_MULT         = (COMMISSION_BPS + SLIPPAGE_BPS) / 10_000.0

# Kosten pro Asset-Klasse (bps): (Kommission, Slippage)
COST_BY_CLASS: dict[int, tuple[float, float]] = {
    0: (5.0, 4.0),   # Stock:  5bps Komm + 4bps Slippage
    1: (2.0, 2.0),   # Future: 2bps Komm + 2bps Slippage (liquider)
    2: (1.0, 1.0),   # Forex:  1bps Komm + 1bps Slippage (sehr liquide)
    3: (10.0, 8.0),  # Crypto: 10bps Komm + 8bps Slippage (illiquider)
}

EPISODE_DAYS      = 252   # 1 Handelsjahr
MAX_HOLD_DAYS     = 20    # Max Haltedauer (wie ML v4)
MAX_POS_PCT       = 0.25  # Max 25% des Portfolios pro Ticker

# Action-IDs
HOLD      = 0
BUY_25    = 1
BUY_50    = 2
BUY_100   = 3
SELL_50   = 4
SELL_100  = 5
SHORT_25  = 6
SHORT_50  = 7

# Reward-Parameter
REWARD_CLIP       = 10.0
DD_PENALTY_THRESH = 0.05   # Penalty wenn DD > 5%
DD_PENALTY_MULT   = 0.5
BEAR_BONUS_MULT   = 1.5    # Bonus fuer profitable Trades in Bear/Crash


# ── Interne Position ─────────────────────────────────────────────────────────

@dataclass
class _Position:
    symbol:      str
    entry_price: float
    qty:         int
    is_short:    bool
    entry_step:  int

    def unrealized_pnl(self, price: float) -> float:
        if self.is_short:
            return (self.entry_price - price) * self.qty
        return (price - self.entry_price) * self.qty

    def market_value(self, price: float) -> float:
        return price * self.qty


# ── Haupt-Environment ─────────────────────────────────────────────────────────

class MultiTickerTradingEnv(gym.Env):
    """
    Multi-Ticker Trading Environment fuer PPO (Stable Baselines3).

    Jede Episode umfasst `episode_days` Handelstage (Standard: 252 = 1 Jahr).
    Der Startpunkt wird zufaellig innerhalb der Trainingsperiode gewaehlt,
    sodass das Modell ueber mehrere Marktphasen trainiert wird.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        feature_df:      pd.DataFrame,
        ticker_bars:     Dict[str, pd.DataFrame],
        tickers:         List[str],
        initial_capital: float = 10_000.0,
        episode_days:    int   = EPISODE_DAYS,
        max_hold_days:   int   = MAX_HOLD_DAYS,
        train_start:     Optional[date_type] = None,
        train_end:       Optional[date_type] = None,
        seed:            Optional[int] = None,
        asset_class_map: Optional[Dict[str, int]] = None,
    ):
        super().__init__()

        # Nur Ticker behalten die Bars haben
        self.tickers         = [t for t in tickers if t in ticker_bars]
        self.n_tickers       = len(self.tickers)
        self.initial_capital = float(initial_capital)
        self.episode_days    = episode_days
        self.max_hold_days   = max_hold_days

        if self.n_tickers == 0:
            raise ValueError("Kein gueltiger Ticker in ticker_bars")

        # Asset-Klassen und per-Symbol-Kosten (Stufe 5)
        self._asset_class_map: Dict[str, int] = asset_class_map or {}
        self._cost_mult: Dict[str, float] = {}
        for sym in self.tickers:
            ac = self._asset_class_map.get(sym, 0)
            comm_bps, slip_bps = COST_BY_CLASS.get(ac, (COMMISSION_BPS, SLIPPAGE_BPS))
            self._cost_mult[sym] = (comm_bps + slip_bps) / 10_000.0

        # Spaces
        obs_dim = self.n_tickers * (N_FEATURES + N_PORTFOLIO_FEATS) + N_GLOBAL_FEATS
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.MultiDiscrete(
            [N_ACTIONS] * self.n_tickers, dtype=np.int64
        )

        # Feature-Lookup aufbauen: {(symbol, date) -> float32 array}
        self._feat: Dict[Tuple, np.ndarray] = {}
        self._price: Dict[Tuple, float]     = {}

        fd = feature_df.copy()
        fd["_d"] = pd.to_datetime(fd["date"]).dt.date
        nan_fill = np.zeros(N_FEATURES, dtype=np.float32)

        for _, row in fd.iterrows():
            sym = row["symbol"]
            d   = row["_d"]
            arr = np.array(
                [float(row[c]) if c in row.index and not pd.isna(row[c]) else 0.0
                 for c in FEATURE_COLS],
                dtype=np.float32,
            )
            self._feat[(sym, d)] = arr

        for sym, bars in ticker_bars.items():
            for ts, row in bars.iterrows():
                d = ts.date() if hasattr(ts, "date") else pd.Timestamp(ts).date()
                self._price[(sym, d)] = float(row["close"])

        # Handelstage (Referenz: erster Ticker)
        ref = self.tickers[0]
        all_dates = sorted({d for (s, d) in self._price if s == ref})
        if train_start:
            all_dates = [d for d in all_dates if d >= train_start]
        if train_end:
            all_dates = [d for d in all_dates if d <= train_end]
        self._all_dates = all_dates

        # Regime-Feature-Indizes (fuer Bear-Bonus im Reward)
        try:
            self._idx_crash = FEATURE_COLS.index("regime_crash_prob")
            self._idx_bear  = FEATURE_COLS.index("regime_bear_prob")
        except ValueError:
            self._idx_crash = self._idx_bear = -1

        # Cross-Asset Feature-Indizes (Stufe 5)
        try:
            self._idx_risk_off = FEATURE_COLS.index("gold_usd_corr_20d")  # proxy
        except ValueError:
            self._idx_risk_off = -1

        # Sideways-Regime-Index fuer Crypto-Bonus
        try:
            self._idx_sideways = FEATURE_COLS.index("regime_sideways_prob")
        except ValueError:
            self._idx_sideways = -1

        # RNG + Episode-State
        self._rng = np.random.default_rng(seed)
        self._init_episode_state()

    # ── Episode-State ────────────────────────────────────────────────────────

    def _init_episode_state(self) -> None:
        self.cash             = self.initial_capital
        self.positions:       Dict[str, _Position] = {}
        self._return_hist:    List[float] = []
        self._peak_equity     = self.initial_capital
        self._step            = 0
        self._ep_dates:       List[date_type] = []

    # ── gym.Env Interface ────────────────────────────────────────────────────

    def reset(
        self,
        seed:    Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self._init_episode_state()

        n = len(self._all_dates)
        max_start = max(0, n - self.episode_days - 1)
        start_idx = int(self._rng.integers(0, max_start + 1)) if max_start > 0 else 0
        end_idx   = min(start_idx + self.episode_days, n)
        self._ep_dates = self._all_dates[start_idx:end_idx]

        return self._build_obs(), {}

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, dict]:

        if self._step >= len(self._ep_dates):
            return self._build_obs(), 0.0, True, False, {}

        sim_date   = self._ep_dates[self._step]
        day_prices = {s: self._price.get((s, sim_date)) for s in self.tickers}
        prev_eq    = self._equity(day_prices)

        # Max-Hold-Days: erzwinge Exit
        for sym in list(self.positions.keys()):
            if (self._step - self.positions[sym].entry_step) >= self.max_hold_days:
                p = day_prices.get(sym)
                if p:
                    self._close(sym, p)

        # Aktionen aller Ticker ausfuehren
        for i, sym in enumerate(self.tickers):
            price = day_prices.get(sym)
            if price and price > 0:
                self._execute(sym, int(actions[i]), price)

        curr_eq = self._equity(day_prices)
        reward  = self._reward(prev_eq, curr_eq, sim_date)

        self._step += 1
        done = self._step >= len(self._ep_dates)

        # Bankruptcy-Schutz: Episode sofort beenden wenn Kapital < 20% des Starts
        # Verhindert, dass der Agent ins Negative shortet und NaN/Inf erzeugt
        if curr_eq < self.initial_capital * 0.20:
            reward -= 5.0   # Starke Strafe fuer Bankrott
            done = True
            # Alle Positionen zu aktuellen Preisen erzwungen schliessen
            for sym in list(self.positions.keys()):
                p = day_prices.get(sym)
                if p:
                    self._close(sym, p)

        return (
            self._build_obs(),
            reward,
            done,
            False,
            {"equity": max(curr_eq, 0.0), "cash": self.cash, "n_pos": len(self.positions)},
        )

    def render(self):
        pass

    def close(self):
        pass

    # ── Action Execution ─────────────────────────────────────────────────────

    def _execute(self, sym: str, action: int, price: float) -> None:
        pos      = self.positions.get(sym)
        tot_eq   = max(self._equity({sym: price}), 1.0)
        cost_m   = self._cost_mult.get(sym, COST_MULT)   # Per-Symbol Kosten (Stufe 5)
        asset_cl = self._asset_class_map.get(sym, 0)

        if action == HOLD:
            return

        elif action in (BUY_25, BUY_50, BUY_100):
            if pos is not None:  # Bereits offen
                return
            frac    = {BUY_25: 0.25, BUY_50: 0.50, BUY_100: 1.00}[action]
            # Konzentrationslimit: max MAX_POS_PCT pro Ticker
            frac    = min(frac, MAX_POS_PCT)
            # Maximaler Einsatz: frac des Portfolios, aber nie mehr als verfuegbares Cash
            capital = min(tot_eq * frac, self.cash * 0.99)
            qty     = int(capital / (price * (1 + cost_m)))
            if qty <= 0:
                return
            cost = qty * price * (1 + cost_m)
            if cost > self.cash:
                return
            self.cash -= cost
            self.positions[sym] = _Position(sym, price, qty,
                                            is_short=False, entry_step=self._step)

        elif action in (SELL_50, SELL_100):
            if pos is None:
                return
            close_qty = pos.qty if action == SELL_100 else max(1, pos.qty // 2)
            self._close_partial(sym, pos, close_qty, price)

        elif action in (SHORT_25, SHORT_50):
            if pos is not None:
                return

            # Stufe 5: Short-Restriktion fuer Stocks im Bull/Sideways-Regime
            if asset_cl == 0:  # Stock
                sim_date = (self._ep_dates[self._step]
                            if self._step < len(self._ep_dates)
                            else self._ep_dates[-1])
                feats = self._feat.get((sym, sim_date))
                if feats is not None and self._idx_bear >= 0:
                    bear_p  = float(feats[self._idx_bear])
                    crash_p = float(feats[self._idx_crash])
                    # Short nur erlaubt in Bear (>35%) oder Crash (>25%)
                    if not (bear_p > 0.35 or crash_p > 0.25):
                        return  # Kein Short in Bull/Sideways-Regime fuer Stocks
            # Futures / Forex / Crypto (1/2/3): Shorts immer erlaubt

            # Gesamt-Short-Exposure pruefen: max 40% des Portfolios in Shorts
            total_short_val = sum(
                p.qty * (self._price.get((s, self._ep_dates[self._step]
                                          if self._step < len(self._ep_dates) else self._ep_dates[-1]),
                                         p.entry_price) or p.entry_price)
                for s, p in self.positions.items() if p.is_short
            )
            if total_short_val >= tot_eq * 0.40:
                return   # Short-Limit erreicht
            frac    = 0.25 if action == SHORT_25 else 0.50
            frac    = min(frac, MAX_POS_PCT)
            capital = min(tot_eq * frac, tot_eq * 0.40 - total_short_val)
            qty     = int(capital / price)
            if qty <= 0:
                return
            # Short-Erloese werden in Cash verbucht (abzgl. Kosten)
            proceeds = qty * price * (1 - cost_m)
            self.cash += proceeds
            self.positions[sym] = _Position(sym, price, qty,
                                            is_short=True, entry_step=self._step)

    def _close(self, sym: str, price: float) -> None:
        pos = self.positions.pop(sym, None)
        if pos is None:
            return
        cost_m = self._cost_mult.get(sym, COST_MULT)
        if pos.is_short:
            # Zurueckkaufen (Short schliessen)
            cost = pos.qty * price * (1 + cost_m)
            self.cash -= cost
        else:
            self.cash += pos.qty * price * (1 - cost_m)

    def _close_partial(self, sym: str, pos: _Position, qty: int, price: float) -> None:
        if qty >= pos.qty:
            self._close(sym, price)
            return
        cost_m = self._cost_mult.get(sym, COST_MULT)
        if pos.is_short:
            cost = qty * price * (1 + cost_m)
            self.cash -= cost
        else:
            self.cash += qty * price * (1 - cost_m)
        pos.qty -= qty

    # ── Equity & Reward ──────────────────────────────────────────────────────

    def _equity(self, day_prices: Dict[str, Optional[float]]) -> float:
        eq = self.cash
        for sym, pos in self.positions.items():
            price = day_prices.get(sym) or pos.entry_price
            if pos.is_short:
                # Short: Cash enthaelt Erloese; Liability = qty * current_price
                eq -= pos.qty * price          # Abzug der Rueckkaufkosten
            else:
                eq += pos.qty * price
        return max(float(eq), 0.0)

    def _reward(
        self, prev_eq: float, curr_eq: float, sim_date: date_type
    ) -> float:
        if prev_eq <= 0:
            return 0.0

        daily_ret = (curr_eq - prev_eq) / prev_eq
        self._return_hist.append(daily_ret)
        if len(self._return_hist) > 20:
            self._return_hist.pop(0)

        vol = float(np.std(self._return_hist)) if len(self._return_hist) >= 5 else 0.01
        vol = max(vol, 1e-6)

        # Basis-Reward: Sharpe-Proxy
        reward = daily_ret / vol

        # Drawdown-Penalty
        if curr_eq > self._peak_equity:
            self._peak_equity = curr_eq
        dd = (curr_eq - self._peak_equity) / max(self._peak_equity, 1.0)
        if dd < -DD_PENALTY_THRESH:
            reward += DD_PENALTY_MULT * dd

        # Bear/Crash-Regime-Bonus
        if self._idx_bear >= 0:
            feats = self._feat.get((self.tickers[0], sim_date))
            if feats is not None:
                bear_p  = float(feats[self._idx_bear])
                crash_p = float(feats[self._idx_crash])
                if (bear_p > 0.4 or crash_p > 0.3) and daily_ret > 0:
                    reward *= BEAR_BONUS_MULT

        # Stufe 5: Crypto-Bonus in Sideways-Regime (Decorrelation)
        # Kleiner Bonus (0.3x) fuer profitable Crypto-Trades wenn Markt seitwarts
        if self._idx_sideways >= 0 and daily_ret > 0:
            for sym in self.tickers:
                if self._asset_class_map.get(sym, 0) == 3:  # Crypto
                    if sym in self.positions:
                        feats_c = self._feat.get((sym, sim_date))
                        if feats_c is not None:
                            sideways_p = float(feats_c[self._idx_sideways])
                            if sideways_p > 0.4:
                                reward *= 1.3   # +30% Bonus
                                break  # Bonus nur einmal anwenden

        return float(np.clip(reward, -REWARD_CLIP, REWARD_CLIP))

    # ── Observation ──────────────────────────────────────────────────────────

    def _build_obs(self) -> np.ndarray:
        obs_dim = self.n_tickers * (N_FEATURES + N_PORTFOLIO_FEATS) + N_GLOBAL_FEATS
        if self._step >= len(self._ep_dates):
            return np.zeros(obs_dim, dtype=np.float32)

        sim_date  = self._ep_dates[self._step]
        day_prices = {s: self._price.get((s, sim_date)) for s in self.tickers}
        tot_eq    = max(self._equity(day_prices), 1.0)
        parts: List[np.ndarray] = []

        for sym in self.tickers:
            feats = self._feat.get((sym, sim_date),
                                   np.zeros(N_FEATURES, dtype=np.float32))
            pos   = self.positions.get(sym)
            if pos is not None:
                price         = day_prices.get(sym) or pos.entry_price
                pos_pct       = (pos.qty * price) / tot_eq
                unreal_pnl    = pos.unrealized_pnl(price) / tot_eq
                days_norm     = min((self._step - pos.entry_step) / self.max_hold_days, 1.0)
                is_long_f     = 0.0 if pos.is_short else 1.0
                is_short_f    = 1.0 if pos.is_short else 0.0
            else:
                pos_pct = unreal_pnl = days_norm = is_long_f = is_short_f = 0.0

            pf = np.array([pos_pct, unreal_pnl, days_norm, is_long_f, is_short_f],
                          dtype=np.float32)
            parts.append(np.concatenate([feats, pf]))

        # Globale Features
        cash_pct = self.cash / tot_eq
        dd = (tot_eq - self._peak_equity) / max(self._peak_equity, 1.0)
        parts.append(np.array([cash_pct, dd], dtype=np.float32))

        obs = np.concatenate(parts)
        return np.nan_to_num(obs, nan=0.0, posinf=5.0, neginf=-5.0).astype(np.float32)

    # ── Hilfsmethoden ────────────────────────────────────────────────────────

    def get_portfolio_summary(self) -> dict:
        """Gibt aktuellen Portfolio-Status zurueck (fuer Debugging/Logging)."""
        if not self._ep_dates or self._step >= len(self._ep_dates):
            return {}
        sim_date  = self._ep_dates[min(self._step, len(self._ep_dates) - 1)]
        day_prices = {s: self._price.get((s, sim_date)) for s in self.tickers}
        eq        = self._equity(day_prices)
        return {
            "equity":    round(eq, 2),
            "cash":      round(self.cash, 2),
            "n_pos":     len(self.positions),
            "positions": {
                s: {
                    "qty":       p.qty,
                    "is_short":  p.is_short,
                    "entry":     p.entry_price,
                    "unreal":    round(p.unrealized_pnl(day_prices.get(s, p.entry_price)), 2),
                }
                for s, p in self.positions.items()
            },
        }
