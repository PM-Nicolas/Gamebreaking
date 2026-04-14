#!/usr/bin/env python3
"""
intraday_env.py -- Intraday Trading Environment (15min Bars)
============================================================
Stufe 6: 15min Bars, 20-Tage-Episoden, Hybrid LightGBM+PPO

Step = 1 Intraday-Bar (15min fuer alle Asset-Klassen).
Episode = EPISODE_TRADING_DAYS Handelstage (Standard: 20 Tage).

Key-Unterschiede zu MultiTickerTradingEnv (daily):
  1. Observation = Daily-Features(20, TOP20) + Intraday-Features(6) +
                   LGBM-Signal(2) + Portfolio(5) pro Ticker
  2. Session-Tracking: Position im Handelstag (0.0=Open, 1.0=Close)
  3. Overnight-Schutz: Positionen werden 30min vor Marktschluss erzwungen geschlossen
     (ausser Crypto -- 24/7)
  4. Angepasste Kosten: hoehere Kosten fuer kuerzere Haltezeiten
  5. Overtrading-Penalty: -0.05 pro Trade ueber 15/Tag
  6. Hold-Bonus: kleiner Bonus fuer Positionen > 4 Bars (=1h bei 15min)
  7. Ziel: 3-15 Trades pro Tag

Intraday-Features (6) pro Ticker:
  ret_1bar:          Rendite des letzten Bars
  ret_5bar:          Rendite der letzten 5 Bars
  intraday_vwap_dev: Deviation vom Intraday-VWAP (normiert)
  vol_spike_bar:     Volumen dieses Bars / Avg-Volumen (letzten 20 Bars)
  time_in_session:   Position im Handelstag (0.0=Open, 1.0=Close)
  session_pnl_pct:   P&L des aktuellen Tages (als % des Startkapitals)

LGBM-Features (2) pro Ticker:
  lgbm_trend:        Trend-Signal (-1=bearish, 0=neutral, +1=bullish)
  lgbm_confidence:   Konfidenz des LGBM-Signals (0.0-1.0)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from datetime import date as date_type
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass, field

from analyst_ml import FEATURE_COLS, TOP20_FEATURE_COLS

# ── Konstanten ────────────────────────────────────────────────────────────────

N_DAILY_FEATURES    = 20   # TOP20_FEATURE_COLS (Stufe 6: reduziert von 50)
N_INTRADAY_FEATURES = 6    # zusaetzliche Intraday-Features
N_LGBM_FEATURES     = 2    # LGBM-Trend-Signal: lgbm_trend, lgbm_confidence
N_PORTFOLIO_FEATS   = 5    # pos_pct, unreal_pnl_pct, bars_norm, is_long, is_short
N_GLOBAL_FEATS      = 3    # cash_pct, portfolio_drawdown, trades_today_norm

N_FEATURES_TOTAL = N_DAILY_FEATURES + N_INTRADAY_FEATURES + N_LGBM_FEATURES  # = 28
N_ACTIONS        = 3   # Hold=0, Long=1 (volle Position), Short=2 (volle Short-Position)

EPISODE_TRADING_DAYS = 20   # Episodenlaenge in Handelstagen (20 Tage = ~1 Monat)
MAX_DAILY_TRADES     = 15   # Ziel max pro Tag
OVERTRADING_PENALTY  = 0.05 # pro Trade ueber MAX_DAILY_TRADES

# Kosten pro Asset-Klasse (bps): (Kommission, Slippage)
# Hoeher als Daily wegen Spread bei Intraday
INTRADAY_COST_BY_CLASS: Dict[int, Tuple[float, float]] = {
    0: (8.0,  6.0),   # Stock 15min:  8bps Komm + 6bps Spread = 14bps total
    1: (3.0,  3.0),   # Future 15min: 3bps Komm + 3bps Spread = 6bps
    2: (1.5,  1.5),   # Forex 15min:  1.5bps + 1.5bps = 3bps
    3: (15.0, 10.0),  # Crypto 15min: 15bps + 10bps = 25bps
}

BARS_PER_SESSION: Dict[int, int] = {
    0: 26,   # Stock (15min, 9:30-16:00 = 390min / 15 = 26 bars)
    1: 26,   # Future (15min, marktaehnlich)
    2: 26,   # Forex (15min, Simulation: gleich wie Stock)
    3: 96,   # Crypto (15min, 24h = 1440min / 15 = 96 bars)
}

OVERNIGHT_CLOSE_BARS_BEFORE = 2  # 30min vor Schluss (2 * 15min = 30min)
HOLD_BONUS_MIN_BARS = 4          # Min. Haltedauer fuer Hold-Bonus (4 * 15min = 1h)
HOLD_BONUS_MULT = 0.1            # Bonus-Multiplikator
MIN_HOLD_BARS   = 20             # Mindest-Haltedauer vor Exit/Umkehr (20 * 15min = 5h)
                                 # Verhindert Micro-Trading; erlaubt monatlich nur 1-2 Trends
STOP_LOSS_PCT   = 0.15           # Stop-Loss: Position schlieszen wenn unrealisierter Verlust
                                 # > 15% des eingesetzten Kapitals. Verhindert katastrophale
                                 # Verluste durch Trend-Umkehr (z.B. TSLA +125% in Q4 2024).

MAX_POS_PCT   = 0.25   # Max 25% des Portfolios pro Ticker
REWARD_CLIP   = 10.0

# Action-IDs (vereinfacht: 3 Aktionen fuer besseres PPO-Lernen)
HOLD      = 0
LONG      = 1   # Volle Long-Position (MAX_POS_PCT)
SHORT_ACT = 2   # Volle Short-Position (MAX_POS_PCT)

# Backwaertskompatibilitaet mit alten 8-Action-Konstanten
BUY_25  = LONG
BUY_50  = LONG
BUY_100 = LONG
SELL_50   = HOLD
SELL_100  = HOLD
SHORT_25  = SHORT_ACT
SHORT_50  = SHORT_ACT


# ── Interne Position ──────────────────────────────────────────────────────────

@dataclass
class _IntradayPosition:
    symbol:      str
    entry_price: float
    qty:         int
    is_short:    bool
    entry_step:  int   # globaler Bar-Index (ueber alle Tage)

    def unrealized_pnl(self, price: float) -> float:
        if self.is_short:
            return (self.entry_price - price) * self.qty
        return (price - self.entry_price) * self.qty

    def market_value(self, price: float) -> float:
        return price * self.qty


# ── Haupt-Environment ─────────────────────────────────────────────────────────

class IntradayTradingEnv(gym.Env):
    """
    Intraday Multi-Ticker Trading Environment fuer PPO (Stable Baselines3).

    Jede Episode umfasst EPISODE_TRADING_DAYS Handelstage.
    Der Startpunkt wird zufaellig innerhalb der Trainingsperiode gewaehlt.

    Observation (pro Ticker):
      50 Daily-Features (einmal pro Tag aktualisiert) +
      6 Intraday-Features (jeden Bar aktualisiert) +
      5 Portfolio-Features (pos_pct, unreal_pnl_pct, bars_norm, is_long, is_short)
    Plus 3 globale Features: cash_pct, portfolio_drawdown, trades_today_norm
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        intraday_bars:   Dict[str, pd.DataFrame],  # {symbol: 15min OHLCV}
        daily_features:  Dict[str, pd.DataFrame],   # {symbol: daily features (FEATURE_COLS)}
        tickers:         List[str],
        initial_capital: float = 10_000.0,
        episode_days:    int   = EPISODE_TRADING_DAYS,
        asset_class_map: Optional[Dict[str, int]] = None,
        train_start:     Optional[date_type] = None,
        train_end:       Optional[date_type] = None,
        seed:            Optional[int] = None,
        cost_scale:      float = 1.0,   # 1.0 = volle Kosten, 0.0 = kostenlos (Curriculum Stufe 1)
        lgbm_model       = None,        # Optional: WalkForwardModel fuer Trend-Signal-Features
        lgbm_fold_idx:   int   = 0,     # Welcher Fold-Index fuer predict_single verwendet wird
    ):
        super().__init__()

        # Nur Ticker mit Intraday-Bars behalten
        self.tickers = [t for t in tickers if t in intraday_bars
                        and not intraday_bars[t].empty]
        self.n_tickers       = len(self.tickers)
        self.initial_capital = float(initial_capital)
        self.episode_days    = episode_days

        if self.n_tickers == 0:
            raise ValueError("Kein gueltiger Ticker mit Intraday-Daten")

        # Asset-Klassen und Kosten
        self._asset_class: Dict[str, int] = {}
        self._cost_mult:   Dict[str, float] = {}
        for sym in self.tickers:
            ac = (asset_class_map or {}).get(sym, 0)
            self._asset_class[sym] = ac
            comm_bps, slip_bps = INTRADAY_COST_BY_CLASS.get(ac, (8.0, 6.0))
            self._cost_mult[sym] = (comm_bps + slip_bps) / 10_000.0 * cost_scale

        # ── Intraday-Bars als precomputed Numpy-Arrays ──────────────────────────
        # Alles einmal in numpy konvertieren; DataFrame-Lookups waehrend Training vermeiden.
        # self._arr_close[sym]  : float32 array aller Close-Preise
        # self._arr_high[sym]   : float32 array aller High-Preise
        # self._arr_low[sym]    : float32 array aller Low-Preise
        # self._arr_vol[sym]    : float32 array aller Volumina
        # self._ts_to_idx[sym]  : {Timestamp -> int}  O(1)-Lookup
        # self._day_start[sym]  : {date -> int} erster Bar-Index des Tages
        self._arr_close:  Dict[str, np.ndarray] = {}
        self._arr_high:   Dict[str, np.ndarray] = {}
        self._arr_low:    Dict[str, np.ndarray] = {}
        self._arr_vol:    Dict[str, np.ndarray] = {}
        self._ts_to_idx:  Dict[str, dict]       = {}
        self._day_start:  Dict[str, dict]       = {}

        for sym in self.tickers:
            df = intraday_bars[sym].copy()
            if df.index.tzinfo is not None:
                df.index = df.index.tz_convert("UTC").tz_localize(None)
            df = df.sort_index()

            idx_map: dict = {}
            day_map: dict = {}
            prev_day = None
            for i, ts in enumerate(df.index):
                idx_map[ts] = i
                d = ts.date()
                if d != prev_day:
                    day_map[d] = i
                    prev_day = d

            self._arr_close[sym] = df["close"].values.astype(np.float32)
            self._arr_high[sym]  = df["high"].values.astype(np.float32)  \
                if "high"   in df.columns else self._arr_close[sym].copy()
            self._arr_low[sym]   = df["low"].values.astype(np.float32)   \
                if "low"    in df.columns else self._arr_close[sym].copy()
            self._arr_vol[sym]   = df["volume"].values.astype(np.float32) \
                if "volume" in df.columns else np.ones(len(df), dtype=np.float32)
            self._ts_to_idx[sym] = idx_map
            self._day_start[sym] = day_map

        # LGBM-Modell und Fold-Index fuer Trend-Signal
        self._lgbm_model    = lgbm_model
        self._lgbm_fold_idx = lgbm_fold_idx

        # Daily-Features Lookup: {(symbol, date) -> np.ndarray}
        # PPO-Obs: TOP20_FEATURE_COLS (20 Features)
        # LGBM-Inference: FEATURE_COLS (alle 50, nur wenn lgbm_model aktiv)
        self._daily_feats:      Dict[Tuple, np.ndarray] = {}   # top-20, fuer PPO-Obs
        self._daily_feats_lgbm: Dict[Tuple, object]     = {}   # pd.Series fuer LGBM-Inference

        for sym, df_feat in daily_features.items():
            if sym not in self.tickers:
                continue
            df_f = df_feat.copy()
            if "date" in df_f.columns:
                df_f["_d"] = pd.to_datetime(df_f["date"]).dt.date
            else:
                df_f["_d"] = pd.to_datetime(df_f.index).date
            for _, row in df_f.iterrows():
                d = row["_d"]
                # TOP-20 fuer PPO-Observation
                self._daily_feats[(sym, d)] = np.array(
                    [float(row[c]) if c in row.index and not pd.isna(row[c]) else 0.0
                     for c in TOP20_FEATURE_COLS],
                    dtype=np.float32,
                )
                # Vollstaendige Features als pd.Series fuer LGBM (nur wenn Modell geladen)
                if self._lgbm_model is not None:
                    self._daily_feats_lgbm[(sym, d)] = row

        # Bar-Schedule aufbauen: [(trading_day, bar_idx_in_day, timestamp), ...]
        # Referenz: Ticker mit den meisten Bars
        ref_sym = max(self.tickers, key=lambda s: len(self._arr_close[s]))
        self._bar_schedule: List[Tuple[date_type, int, pd.Timestamp]] = \
            self._build_bar_schedule(ref_sym, train_start, train_end)

        # Alle einzigartigen Handelstage
        self._all_trade_days: List[date_type] = sorted(
            set(day for day, _, _ in self._bar_schedule)
        )

        # Letzte bekannte Array-Indizes (Forward-Fill fuer fehlende Bars)
        self._last_idx:   Dict[str, int]   = {sym: 0     for sym in self.tickers}
        self._last_price: Dict[str, float] = {sym: 0.0   for sym in self.tickers}

        # Observation-Space
        # obs_dim = n_tickers * (N_FEATURES_TOTAL + N_PORTFOLIO_FEATS) + N_GLOBAL_FEATS
        # N_FEATURES_TOTAL = N_DAILY(20) + N_INTRADAY(6) + N_LGBM(2) = 28
        obs_dim = self.n_tickers * (N_FEATURES_TOTAL + N_PORTFOLIO_FEATS) + N_GLOBAL_FEATS
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.MultiDiscrete(
            [N_ACTIONS] * self.n_tickers, dtype=np.int64
        )

        # Regime-Feature-Indizes (fuer Bear-Bonus)
        try:
            self._idx_crash = FEATURE_COLS.index("regime_crash_prob")
            self._idx_bear  = FEATURE_COLS.index("regime_bear_prob")
        except ValueError:
            self._idx_crash = self._idx_bear = -1

        # RNG + Episode-State
        self._rng = np.random.default_rng(seed)
        self._init_episode_state()

    # ── Bar-Schedule aufbauen ─────────────────────────────────────────────────

    def _build_bar_schedule(
        self,
        ref_sym:     str,
        train_start: Optional[date_type],
        train_end:   Optional[date_type],
    ) -> List[Tuple[date_type, int, pd.Timestamp]]:
        """
        Erstellt sortierten Bar-Schedule aus Referenz-Ticker.
        Jede Zeile: (handelstag, bar_idx_innerhalb_tag, timestamp)
        Nutzt _ts_to_idx (numpy-Array-Indizes) statt DataFrame.
        """
        all_ts = sorted(self._ts_to_idx[ref_sym].keys())

        schedule = []
        current_day    = None
        bar_idx_in_day = 0

        for ts in all_ts:
            d = ts.date() if hasattr(ts, "date") else pd.Timestamp(ts).date()
            if train_start and d < train_start:
                continue
            if train_end and d > train_end:
                continue
            if d != current_day:
                current_day    = d
                bar_idx_in_day = 0
            schedule.append((d, bar_idx_in_day, ts))
            bar_idx_in_day += 1

        return schedule

    # ── Episode-State ─────────────────────────────────────────────────────────

    def _init_episode_state(self) -> None:
        self.cash                   = self.initial_capital
        self.positions:             Dict[str, _IntradayPosition] = {}
        self._return_hist:          List[float] = []
        self._peak_equity           = self.initial_capital
        self._step                  = 0
        self._ep_schedule:          List[Tuple[date_type, int, pd.Timestamp]] = []
        self._trades_today:         int = 0
        self._session_start_equity: float = self.initial_capital
        self._current_day:          Optional[date_type] = None
        # Stop-Loss-Cooldown: nach SL-Hit MIN_HOLD_BARS lang kein Re-Entry erlaubt
        self._sl_cooldown:          Dict[str, int] = {}  # sym -> bar_step_after_which_allowed

    # ── gym.Env Interface ─────────────────────────────────────────────────────

    def reset(
        self,
        seed:    Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self._init_episode_state()

        if not self._all_trade_days:
            return np.zeros(self.observation_space.shape, dtype=np.float32), {}

        n_days = len(self._all_trade_days)
        max_start = max(0, n_days - self.episode_days - 1)
        start_day_idx = int(self._rng.integers(0, max_start + 1)) if max_start > 0 else 0
        end_day_idx   = min(start_day_idx + self.episode_days, n_days)

        ep_days_set = set(self._all_trade_days[start_day_idx:end_day_idx])

        # Bar-Schedule auf Episode-Tage einschraenken
        self._ep_schedule = [
            entry for entry in self._bar_schedule
            if entry[0] in ep_days_set
        ]

        return self._build_obs(), {}

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, dict]:

        if self._step >= len(self._ep_schedule):
            return self._build_obs(), 0.0, True, False, {}

        day, bar_idx, timestamp = self._ep_schedule[self._step]

        # Neuer Handelstag: Zustand zuruecksetzen
        if day != self._current_day:
            self._current_day     = day
            self._trades_today    = 0
            self._session_start_equity = self._equity(self._get_bar_prices(timestamp))

        # Aktuelle Preise
        bar_prices = self._get_bar_prices(timestamp)
        prev_eq    = self._equity(bar_prices)

        # Overnight-Schutz: 30min vor Schluss alle Non-Crypto-Positionen schliessen
        for sym in list(self.positions.keys()):
            ac = self._asset_class.get(sym, 0)
            if ac != 3:  # Nicht Crypto
                if bar_idx >= BARS_PER_SESSION.get(ac, 78) - OVERNIGHT_CLOSE_BARS_BEFORE:
                    price = bar_prices.get(sym)
                    if price and price > 0:
                        self._close(sym, price)

        # Stop-Loss: Position schlieszen wenn unrealisierter Verlust > STOP_LOSS_PCT
        # Muss VOR Aktions-Ausfuehrung laufen, damit SL-geschlossene Positionen
        # nicht erneut per Aktion bedient werden.
        # Cooldown: MIN_HOLD_BARS lang kein Re-Entry nach SL-Hit (verhindert
        # rasches Re-Entry in falsche Richtung nach jedem Stop-Loss).
        trades_this_step = 0
        for sym in list(self.positions.keys()):
            pos   = self.positions[sym]
            price = bar_prices.get(sym)
            if price and price > 0:
                if pos.is_short:
                    unreal_pct = (pos.entry_price - price) / pos.entry_price
                else:
                    unreal_pct = (price - pos.entry_price) / pos.entry_price
                if unreal_pct < -STOP_LOSS_PCT:
                    self._close(sym, price)
                    self._trades_today  += 1
                    trades_this_step    += 1
                    # Kein Re-Entry vor self._step + MIN_HOLD_BARS
                    self._sl_cooldown[sym] = self._step + MIN_HOLD_BARS

        # Aktionen ausfuehren
        for i, sym in enumerate(self.tickers):
            price = bar_prices.get(sym)
            if price and price > 0:
                action = int(actions[i])
                if action != HOLD:
                    had_pos = sym in self.positions
                    self._execute(sym, action, price, day, bar_idx)
                    now_has_pos = sym in self.positions
                    # Trade zaehlen wenn sich Positions-Status geaendert hat
                    if had_pos != now_has_pos or (action != HOLD and had_pos):
                        self._trades_today  += 1
                        trades_this_step     += 1

        curr_eq = self._equity(bar_prices)
        reward  = self._reward(prev_eq, curr_eq, trades_this_step)

        self._step += 1
        done = self._step >= len(self._ep_schedule)

        # Bankruptcy-Schutz
        if curr_eq < self.initial_capital * 0.20:
            reward -= 5.0
            done = True
            bar_prices2 = self._get_bar_prices(timestamp)
            for sym in list(self.positions.keys()):
                p = bar_prices2.get(sym)
                if p:
                    self._close(sym, p)

        return (
            self._build_obs(),
            reward,
            done,
            False,
            {
                "equity":       max(curr_eq, 0.0),
                "cash":         self.cash,
                "n_pos":        len(self.positions),
                "trades_today": self._trades_today,
                "day":          str(day),
                "bar_idx":      bar_idx,
            },
        )

    def render(self):
        pass

    def close(self):
        pass

    # ── Preise ermitteln ──────────────────────────────────────────────────────

    def _get_bar_prices(self, timestamp: pd.Timestamp) -> Dict[str, Optional[float]]:
        """
        Gibt aktuelle Bar-Schlusskurse zurueck (O(1) via numpy-Array-Index).
        Fehlende Bars: Forward-Fill via self._last_price.
        """
        prices: Dict[str, Optional[float]] = {}
        for sym in self.tickers:
            idx = self._ts_to_idx[sym].get(timestamp)
            if idx is not None:
                p = float(self._arr_close[sym][idx])
                self._last_price[sym] = p
                self._last_idx[sym]   = idx
                prices[sym] = p
            else:
                p = self._last_price.get(sym, 0.0)
                prices[sym] = p if p > 0 else None
        return prices

    # ── Action Execution ──────────────────────────────────────────────────────

    def _execute(
        self,
        sym:     str,
        action:  int,
        price:   float,
        day:     date_type,
        bar_idx: int,
    ) -> None:
        # Stop-Loss-Cooldown: kein neuer Eintritt solange Cooldown aktiv
        if self._sl_cooldown.get(sym, 0) > self._step:
            return

        pos      = self.positions.get(sym)
        tot_eq   = max(self._equity(self._get_bar_prices_simple(sym, price)), 1.0)
        cost_m   = self._cost_mult.get(sym, 0.0014)
        ac       = self._asset_class.get(sym, 0)

        if action == HOLD:
            return

        elif action == LONG:
            # Bestehendes Short schlieszen, dann Long eingehen (Mindesthaltezeit beachten)
            if pos is not None and pos.is_short:
                if self._step - pos.entry_step < MIN_HOLD_BARS:
                    return  # Noch nicht lang genug gehalten
                self._close(sym, price)
                pos = None
            if pos is not None:
                return  # Schon Long: halten
            frac    = min(MAX_POS_PCT, 1.0)
            capital = min(tot_eq * frac, self.cash * 0.99)
            qty     = int(capital / (price * (1 + cost_m)))
            if qty <= 0:
                return
            cost = qty * price * (1 + cost_m)
            if cost > self.cash:
                return
            self.cash -= cost
            self.positions[sym] = _IntradayPosition(
                sym, price, qty, is_short=False, entry_step=self._step
            )

        elif action == SHORT_ACT:
            # Bestehendes Long schlieszen, dann Short eingehen (Mindesthaltezeit beachten)
            if pos is not None and not pos.is_short:
                if self._step - pos.entry_step < MIN_HOLD_BARS:
                    return  # Noch nicht lang genug gehalten
                self._close(sym, price)
                pos = None
            if pos is not None:
                return  # Schon Short: halten
            # Short-Restriktion fuer Stocks
            if ac == 0:
                feats = self._daily_feats.get((sym, day))
                if feats is not None and self._idx_bear >= 0:
                    bear_p  = float(feats[self._idx_bear])
                    crash_p = float(feats[self._idx_crash])
                    if not (bear_p > 0.35 or crash_p > 0.25):
                        return
            # Gesamt-Short-Exposure pruefen
            total_short_val = sum(
                p.qty * self._last_price.get(s, p.entry_price)
                for s, p in self.positions.items() if p.is_short
            )
            if total_short_val >= tot_eq * 0.40:
                return
            frac    = min(MAX_POS_PCT, 1.0)
            capital = min(tot_eq * frac, tot_eq * 0.40 - total_short_val)
            qty     = int(capital / price)
            if qty <= 0:
                return
            proceeds = qty * price * (1 - cost_m)
            self.cash += proceeds
            self.positions[sym] = _IntradayPosition(
                sym, price, qty, is_short=True, entry_step=self._step
            )

    def _get_bar_prices_simple(
        self, sym: str, price: float
    ) -> Dict[str, Optional[float]]:
        """Schnelle Preis-Dict Erstellung fuer Equity-Berechnung."""
        prices = {s: self._last_price.get(s) for s in self.tickers}
        prices[sym] = price
        return prices

    def _close(self, sym: str, price: float) -> None:
        pos = self.positions.pop(sym, None)
        if pos is None:
            return
        cost_m = self._cost_mult.get(sym, 0.0014)
        if pos.is_short:
            cost = pos.qty * price * (1 + cost_m)
            self.cash -= cost
        else:
            self.cash += pos.qty * price * (1 - cost_m)

    def _close_partial(
        self, sym: str, pos: _IntradayPosition, qty: int, price: float
    ) -> None:
        if qty >= pos.qty:
            self._close(sym, price)
            return
        cost_m = self._cost_mult.get(sym, 0.0014)
        if pos.is_short:
            cost = qty * price * (1 + cost_m)
            self.cash -= cost
        else:
            self.cash += qty * price * (1 - cost_m)
        pos.qty -= qty

    # ── Equity ───────────────────────────────────────────────────────────────

    def _equity(self, bar_prices: Dict[str, Optional[float]]) -> float:
        eq = self.cash
        for sym, pos in self.positions.items():
            price = bar_prices.get(sym) or pos.entry_price
            if pos.is_short:
                eq -= pos.qty * price
            else:
                eq += pos.qty * price
        return max(float(eq), 0.0)

    # ── Reward ────────────────────────────────────────────────────────────────

    def _reward(
        self,
        prev_eq:            float,
        curr_eq:            float,
        trades_done_this_step: int,
    ) -> float:
        if prev_eq <= 0:
            return 0.0

        bar_ret = (curr_eq - prev_eq) / max(prev_eq, 1.0)
        self._return_hist.append(bar_ret)
        if len(self._return_hist) > 20:
            self._return_hist.pop(0)

        # Sharpe-Proxy (Bar-Returns sind klein -> vol normalisiert)
        vol = (float(np.std(self._return_hist))
               if len(self._return_hist) >= 5 else 0.01)
        vol = max(vol, 1e-6)
        reward = bar_ret / vol

        # Drawdown-Penalty
        if curr_eq > self._peak_equity:
            self._peak_equity = curr_eq
        dd = (curr_eq - self._peak_equity) / max(self._peak_equity, 1.0)
        if dd < -0.05:
            reward += 0.5 * dd

        # Overtrading-Penalty: nur wenn ein neuer Trade gemacht wurde UND Tageslimit
        # ueberschritten ist. Verhindert kumulative Bestrafung fuer vergangenes
        # Overtrading (wuerde Reward-Signal in spaeten Tagesbars zerstoeren).
        if trades_done_this_step > 0 and self._trades_today > MAX_DAILY_TRADES:
            excess = min(trades_done_this_step,
                         self._trades_today - MAX_DAILY_TRADES)
            reward -= OVERTRADING_PENALTY * excess

        # Hold-Bonus fuer Positionen die lange gehalten wurden
        for sym, pos in self.positions.items():
            bars_held = self._step - pos.entry_step
            if bars_held >= HOLD_BONUS_MIN_BARS and bar_ret > 0:
                reward += HOLD_BONUS_MULT * bar_ret

        return float(np.clip(reward, -REWARD_CLIP, REWARD_CLIP))

    # ── Observation ───────────────────────────────────────────────────────────

    def _build_obs(self) -> np.ndarray:
        obs_dim = self.n_tickers * (N_FEATURES_TOTAL + N_PORTFOLIO_FEATS) + N_GLOBAL_FEATS

        if self._step >= len(self._ep_schedule):
            return np.zeros(obs_dim, dtype=np.float32)

        day, bar_idx, timestamp = self._ep_schedule[self._step]
        bar_prices = self._get_bar_prices(timestamp)
        tot_eq     = max(self._equity(bar_prices), 1.0)
        parts:     List[np.ndarray] = []

        for sym in self.tickers:
            # Daily-Features (20, TOP20_FEATURE_COLS)
            daily_feats = self._daily_feats.get(
                (sym, day), np.zeros(N_DAILY_FEATURES, dtype=np.float32)
            )

            # Intraday-Features (6)
            intraday_feats = self._compute_intraday_feats(sym, timestamp, bar_idx, day)

            # Portfolio-Features (5)
            pos = self.positions.get(sym)
            if pos is not None:
                price      = bar_prices.get(sym) or pos.entry_price
                pos_pct    = (pos.qty * price) / tot_eq
                unreal_pnl = pos.unrealized_pnl(price) / tot_eq
                ac         = self._asset_class.get(sym, 0)
                bars_per_s = BARS_PER_SESSION.get(ac, 78)
                bars_held  = self._step - pos.entry_step
                bars_norm  = min(bars_held / bars_per_s, 1.0)
                is_long_f  = 0.0 if pos.is_short else 1.0
                is_short_f = 1.0 if pos.is_short else 0.0
            else:
                pos_pct = unreal_pnl = bars_norm = is_long_f = is_short_f = 0.0

            pf = np.array(
                [pos_pct, unreal_pnl, bars_norm, is_long_f, is_short_f],
                dtype=np.float32,
            )
            # LGBM-Signal-Features (2): lgbm_trend, lgbm_confidence
            lgbm_feats = self._compute_lgbm_signal(sym, day)
            parts.append(np.concatenate([daily_feats, intraday_feats, lgbm_feats, pf]))

        # Globale Features (3)
        cash_pct           = self.cash / tot_eq
        dd                 = (tot_eq - self._peak_equity) / max(self._peak_equity, 1.0)
        trades_today_norm  = self._trades_today / max(MAX_DAILY_TRADES, 1)
        parts.append(np.array([cash_pct, dd, trades_today_norm], dtype=np.float32))

        obs = np.concatenate(parts)
        return np.nan_to_num(obs, nan=0.0, posinf=5.0, neginf=-5.0).astype(np.float32)

    def _compute_intraday_feats(
        self,
        sym:       str,
        timestamp: pd.Timestamp,
        bar_idx:   int,
        day:       date_type,
    ) -> np.ndarray:
        """
        Berechnet 6 Intraday-Features aus precomputed numpy-Arrays.
        O(1) Index-Lookup + O(bar_idx) VWAP-Berechnung.
        Kein DataFrame-Zugriff waehrend Training.
        """
        ac = self._asset_class.get(sym, 0)

        # Aktueller Array-Index (Forward-Fill wenn nicht vorhanden)
        idx = self._ts_to_idx[sym].get(timestamp, self._last_idx.get(sym, 0))
        if idx >= len(self._arr_close[sym]):
            return np.zeros(N_INTRADAY_FEATURES, dtype=np.float32)

        closes  = self._arr_close[sym]
        volumes = self._arr_vol[sym]
        highs   = self._arr_high[sym]
        lows    = self._arr_low[sym]
        n_arr   = len(closes)

        # Letzten 20 Bars (Rolling-Window)
        w_start = max(0, idx - 19)
        c_win   = closes[w_start : idx + 1]
        v_win   = volumes[w_start : idx + 1]
        n       = len(c_win)

        cur_c   = closes[idx]
        cur_v   = volumes[idx]

        # ret_1bar
        ret_1bar = 0.0
        if idx >= 1 and closes[idx - 1] != 0:
            ret_1bar = float((cur_c - closes[idx - 1]) / closes[idx - 1])

        # ret_5bar
        ret_5bar = 0.0
        if idx >= 5 and closes[idx - 5] != 0:
            ret_5bar = float((cur_c - closes[idx - 5]) / closes[idx - 5])

        # Intraday-VWAP: Bars seit Session-Open via _day_start (kein DataFrame-Mask!)
        day_start_idx = self._day_start[sym].get(day, idx)
        d_end         = idx + 1
        d_close = closes[day_start_idx : d_end]
        d_high  = highs[day_start_idx : d_end]
        d_low   = lows[day_start_idx : d_end]
        d_vol   = volumes[day_start_idx : d_end]

        intraday_vwap_dev = 0.0
        if len(d_close) > 0:
            typical   = (d_high + d_low + d_close) / 3.0
            total_vol = d_vol.sum()
            if total_vol > 0:
                vwap = float(np.dot(typical, d_vol) / total_vol)
                if vwap > 0:
                    intraday_vwap_dev = float((cur_c - vwap) / vwap)

        # vol_spike_bar: aktuelles Vol / Avg der letzten 19 Bars
        avg_vol = float(np.mean(v_win[:-1])) if len(v_win) > 1 else 1.0
        vol_spike_bar = float(cur_v / avg_vol) if avg_vol > 0 else 1.0

        # time_in_session
        bars_per_s      = BARS_PER_SESSION.get(ac, 78)
        time_in_session = float(bar_idx) / float(bars_per_s)

        # session_pnl_pct (vereinfacht: nur eigene Position)
        sess_eq = max(self._session_start_equity, 1.0)
        curr_eq = self._equity({sym: float(cur_c)})
        session_pnl_pct = float((curr_eq - sess_eq) / sess_eq)

        feats = np.array([
            ret_1bar, ret_5bar, intraday_vwap_dev,
            vol_spike_bar, time_in_session, session_pnl_pct,
        ], dtype=np.float32)

        return np.clip(feats, -5.0, 5.0)

    # ── LGBM Trend-Signal ─────────────────────────────────────────────────────

    def _compute_lgbm_signal(
        self,
        sym: str,
        day: date_type,
    ) -> np.ndarray:
        """
        Berechnet LightGBM-Trend-Signal als 2-dim Feature-Vektor.

        Returns:
          [lgbm_trend, lgbm_confidence]
          lgbm_trend:      -1.0 = bearish | 0.0 = neutral | +1.0 = bullish
          lgbm_confidence:  0.0 – 1.0 (= |ensemble_score - 0.5| * 2)

        Faellt auf (0.0, 0.0) zurueck wenn kein Modell geladen oder keine Features.
        Wird nur einmal pro Tages-Bar berechnet (nicht pro Intraday-Bar), da taeglich
        aktualisierte Features als Input dienen.
        """
        if self._lgbm_model is None:
            return np.zeros(N_LGBM_FEATURES, dtype=np.float32)

        row = self._daily_feats_lgbm.get((sym, day))
        if row is None:
            return np.zeros(N_LGBM_FEATURES, dtype=np.float32)

        try:
            result = self._lgbm_model.predict_single(row, self._lgbm_fold_idx)
            score  = float(result.get("ensemble_score", 0.5))
            # Signal: bullish wenn > 0.6, bearish wenn < 0.4, sonst neutral
            if score > 0.60:
                trend = 1.0
            elif score < 0.40:
                trend = -1.0
            else:
                trend = 0.0
            confidence = float(abs(score - 0.5) * 2.0)  # 0.0-1.0
            return np.array([trend, confidence], dtype=np.float32)
        except Exception:
            return np.zeros(N_LGBM_FEATURES, dtype=np.float32)

    # ── Portfolio Summary ─────────────────────────────────────────────────────

    def get_portfolio_summary(self) -> dict:
        """Gibt aktuellen Portfolio-Status zurueck (fuer Debugging/Logging)."""
        if not self._ep_schedule or self._step >= len(self._ep_schedule):
            return {}

        day, bar_idx, timestamp = self._ep_schedule[
            min(self._step, len(self._ep_schedule) - 1)
        ]
        bar_prices = self._get_bar_prices(timestamp)
        eq         = self._equity(bar_prices)

        return {
            "equity":       round(eq, 2),
            "cash":         round(self.cash, 2),
            "n_pos":        len(self.positions),
            "trades_today": self._trades_today,
            "day":          str(day),
            "bar_idx":      bar_idx,
            "positions": {
                s: {
                    "qty":      p.qty,
                    "is_short": p.is_short,
                    "entry":    p.entry_price,
                    "unreal":   round(
                        p.unrealized_pnl(bar_prices.get(s, p.entry_price)), 2
                    ),
                }
                for s, p in self.positions.items()
            },
        }
