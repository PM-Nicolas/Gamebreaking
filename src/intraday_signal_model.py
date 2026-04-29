#!/usr/bin/env python3
"""
intraday_signal_model.py  --  LightGBM Intraday Signal-Modell (15min / 5min Bars)
===================================================================================
Ersetzt den PPO-RL-Intraday-Agenten durch ein stabiles LightGBM-Ensemble.

Architektur:
  - bis zu 75 Features: 50 Daily-Features (analyst_ml.py, optional) + 25 Intraday-Features
  - 4 Classifier: 2 Long-Horizonte (4bar, 26bar) + 2 Short-Horizonte
  - Walk-Forward: 9 Monate Train / 2 Monate Val / 1 Monat Test
  - Ensemble-Voting: 2-von-3 Stimmen fuer Signal
  - Regime-basiertes Position Sizing via HMM-Posterior
  - Risk Management: Stop-Loss -3%, Trailing Stop, Overnight-Schutz

Horizonte bei 15min-Bars:
  4 Bars  =  1 Stunde
  26 Bars =  1 Handelstag  (6.5h * 4 = 26)
  78 Bars =  3 Handelstage

CLI:
  python intraday_signal_model.py --tickers AAPL TSLA NVDA AMD --start 2024-01-01 --backtest
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import warnings
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ── Optionale Abhaengigkeiten ─────────────────────────────────────────────────

try:
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import roc_auc_score
    _SKL_OK = True
except ImportError:
    _SKL_OK = False
    print("[intraday_lgbm] WARN: scikit-learn nicht installiert -> pip install scikit-learn")

try:
    import lightgbm as lgb
    _LGB_OK = True
except ImportError:
    _LGB_OK = False
    print("[intraday_lgbm] WARN: lightgbm nicht installiert -> pip install lightgbm")

# ── Projekt-Imports ───────────────────────────────────────────────────────────

try:
    from analyst_ml import (
        FeatureEngineer,
        FEATURE_COLS,
        TOP20_FEATURE_COLS,
        DEFAULT_SECTOR_MAP,
    )
    _ANALYST_OK = True
except ImportError:
    _ANALYST_OK = False
    FEATURE_COLS: List[str] = []
    TOP20_FEATURE_COLS: List[str] = []
    DEFAULT_SECTOR_MAP: Dict[str, str] = {}
    print("[intraday_lgbm] WARN: analyst_ml nicht gefunden -- Daily-Features deaktiviert")

try:
    from intraday_data import IntradayDataLoader
    _INTRADAY_OK = True
except ImportError:
    _INTRADAY_OK = False
    print("[intraday_lgbm] WARN: intraday_data nicht gefunden")

try:
    from regime_detector import RegimeDetector
    _REGIME_OK = True
except ImportError:
    _REGIME_OK = False
    print("[intraday_lgbm] WARN: regime_detector nicht gefunden -- Regime-Schutz deaktiviert")

try:
    from backtest_ml import load_all_bars, build_features, _safe_print, compute_metrics
    _BACKTEST_OK = True
except ImportError:
    _BACKTEST_OK = False
    def _safe_print(text: str) -> None:
        try:
            print(text)
        except UnicodeEncodeError:
            print(text.encode("ascii", "replace").decode())

# ── Konstanten ────────────────────────────────────────────────────────────────

MODEL_DIR   = Path("models")
RESULTS_DIR = Path("backtest_results")
MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# Bars pro Handelstag bei 15min: 6.5h * 4 = 26
BARS_PER_DAY_15MIN = 26
# Bars pro Handelstag bei 5min: 6.5h * 12 = 78
BARS_PER_DAY_5MIN  = 78

# Marktschluss-Puffer: 30min vor Close = 2 Bars (15min) / 6 Bars (5min)
OVERNIGHT_CLOSE_BUFFER_15MIN = 2
OVERNIGHT_CLOSE_BUFFER_5MIN  = 6

# Handelstag: Session-Stunden (US-Markt)
SESSION_START_HOUR = 9
SESSION_START_MIN  = 30
SESSION_END_HOUR   = 16
SESSION_END_MIN    = 0

# Mindest-Stichproben
MIN_TRAIN_SAMPLES = 200
MIN_TEST_SAMPLES  = 30

# LightGBM Parameter (Anti-Overfitting + Klassen-Balancing fuer ATR-Targets)
#
# is_unbalance=True: LightGBM normiert Klassen intern auf 50:50, sodass
# die Predictions um 0.5 zentriert bleiben, auch wenn die ATR-Targets
# nur ~25% positive Beispiele haben (base rate).
# Ohne diese Option klumpen Predictions bei ~0.25 und kein Threshold > 0.55
# wird je erreicht.
LGBM_INTRADAY_PARAMS = {
    "objective":         "binary",
    "metric":            "auc",
    "n_estimators":      600,
    "max_depth":         5,
    "num_leaves":        15,
    "min_child_samples": 80,
    "learning_rate":     0.01,
    "reg_alpha":         1.0,
    "reg_lambda":        3.0,
    "subsample":         0.7,
    "colsample_bytree":  0.6,
    "min_gain_to_split": 0.02,
    "is_unbalance":      True,   # normiert Klassengewichte intern -> Probs um 0.5
    "random_state":      42,
    "verbose":           -1,
    "n_jobs":            -1,
}

# Threshold-Grenzen
# LightGBM nutzt is_unbalance=True: Predictions zentriert um 0.5 trotz ~25% Basisrate.
# => 0.60 selektiert ~top 10-15% der Signale (Hochkonfidenz-Filter).
# Crypto braucht hoeheren Threshold: Session-Features (time_in_session, gap_pct etc.)
# sind fuer 24/7 Assets bedeutungslos -> schlechtere Signalqualitaet.
THRESHOLD_FLOOR        = 0.60   # Stocks: top ~10-15% der Signale
THRESHOLD_CEILING      = 0.78   # Obere Grenze fuer Threshold-Optimizer
THRESHOLD_FLOOR_CRYPTO = 0.65   # Crypto: noch hoehere Huerde (24/7, keine Session)

# Kein Ticker wird ausgeschlossen. Das Modell lernt WANN es nicht tradet
# (Confidence-Threshold), nicht WELCHE Ticker es meidet.
# Ticker-Ausschluesse = Overfitting auf historische Daten — naechstes Jahr
# koennte XRP der beste Performer sein.
EXCLUDED_TICKERS: set = set()

# Intraday-Feature-Namen (25 Features) -- alle Lookahead-frei
INTRADAY_FEATURE_COLS = [
    # ── Momentum / Returns ──────────────────────────────────
    "ret_1bar",           # 1-bar return (t-1 → t)
    "ret_4bar",           # 4-bar return  (~1h)
    "ret_12bar",          # 12-bar return (~3h)
    "ret_26bar",          # 26-bar return (~1 Tag)
    # ── Oscillatoren ────────────────────────────────────────
    "rsi_7_intraday",     # RSI(7) schnell
    "rsi_14_intraday",    # RSI(14) standard
    # ── Bollinger Bands ─────────────────────────────────────
    "bb_pos_intraday",    # Position im 20-Bar-BB  (0=untere, 1=obere)
    "bb_width_intraday",  # BB-Breite normiert durch Mittellinie
    # ── VWAP ────────────────────────────────────────────────
    "vwap_dev_intraday",  # Abweichung vom Session-VWAP
    # ── Volumen ─────────────────────────────────────────────
    "vol_spike",          # Volumen / 20-Bar-Avg  (wie bisher)
    "vol_zscore_20",      # Volumen-Z-Score (20-Bar)
    # ── Session-Kontext ─────────────────────────────────────
    "time_in_session",    # 0=Open, 1=Close
    "session_return",     # Kumulativer Return seit Session-Open
    "gap_pct_intraday",   # Vortagsschluss → heutiger Open-Abstand
    "price_vs_session_high",  # (close − Session-High) / Session-High
    "price_vs_session_low",   # (close − Session-Low)  / Session-Low
    # ── Kerzenstruktur ──────────────────────────────────────
    "hl_ratio",           # (High−Low) / Close  (Bar-Volatilität)
    "body_ratio",         # |Open−Close| / (High−Low+ε)
    "close_vs_open",      # Close / Open − 1  (Bar-Richtung)
    "upper_shadow",       # Oberer Docht-Anteil
    "lower_shadow",       # Unterer Docht-Anteil
    # ── Trend ───────────────────────────────────────────────
    "ema_9_26_ratio",     # EMA(9)/EMA(26) − 1  (Trend-Richtung)
    "momentum_bars",      # Anteil positiver Bars (10-Bar)
    # ── Volatilität ─────────────────────────────────────────
    "atr_14_norm",        # ATR(14) normiert durch Close
]

# Gesamt-Feature-Set: Daily-Features (sofern vorhanden) + 25 Intraday
ALL_FEATURE_COLS = FEATURE_COLS + INTRADAY_FEATURE_COLS

# Regime-Multiplikatoren fuer Position Sizing
REGIME_MULTIPLIER = {
    "bull":     {"long": 1.0, "short": 0.3},
    "sideways": {"long": 0.6, "short": 0.6},
    "bear":     {"long": 0.3, "short": 1.0},
    "crash":    {"long": 0.0, "short": 0.5},
}

# Risk-Management-Parameter
# Exit-Strategie: Hard-Stop + Zeit-Exit (kein Profit-Target).
#
#   Symmetrisches Exit-Design:
#     STOP_LOSS_PCT         = 2.5%  (Verlust-Cap — etwas weiter als vorher)
#     PROFIT_TARGET_MULT    = 0     (Deaktiviert — Winners laufen bis MAX_HOLD)
#     => PF ≈ WR / (1 - WR) weil avg_win ≈ avg_loss (beide = Markt-Drift in 4h)
#     => Mit WR ~52%: PF ≈ 1.08
#
#   Rationale: Profit-Target (2.7%) wird in 240min selten erreicht.
#     => avg_win = 1.3% << avg_loss = 1.8% (kein Target, aber Stop greift)
#     => Loesung: Stop weiter setzen, Target entfernen, Zeit-Exit als Hauptexit.
#
#   BREAKEVEN_TRIGGER und TRAILING_STEP_X deaktiviert.
#   MAX_HOLD_MINUTES = 240: Stocks laufen max 4h oder bis Session-Close (is_near_session_close).
STOP_LOSS_PCT             = 0.025  # -2.5% Hard-Stop (etwas weiter: weniger Noise-Stops)
PROFIT_TARGET_MULTIPLIER  = 0      # 0 = Profit-Target deaktiviert
BREAKEVEN_TRIGGER         = 0.990  # Deaktiviert
TRAILING_STEP_1           = 0.990  # Deaktiviert
TRAILING_STEP_2           = 0.990  # Deaktiviert
# 240 min = 16 Bars a 15min — gibt 2.7%-Profit-Target genuegend Zeit zum Greifen
MAX_HOLD_MINUTES          = 240
MAX_POS_PCT         = 0.25   # Maximale Position Aktien: 25% des Portfolios
MAX_POS_PCT_CRYPTO  = 0.20   # Maximale Position Crypto: 20% (hoehere Volatilitaet)
MAX_TOTAL_EXPOSURE  = 0.80   # Maximale Gesamt-Exposure: 80%
MAX_SHORT_EXPOSURE  = 0.40   # Maximale Short-Exposure: 40%
MAX_CRYPTO_EXPOSURE = 0.40   # Maximale Gesamt-Crypto-Exposure: 40%
MAX_SECTOR_POSITIONS = 3     # Max. Positionen pro Sektor

# Crypto-Suffixe fuer Asset-Klassen-Erkennung (Risk-Management)
_CRYPTO_SYMBOLS_SUFFIXES = ("-USD", "-USDT", "-BTC")


# ── Intraday Feature Engineering ─────────────────────────────────────────────

def _rsi_series_intraday(closes: np.ndarray, period: int = 14) -> np.ndarray:
    """RSI(14) fuer Intraday-Schlusskurse (Wilder Smoothing)."""
    n = len(closes)
    if n < period + 1:
        return np.full(n, 50.0)
    deltas = np.diff(closes)
    result = np.full(n, 50.0)
    gains  = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = gains[:period].mean()
    avg_loss = losses[:period].mean()
    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        rs = avg_gain / max(avg_loss, 1e-10)
        result[i + 1] = 100.0 - (100.0 / (1.0 + rs))
    return result


def _ema_series(values: np.ndarray, period: int) -> np.ndarray:
    """Exponential Moving Average (Pandas-kompatibel, keine Lookahead)."""
    result = np.full(len(values), np.nan)
    if len(values) < period:
        return result
    alpha = 2.0 / (period + 1)
    result[period - 1] = values[:period].mean()
    for i in range(period, len(values)):
        result[i] = alpha * values[i] + (1.0 - alpha) * result[i - 1]
    return result


def _atr_series(highs: np.ndarray, lows: np.ndarray,
                closes: np.ndarray, period: int = 14) -> np.ndarray:
    """ATR(period) ueber True Range (Wilder Smoothing)."""
    n = len(closes)
    tr = np.zeros(n)
    tr[0] = highs[0] - lows[0]
    for i in range(1, n):
        tr[i] = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i]  - closes[i - 1]),
        )
    atr = np.full(n, np.nan)
    if n < period:
        return atr
    atr[period - 1] = tr[:period].mean()
    for i in range(period, n):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period
    return atr


def compute_intraday_features(df: pd.DataFrame, bar_minutes: int = 15) -> pd.DataFrame:
    """
    Berechnet 25 Intraday-Features auf einem OHLCV-DataFrame mit DatetimeIndex.

    Kein Lookahead: Jede Zeile nutzt nur Daten bis und einschliesslich dieser Zeile.

    Args:
        df:          DataFrame mit Spalten open, high, low, close, volume
                     und DatetimeIndex (tz-naive, UTC)
        bar_minutes: Auflosung (5 oder 15)

    Returns:
        DataFrame mit denselben Spalten + 25 neue INTRADAY_FEATURE_COLS
    """
    df = df.copy()
    closes  = df["close"].values.astype(float)
    volumes = df["volume"].values.astype(float)
    opens   = df["open"].values.astype(float)
    highs   = df["high"].values.astype(float)
    lows    = df["low"].values.astype(float)
    n       = len(df)

    bars_per_day = BARS_PER_DAY_15MIN if bar_minutes == 15 else BARS_PER_DAY_5MIN
    bars_3h      = 12 if bar_minutes == 15 else 36

    # ── ret_1bar ──────────────────────────────────────────────────────────────
    ret_1bar = np.full(n, 0.0)
    ret_1bar[1:] = np.where(closes[:-1] != 0, closes[1:] / closes[:-1] - 1.0, 0.0)

    # ── ret_4bar ──────────────────────────────────────────────────────────────
    ret_4bar = np.full(n, 0.0)
    for i in range(4, n):
        if closes[i - 4] != 0:
            ret_4bar[i] = closes[i] / closes[i - 4] - 1.0

    # ── ret_12bar (~3h) ───────────────────────────────────────────────────────
    ret_12bar = np.full(n, 0.0)
    for i in range(bars_3h, n):
        if closes[i - bars_3h] != 0:
            ret_12bar[i] = closes[i] / closes[i - bars_3h] - 1.0

    # ── ret_26bar (~1 Handelstag) ─────────────────────────────────────────────
    ret_26bar = np.full(n, 0.0)
    for i in range(bars_per_day, n):
        if closes[i - bars_per_day] != 0:
            ret_26bar[i] = closes[i] / closes[i - bars_per_day] - 1.0

    # ── RSI(7) und RSI(14) ────────────────────────────────────────────────────
    rsi_7_intraday  = _rsi_series_intraday(closes, period=7)
    rsi_14_intraday = _rsi_series_intraday(closes, period=14)

    # ── Bollinger Bands (20-Bar) ──────────────────────────────────────────────
    bb_pos_intraday   = np.full(n, 0.5)
    bb_width_intraday = np.full(n, 0.0)
    window_bb = 20
    for i in range(window_bb - 1, n):
        c_slice = closes[i - window_bb + 1: i + 1]
        mu    = c_slice.mean()
        sigma = c_slice.std()
        if sigma > 0 and mu > 0:
            upper = mu + 2.0 * sigma
            lower = mu - 2.0 * sigma
            span  = upper - lower
            bb_pos_intraday[i]   = np.clip((closes[i] - lower) / span, 0.0, 1.0)
            bb_width_intraday[i] = span / mu  # normiert
        else:
            bb_pos_intraday[i]   = 0.5
            bb_width_intraday[i] = 0.0

    # ── VWAP-Abweichung (Session-Reset) ──────────────────────────────────────
    vwap_dev_intraday = np.full(n, 0.0)
    if isinstance(df.index, pd.DatetimeIndex):
        idx = df.index
        cum_pv  = 0.0
        cum_vol = 0.0
        prev_day = None
        for i in range(n):
            curr_day = idx[i].date()
            if curr_day != prev_day:
                cum_pv  = 0.0
                cum_vol = 0.0
                prev_day = curr_day
            tp = (highs[i] + lows[i] + closes[i]) / 3.0
            cum_pv  += tp * max(volumes[i], 1e-10)
            cum_vol += max(volumes[i], 1e-10)
            vwap = cum_pv / cum_vol
            if vwap != 0:
                vwap_dev_intraday[i] = (closes[i] - vwap) / vwap

    # ── Volumen-Spike (20-Bar Avg) ────────────────────────────────────────────
    vol_spike = np.full(n, 1.0)
    vol_zscore_20 = np.full(n, 0.0)
    window_vs = 20
    for i in range(window_vs, n):
        vol_slice = volumes[i - window_vs: i]
        avg_vol   = vol_slice.mean()
        std_vol   = vol_slice.std()
        if avg_vol > 0:
            vol_spike[i] = np.clip(volumes[i] / avg_vol, 0.0, 10.0)
        if std_vol > 0:
            vol_zscore_20[i] = np.clip((volumes[i] - avg_vol) / std_vol, -5.0, 5.0)

    # ── Session-Kontext (DatetimeIndex erforderlich) ──────────────────────────
    time_in_session      = np.full(n, 0.5)
    session_return       = np.full(n, 0.0)
    gap_pct_intraday     = np.full(n, 0.0)
    price_vs_session_high = np.full(n, 0.0)
    price_vs_session_low  = np.full(n, 0.0)

    if isinstance(df.index, pd.DatetimeIndex):
        idx      = df.index
        days     = pd.Series(idx.date)
        unique_days = days.unique()
        prev_close   = np.nan

        for d in unique_days:
            day_mask    = (days == d).values
            day_indices = np.where(day_mask)[0]
            nd = len(day_indices)
            if nd == 0:
                continue

            # time_in_session: 0..1 innerhalb dieses Tages
            time_in_session[day_indices] = np.linspace(0.0, 1.0, nd)

            # session_return: relativ zum Open des ersten Bars dieses Tages
            open_price = opens[day_indices[0]]
            for k in day_indices:
                if open_price != 0:
                    session_return[k] = closes[k] / open_price - 1.0

            # gap_pct: Vortagsschluss → heutiger Open
            if not np.isnan(prev_close) and prev_close != 0:
                gap = opens[day_indices[0]] / prev_close - 1.0
                gap_pct_intraday[day_indices] = gap

            # Running session High/Low
            run_high = opens[day_indices[0]]
            run_low  = opens[day_indices[0]]
            for k in day_indices:
                run_high = max(run_high, highs[k])
                run_low  = min(run_low,  lows[k])
                if run_high != 0:
                    price_vs_session_high[k] = (closes[k] - run_high) / run_high
                if run_low != 0:
                    price_vs_session_low[k]  = (closes[k] - run_low)  / abs(run_low)

            prev_close = closes[day_indices[-1]]

    # ── Kerzenstruktur ────────────────────────────────────────────────────────
    hl      = highs - lows
    eps     = 1e-8
    hl_safe = np.where(hl < eps, eps, hl)

    hl_ratio    = np.where(closes > 0, hl / closes, 0.0)
    body_ratio  = np.where(hl_safe > 0, np.abs(opens - closes) / hl_safe, 0.0)
    close_vs_open = np.where(opens != 0, closes / opens - 1.0, 0.0)

    # Oberer Docht: High − max(Open, Close)
    upper_shadow = (highs - np.maximum(opens, closes)) / hl_safe
    upper_shadow = np.clip(upper_shadow, 0.0, 1.0)

    # Unterer Docht: min(Open, Close) − Low
    lower_shadow = (np.minimum(opens, closes) - lows) / hl_safe
    lower_shadow = np.clip(lower_shadow, 0.0, 1.0)

    # ── EMA(9) / EMA(26) − 1 (Trend) ─────────────────────────────────────────
    ema_9   = _ema_series(closes, period=9)
    ema_26  = _ema_series(closes, period=26)
    ema_9_26_ratio = np.where(
        (ema_26 > 0) & ~np.isnan(ema_26) & ~np.isnan(ema_9),
        ema_9 / ema_26 - 1.0,
        0.0,
    )

    # ── momentum_bars: Anteil positiver Bars (10-Bar) ─────────────────────────
    momentum_bars = np.full(n, 0.5)
    window_mb = 10
    for i in range(1, n):
        start_i  = max(0, i - window_mb)
        up_count = 0
        total    = 0
        for j in range(start_i, i):
            if j > 0:
                total += 1
                if closes[j] > closes[j - 1]:
                    up_count += 1
        if total > 0:
            momentum_bars[i] = up_count / total

    # ── ATR(14) normiert durch Close ──────────────────────────────────────────
    atr14     = _atr_series(highs, lows, closes, period=14)
    atr_14_norm = np.where(
        (closes > 0) & ~np.isnan(atr14),
        atr14 / closes,
        0.0,
    )



    # ── Zusammenfuehren ───────────────────────────────────────────────────────
    df["ret_1bar"]               = ret_1bar
    df["ret_4bar"]               = ret_4bar
    df["ret_12bar"]              = ret_12bar
    df["ret_26bar"]              = ret_26bar
    df["rsi_7_intraday"]         = rsi_7_intraday
    df["rsi_14_intraday"]        = rsi_14_intraday
    df["bb_pos_intraday"]        = bb_pos_intraday
    df["bb_width_intraday"]      = bb_width_intraday
    df["vwap_dev_intraday"]      = vwap_dev_intraday
    df["vol_spike"]              = vol_spike
    df["vol_zscore_20"]          = vol_zscore_20
    df["time_in_session"]        = time_in_session
    df["session_return"]         = session_return
    df["gap_pct_intraday"]       = gap_pct_intraday
    df["price_vs_session_high"]  = price_vs_session_high
    df["price_vs_session_low"]   = price_vs_session_low
    df["hl_ratio"]               = hl_ratio
    df["body_ratio"]             = body_ratio
    df["close_vs_open"]          = close_vs_open
    df["upper_shadow"]           = upper_shadow
    df["lower_shadow"]           = lower_shadow
    df["ema_9_26_ratio"]         = ema_9_26_ratio
    df["momentum_bars"]          = momentum_bars
    df["atr_14_norm"]            = atr_14_norm

    return df


def compute_intraday_targets(
    df: pd.DataFrame,
    bar_minutes: int = 15,
) -> pd.DataFrame:
    """
    ATR-normierte Targets (Basisrate ~25-30%).
    LightGBM nutzt is_unbalance=True, sodass Predictions trotzdem um 0.5 zentriert
    bleiben und der Threshold 0.55 die top ~20% Signale selektiert.

    Schwellen:
      4-Bar  (1h):   0.5 * ATR14, begrenzt auf [0.10%, 0.40%] + TC 0.10%
      26-Bar (1Tag): 1.0 * ATR14, begrenzt auf [0.30%, 1.50%] + TC 0.10%

    Vorteil: Fokus auf "statistisch signifikante" Moves -> hoehere AUC (~0.65)
    vs. reine Richtungs-Labels (AUC ~0.52).

    Args:
        df: DataFrame mit 'close' und optionalem 'atr_14_norm'

    Returns:
        df mit 4 zusaetzlichen Target-Spalten
    """
    df = df.copy()
    closes = df["close"].values.astype(float)
    n      = len(closes)

    if bar_minutes == 15:
        h4  = 4
        h26 = 26
    else:  # 5min
        h4  = 12
        h26 = 78

    # ATR(14) als Volatilitaets-Basis
    if "atr_14_norm" in df.columns:
        atr_norm = df["atr_14_norm"].values.astype(float)
    else:
        highs = df["high"].values.astype(float) if "high" in df.columns else closes
        lows  = df["low"].values.astype(float)  if "low"  in df.columns else closes
        atr14 = _atr_series(highs, lows, closes, period=14)
        atr_norm = np.where(closes > 0, atr14 / closes, 0.002)
        atr_norm = np.where(np.isnan(atr_norm), 0.002, atr_norm)

    # Transaktionskosten: 0.10% pro Trade (0.05% * 2 Seiten)
    tc = 0.0010

    # Long-/Short-Targets
    target_4bar        = np.full(n, np.nan)
    target_26bar       = np.full(n, np.nan)
    short_target_4bar  = np.full(n, np.nan)
    short_target_26bar = np.full(n, np.nan)

    for i in range(n):
        c0 = closes[i]
        if c0 == 0:
            continue

        atr_i = float(atr_norm[i]) if not np.isnan(atr_norm[i]) else 0.002

        thresh_4  = float(np.clip(0.5 * atr_i, 0.0010, 0.0040)) + tc
        thresh_26 = float(np.clip(1.0 * atr_i, 0.0030, 0.0150)) + tc

        if i + h4 < n:
            c_fwd   = closes[i + h4]
            fwd_ret = (c_fwd - c0) / c0
            target_4bar[i]       = float(fwd_ret >  thresh_4)
            short_target_4bar[i] = float(fwd_ret < -thresh_4)

        if i + h26 < n:
            c_fwd   = closes[i + h26]
            fwd_ret = (c_fwd - c0) / c0
            target_26bar[i]       = float(fwd_ret >  thresh_26)
            short_target_26bar[i] = float(fwd_ret < -thresh_26)

    df["target_4bar"]        = target_4bar
    df["target_26bar"]       = target_26bar
    df["short_target_4bar"]  = short_target_4bar
    df["short_target_26bar"] = short_target_26bar

    return df


# ── Position Sizing ───────────────────────────────────────────────────────────

def compute_position_size(
    signal:          str,
    confidence:      float,
    regime_probs:    Dict[str, float],
    base_pct:        float = 0.25,
    symbol:          str   = "",
) -> float:
    """
    Berechnet Positionsgroesse als Anteil des Portfolios.

    Regime-Multiplikator:
      Bull:     1.0  (volle Position)
      Sideways: 0.6  (reduzierte Position)
      Bear:     0.3  (nur kleine Positionen, bevorzugt Short)
      Crash:    0.0  fuer Long, 0.5 fuer Short

    Asset-Klassen-Cap:
      Aktien: MAX_POS_PCT  (25%)
      Crypto: MAX_POS_PCT_CRYPTO (15%)

    Args:
        signal:       "LONG", "SHORT" oder "NEUTRAL"
        confidence:   Durchschnittliche Modell-Wahrscheinlichkeit (0.5-1.0)
        regime_probs: {"bull": 0.7, "bear": 0.2, "sideways": 0.1, "crash": 0.0}
        base_pct:     Maximale Position als Anteil des Portfolios (Default: 25%)
        symbol:       Ticker-Symbol fuer Asset-Klassen-Erkennung

    Returns:
        Position-Groesse als Dezimalbruch (0.0 - cap)
    """
    if signal == "NEUTRAL":
        return 0.0

    # Asset-Klassen-spezifischer Cap
    is_crypto = any(symbol.endswith(s) for s in _CRYPTO_SYMBOLS_SUFFIXES)
    cap = MAX_POS_PCT_CRYPTO if is_crypto else base_pct

    direction = "long" if signal == "LONG" else "short"

    # Erwarteter Regime-Multiplikator (gewichteter Durchschnitt der Posterior-Probs)
    multiplier = 0.0
    for regime_name, prob in regime_probs.items():
        rm = REGIME_MULTIPLIER.get(regime_name, {}).get(direction, 0.5)
        multiplier += prob * rm

    # Confidence-Skalierung: Confidence (0.5-1.0) -> (0.0-1.0)
    conf_scaled = max(0.0, min(1.0, (confidence - 0.5) * 2.0))

    size = cap * conf_scaled * multiplier
    return float(np.clip(size, 0.0, cap))


# ── Risk Management ───────────────────────────────────────────────────────────

def check_risk_constraints(
    symbol:            str,
    signal:            str,
    position_size_pct: float,
    current_positions: Dict[str, dict],
    portfolio_value:   float,
    bar_minutes:       int = 15,
) -> Tuple[bool, str]:
    """
    Prueft Risk-Constraints vor Order-Freigabe.

    Args:
        symbol:            Ticker-Symbol
        signal:            "LONG" oder "SHORT"
        position_size_pct: Gewuenschte Position als % des Portfolios
        current_positions: {symbol: {"pct": float, "side": "long"/"short",
                                     "sector": str}}
        portfolio_value:   Aktuelles Portfolio-Kapital
        bar_minutes:       Bar-Auflosung

    Returns:
        (erlaubt: bool, grund: str)
    """
    # Positionsgroesse zu klein
    if position_size_pct < 0.01:
        return False, "Position zu klein (<1%)"

    # Asset-Klassen-spezifischer Position-Cap
    is_crypto = any(symbol.endswith(s) for s in _CRYPTO_SYMBOLS_SUFFIXES)
    applicable_cap = MAX_POS_PCT_CRYPTO if is_crypto else MAX_POS_PCT
    if position_size_pct > applicable_cap:
        return False, (
            f"Position {position_size_pct:.1%} ueberschreitet "
            f"{'Crypto' if is_crypto else 'Aktien'}-Maximum {applicable_cap:.1%}"
        )

    # Gesamt-Exposure berechnen
    total_long  = sum(
        p["pct"] for p in current_positions.values() if p.get("side") == "long"
    )
    total_short = sum(
        p["pct"] for p in current_positions.values() if p.get("side") == "short"
    )

    if signal == "LONG":
        new_long = total_long + position_size_pct
        if new_long > MAX_TOTAL_EXPOSURE:
            return False, f"Gesamt-Exposure {new_long:.1%} ueberschreitet {MAX_TOTAL_EXPOSURE:.1%}"
    elif signal == "SHORT":
        new_short = total_short + position_size_pct
        if new_short > MAX_SHORT_EXPOSURE:
            return False, f"Short-Exposure {new_short:.1%} ueberschreitet {MAX_SHORT_EXPOSURE:.1%}"

    # Gesamt-Crypto-Exposure-Limit: 30%
    if is_crypto:
        current_crypto_exposure = sum(
            p["pct"] for sym, p in current_positions.items()
            if any(sym.endswith(s) for s in _CRYPTO_SYMBOLS_SUFFIXES)
        )
        new_crypto_exposure = current_crypto_exposure + position_size_pct
        if new_crypto_exposure > MAX_CRYPTO_EXPOSURE:
            return False, (
                f"Crypto-Gesamt-Exposure {new_crypto_exposure:.1%} "
                f"ueberschreitet Limit {MAX_CRYPTO_EXPOSURE:.1%}"
            )

    # Sektor-Konzentration
    sector = DEFAULT_SECTOR_MAP.get(symbol, "XLK")
    sector_count = sum(
        1 for sym, pos in current_positions.items()
        if DEFAULT_SECTOR_MAP.get(sym, "XLK") == sector
        and pos.get("side") == ("long" if signal == "LONG" else "short")
    )
    if sector_count >= MAX_SECTOR_POSITIONS:
        return False, f"Sektor {sector} hat bereits {sector_count} Positionen"

    return True, "OK"


def apply_trailing_stop(
    entry_price:  float,
    current_price: float,
    stop_price:   float,
    side:         str = "long",
) -> Tuple[float, bool]:
    """
    Berechnet neuen Trailing-Stop und ob die Position geschlossen werden soll.

    Stop-Logik (Long):
      +0%  bis +1.5%: Stop bei -3% vom Einstieg
      +1.5% bis +3%:  Stop bei Break-Even (0%)
      +3% bis +5%:    Stop bei +1.5%
      ab +5%:         Stop bei +3%

    Args:
        entry_price:   Einstiegspreis
        current_price: Aktueller Kurs
        stop_price:    Aktueller Stop-Preis
        side:          "long" oder "short"

    Returns:
        (neuer_stop: float, schliessen: bool)
    """
    if entry_price <= 0:
        return stop_price, False

    if side == "long":
        ret = (current_price - entry_price) / entry_price

        # Stop-Anpassung: Trigger bei 3.0x und 1.8x dem Stop-Loss-Niveau
        # (proportional skaliert mit STOP_LOSS_PCT, war fix 5%/3%)
        if ret >= STOP_LOSS_PCT * 1.7:        # ~3.0% Gewinn -> aggressiv trailern
            new_stop = entry_price * (1.0 + TRAILING_STEP_2)
        elif ret >= STOP_LOSS_PCT * 1.0:      # ~1.8% Gewinn -> Step-1 Trail
            new_stop = entry_price * (1.0 + TRAILING_STEP_1)
        elif ret >= BREAKEVEN_TRIGGER:
            new_stop = entry_price  # Break-Even
        else:
            new_stop = entry_price * (1.0 - STOP_LOSS_PCT)

        # Stop nur nach oben verschieben (Trailing)
        new_stop = max(new_stop, stop_price)

        # Position schliessen?
        close_now = current_price <= new_stop
        return new_stop, close_now

    else:  # short
        ret = (entry_price - current_price) / entry_price

        if ret >= STOP_LOSS_PCT * 1.7:
            new_stop = entry_price * (1.0 - TRAILING_STEP_2)
        elif ret >= STOP_LOSS_PCT * 1.0:
            new_stop = entry_price * (1.0 - TRAILING_STEP_1)
        elif ret >= BREAKEVEN_TRIGGER:
            new_stop = entry_price  # Break-Even
        else:
            new_stop = entry_price * (1.0 + STOP_LOSS_PCT)

        # Stop nur nach unten verschieben (Trailing Short)
        new_stop = min(new_stop, stop_price)

        close_now = current_price >= new_stop
        return new_stop, close_now


def is_us_trading_session(ts: pd.Timestamp) -> bool:
    """
    Gibt True zurueck wenn der Bar innerhalb der US-Hauptboersenzeit liegt.
    Basiert auf UTC-Zeitstempeln:
      US-Markt Open:  14:30 UTC (9:30 AM ET)
      US-Markt Close: 21:00 UTC (4:00 PM ET)

    Exkludiert bewusst die letzten 30 Minuten vor dem Session-Close (20:30-21:00 UTC),
    weil `is_near_session_close` ab 20:30 UTC alle Positionen schliesst.
    Signale in diesem Fenster wuerden sofort geschlossen → Zero-Duration-Trade-Bug.

    Erlaubtes Fenster: 14:00-20:30 UTC (Signalerzeugung) = 840-1230 min.
    Closing-Buffer: 20:30-21:00 UTC wird gefiltert.
    """
    total_min = ts.hour * 60 + ts.minute
    # 14:00 UTC = 840 min, 20:30 UTC = 1230 min (= is_near_session_close Grenze)
    return 840 <= total_min < 1230


def is_near_session_close(
    ts:          pd.Timestamp,
    bar_minutes: int = 15,
) -> bool:
    """
    Prueft ob der aktuelle Bar nahe am US-Marktschluss liegt (UTC-basiert).
    Aktien-Positionen werden 30min vor Close geschlossen.
    Crypto: Kein Overnight-Schutz.

    US Markt-Close: 21:00 UTC (16:00 ET)
    Buffer: 30min vor Close = ab 20:30 UTC (= 1230 Minuten)
    Zusaetzlich: Bars komplett ausserhalb der Session (< 14:00 UTC oder >= 21:00 UTC)
                 werden ebenfalls als "nahe Session-Ende" behandelt.
    """
    total_min = ts.hour * 60 + ts.minute
    # < 14:00 UTC = Pre-Market, >= 20:30 UTC = nahe Schluss oder After-Hours
    return total_min < 840 or total_min >= 1230


# ── Hauptklasse: IntradayWalkForwardModel ─────────────────────────────────────

class IntradayWalkForwardModel:
    """
    Walk-Forward LightGBM Ensemble fuer Intraday-Signal-Generierung.

    Features: bis zu 75 (50 Daily optional + 25 Intraday)
    Modelle:  4 Classifier (Long 4bar/26bar + Short 4bar/26bar)
    Signal:   2-von-2 Ensemble-Voting (beide Horizonte muessen zustimmen)

    Verwendung:
        model = IntradayWalkForwardModel()
        predictions = model.fit_predict(combined_df)
        model.save()
    """

    def __init__(
        self,
        n_train_months:  int  = 9,
        n_val_months:    int  = 2,
        test_month_size: int  = 1,
        bar_minutes:     int  = 15,
        verbose:         bool = True,
    ):
        self.n_train_months  = n_train_months
        self.n_val_months    = n_val_months
        self.test_month_size = test_month_size
        self.bar_minutes     = bar_minutes
        self.verbose         = verbose

        # Long-Modelle: {(horizon_key, fold_idx): LGBMClassifier}
        # horizon_key: "4bar", "26bar"
        self.long_models:  Dict[Tuple[str, int], object] = {}
        # Short-Modelle: {(horizon_key, fold_idx): LGBMClassifier}
        self.short_models: Dict[Tuple[str, int], object] = {}

        # Optimierte Thresholds: {fold_idx: {"long": float, "short": float}}
        self.optimal_thresholds: Dict[int, Dict[str, float]] = {}

        # Feature Importance (aggregiert)
        self.feature_importances: Dict[str, float] = {}

        # Imputer pro Fold
        self._imputers: Dict[int, SimpleImputer] = {}

        # Ausgewaehlte Features
        self._feature_cols = list(ALL_FEATURE_COLS)

        self._is_fitted = False

        # Target-Konfiguration: key -> (target_col, short_target_col)
        # Nur 2 Horizonte: 4bar (1h) und 26bar (1 Handelstag)
        # 78bar (3 Tage) wurde entfernt -- zu lang fuer echten Intraday-Ansatz
        self._horizons = [
            ("4bar",  "target_4bar",  "short_target_4bar"),
            ("26bar", "target_26bar", "short_target_26bar"),
        ]

    # ── Haupt-API ──────────────────────────────────────────────────────────────

    def fit_predict(self, feature_df: pd.DataFrame) -> pd.DataFrame:
        """
        Walk-Forward Training + Prediction auf Test-Folds.

        Args:
            feature_df: DataFrame mit ALL_FEATURE_COLS + Target-Spalten
                        + 'date', 'timestamp', 'symbol'
                        Sortiert nach Zeitstempel aufsteigend.

        Returns:
            DataFrame mit Signal-Spalten (siehe Output-Format in Docstring)
        """
        if not _LGB_OK or not _SKL_OK:
            raise ImportError("lightgbm und scikit-learn erforderlich.")

        df = feature_df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["date"]      = pd.to_datetime(df["date"])
        df["_ym"]       = df["timestamp"].dt.to_period("M")
        all_months      = sorted(df["_ym"].unique())

        n_net_train = self.n_train_months - self.n_val_months
        if n_net_train < 1:
            raise ValueError(
                f"n_train_months ({self.n_train_months}) muss > "
                f"n_val_months ({self.n_val_months}) sein."
            )

        n_folds = len(all_months) - self.n_train_months
        if n_folds < 1:
            raise ValueError(
                f"Nicht genug Monate: {len(all_months)} verfuegbar, "
                f"{self.n_train_months} benoetigt."
            )

        if self.verbose:
            _safe_print(
                f"\n  [LGBM-Intraday] Walk-Forward Training"
                f"  bar={self.bar_minutes}min  Folds={n_folds}"
            )
            _safe_print(
                f"  [LGBM-Intraday] Datensatz: {len(df)} Bars, "
                f"{len(all_months)} Monate"
            )
            _safe_print(
                f"  [LGBM-Intraday] Net-Train: {n_net_train} Mo | "
                f"Val: {self.n_val_months} Mo | Test: {self.test_month_size} Mo"
            )

        all_predictions: List[pd.DataFrame] = []
        fold_fi_raw: Dict[str, float] = {}

        # Cross-Fold Feedback: RL-Prinzip — lerne kumulativ aus allen Test-Folds.
        # Kumulativ (alle bisherigen Folds gleich gewichtet) statt nur 1 Fold zurueck:
        # GOOGL zeigt in Fold 1 schlechte WR → wird ab Fold 2 gesperrt.
        # Kein permanenter Ausschluss — wenn Ticker sich erholen (5 neue Gewinne),
        # steigt die kumulierte WR wieder ueber den Block-Threshold.
        recent_test_wr: Dict[str, float] = {}       # {symbol: kum_wr_aller_bisherigen_folds}
        _cum_wins:  Dict[str, int] = {}             # kumulative Wins
        _cum_total: Dict[str, int] = {}             # kumulative Trades
        CROSS_FOLD_BLOCK_WR = 0.45                  # Block wenn kumulative WR < 45%

        for fold_idx in range(n_folds):
            train_months = all_months[fold_idx: fold_idx + n_net_train]
            val_months   = all_months[fold_idx + n_net_train: fold_idx + self.n_train_months]
            test_months  = all_months[
                fold_idx + self.n_train_months:
                fold_idx + self.n_train_months + self.test_month_size
            ]
            if not len(test_months):
                break

            train_mask = df["_ym"].isin(train_months)
            val_mask   = df["_ym"].isin(val_months)
            test_mask  = df["_ym"].isin(test_months)

            # Feature-Spalten filtern (nur vorhandene)
            feat_cols = [c for c in self._feature_cols if c in df.columns]

            X_train_raw = df.loc[train_mask, feat_cols]
            X_val_raw   = df.loc[val_mask,   feat_cols]
            X_test_raw  = df.loc[test_mask,  feat_cols]

            n_tr = len(X_train_raw)
            n_va = len(X_val_raw)
            n_te = len(X_test_raw)

            if self.verbose:
                _safe_print(
                    f"  [LGBM-Intraday] Fold {fold_idx + 1:>2}/{n_folds}"
                    f"  Tr:{train_months[0]}-{train_months[-1]}"
                    f"  Val:{val_months[0] if val_months else '?'}"
                    f"  Tst:{test_months[0]}"
                    f"  ({n_tr}/{n_va}/{n_te})"
                )

            if n_tr < MIN_TRAIN_SAMPLES or n_te < MIN_TEST_SAMPLES or n_va < 20:
                if self.verbose:
                    _safe_print("    -> SKIP (zu wenig Daten)")
                continue

            # Imputation: fit auf Train, transform Val+Test
            # .values -> numpy-Array damit LightGBM keine Feature-Name-Warnung wirft
            imputer = SimpleImputer(strategy="median")
            X_train = imputer.fit_transform(X_train_raw.values)
            X_val   = imputer.transform(X_val_raw.values)
            X_test  = imputer.transform(X_test_raw.values)
            self._imputers[fold_idx] = imputer

            fold_preds: Dict[str, np.ndarray] = {
                "date":      df.loc[test_mask, "date"].values,
                "timestamp": df.loc[test_mask, "timestamp"].values,
                "symbol":    df.loc[test_mask, "symbol"].values,
            }

            horizon_val_aucs: Dict[str, float] = {}

            # ── Long-Modelle trainieren ────────────────────────────────────────
            long_val_probs: Dict[str, np.ndarray] = {}

            for h_key, target_col, _ in self._horizons:
                if target_col not in df.columns:
                    fold_preds[f"prob_{h_key}"] = np.full(n_te, 0.5)
                    horizon_val_aucs[f"long_{h_key}"] = 0.5
                    long_val_probs[h_key] = np.full(n_va, 0.5)
                    continue

                y_train = df.loc[train_mask, target_col]
                y_val   = df.loc[val_mask,   target_col]
                valid_tr = y_train.notna()
                valid_va = y_val.notna()

                if valid_tr.sum() < MIN_TRAIN_SAMPLES:
                    fold_preds[f"prob_{h_key}"] = np.full(n_te, 0.5)
                    horizon_val_aucs[f"long_{h_key}"] = 0.5
                    long_val_probs[h_key] = np.full(n_va, 0.5)
                    continue

                X_tr_h = X_train[valid_tr.values]
                y_tr_h = y_train[valid_tr].values.astype(int)

                if y_tr_h.sum() < 10 or (len(y_tr_h) - y_tr_h.sum()) < 10:
                    fold_preds[f"prob_{h_key}"] = np.full(n_te, 0.5)
                    horizon_val_aucs[f"long_{h_key}"] = 0.5
                    long_val_probs[h_key] = np.full(n_va, 0.5)
                    continue

                X_va_h = X_val[valid_va.values]
                y_va_h = y_val[valid_va].values.astype(int) if valid_va.sum() >= 5 else None

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = lgb.LGBMClassifier(**LGBM_INTRADAY_PARAMS)
                    if (y_va_h is not None
                            and len(y_va_h) >= 5
                            and y_va_h.sum() >= 2
                            and (len(y_va_h) - y_va_h.sum()) >= 2):
                        model.fit(
                            X_tr_h, y_tr_h,
                            eval_set=[(X_va_h, y_va_h)],
                            callbacks=[
                                lgb.early_stopping(50, verbose=False),
                                lgb.log_evaluation(period=-1),
                            ],
                        )
                    else:
                        model.fit(X_tr_h, y_tr_h)

                fold_preds[f"prob_{h_key}"] = model.predict_proba(X_test)[:, 1]

                # Val-AUC
                val_auc = 0.5
                if valid_va.sum() >= 10:
                    try:
                        p_va = model.predict_proba(X_va_h)[:, 1]
                        if y_va_h.sum() >= 2 and (len(y_va_h) - y_va_h.sum()) >= 2:
                            val_auc = float(roc_auc_score(y_va_h, p_va))
                    except Exception:
                        pass
                horizon_val_aucs[f"long_{h_key}"] = max(val_auc, 0.5)

                # Val-Probs fuer Threshold-Optimierung
                p_va_full = np.full(n_va, 0.5)
                if valid_va.sum() >= 5:
                    p_va_full[valid_va.values] = model.predict_proba(X_va_h)[:, 1]
                long_val_probs[h_key] = p_va_full

                # Feature Importance
                fi = dict(zip(feat_cols, model.feature_importances_))
                for fname, fval in fi.items():
                    fold_fi_raw[fname] = fold_fi_raw.get(fname, 0) + fval

                self.long_models[(h_key, fold_idx)] = model

            # ── Short-Modelle trainieren ───────────────────────────────────────
            short_val_probs: Dict[str, np.ndarray] = {}

            for h_key, _, short_target_col in self._horizons:
                if short_target_col not in df.columns:
                    fold_preds[f"short_prob_{h_key}"] = np.full(n_te, 0.5)
                    horizon_val_aucs[f"short_{h_key}"] = 0.5
                    short_val_probs[h_key] = np.full(n_va, 0.5)
                    continue

                y_train = df.loc[train_mask, short_target_col]
                y_val   = df.loc[val_mask,   short_target_col]
                valid_tr = y_train.notna()
                valid_va = y_val.notna()

                if valid_tr.sum() < MIN_TRAIN_SAMPLES:
                    fold_preds[f"short_prob_{h_key}"] = np.full(n_te, 0.5)
                    horizon_val_aucs[f"short_{h_key}"] = 0.5
                    short_val_probs[h_key] = np.full(n_va, 0.5)
                    continue

                X_tr_h = X_train[valid_tr.values]
                y_tr_h = y_train[valid_tr].values.astype(int)

                if y_tr_h.sum() < 10 or (len(y_tr_h) - y_tr_h.sum()) < 10:
                    fold_preds[f"short_prob_{h_key}"] = np.full(n_te, 0.5)
                    horizon_val_aucs[f"short_{h_key}"] = 0.5
                    short_val_probs[h_key] = np.full(n_va, 0.5)
                    continue

                X_va_h = X_val[valid_va.values]
                y_va_h = y_val[valid_va].values.astype(int) if valid_va.sum() >= 5 else None

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = lgb.LGBMClassifier(**LGBM_INTRADAY_PARAMS)
                    if (y_va_h is not None
                            and len(y_va_h) >= 5
                            and y_va_h.sum() >= 2
                            and (len(y_va_h) - y_va_h.sum()) >= 2):
                        model.fit(
                            X_tr_h, y_tr_h,
                            eval_set=[(X_va_h, y_va_h)],
                            callbacks=[
                                lgb.early_stopping(50, verbose=False),
                                lgb.log_evaluation(period=-1),
                            ],
                        )
                    else:
                        model.fit(X_tr_h, y_tr_h)

                fold_preds[f"short_prob_{h_key}"] = model.predict_proba(X_test)[:, 1]

                val_auc = 0.5
                if valid_va.sum() >= 10:
                    try:
                        p_va = model.predict_proba(X_va_h)[:, 1]
                        if y_va_h.sum() >= 2 and (len(y_va_h) - y_va_h.sum()) >= 2:
                            val_auc = float(roc_auc_score(y_va_h, p_va))
                    except Exception:
                        pass
                horizon_val_aucs[f"short_{h_key}"] = max(val_auc, 0.5)

                p_va_full = np.full(n_va, 0.5)
                if valid_va.sum() >= 5:
                    p_va_full[valid_va.values] = model.predict_proba(X_va_h)[:, 1]
                short_val_probs[h_key] = p_va_full

                self.short_models[(h_key, fold_idx)] = model

            # ── Threshold-Optimierung auf Val-Set ─────────────────────────────
            # Long-Threshold: Val-Set Ensemble-Score vs. 26bar-Target
            # Gewichtetes Ensemble auf Val-Set (4bar=70%, 26bar=30%)
            _w_thr = {"4bar": 0.70, "26bar": 0.30}
            long_ens_val  = sum(
                _w_thr.get(h, 0.5) * long_val_probs.get(h, np.full(n_va, 0.5))
                for h, _, _ in self._horizons
            )
            short_ens_val = sum(
                _w_thr.get(h, 0.5) * short_val_probs.get(h, np.full(n_va, 0.5))
                for h, _, _ in self._horizons
            )

            # Threshold-Optimierung auf 4bar-Target (starkerer Classifier)
            y_4bar_val  = df.loc[val_mask, "target_4bar"].values  if "target_4bar"  in df.columns else np.full(n_va, np.nan)
            valid_y4    = ~np.isnan(y_4bar_val)
            if valid_y4.sum() >= 20:
                long_thr = self._optimize_threshold(
                    y_4bar_val[valid_y4].astype(int),
                    long_ens_val[valid_y4],
                )
            else:
                long_thr = THRESHOLD_FLOOR

            y_s4_val  = df.loc[val_mask, "short_target_4bar"].values if "short_target_4bar" in df.columns else np.full(n_va, np.nan)
            valid_ys4 = ~np.isnan(y_s4_val)
            if valid_ys4.sum() >= 20:
                short_thr = self._optimize_threshold(
                    y_s4_val[valid_ys4].astype(int),
                    short_ens_val[valid_ys4],
                )
            else:
                short_thr = THRESHOLD_FLOOR

            self.optimal_thresholds[fold_idx] = {"long": long_thr, "short": short_thr}

            # ── Per-Ticker Val-Set Precision Filter ───────────────────────────
            # Berechnet fuer jeden Ticker die Precision (WR) auf dem Val-Set.
            # Ticker mit < MIN_TICKER_PRECISION werden im Test-Set komplett
            # neutralisiert -- verhindert, dass INTC/GOOGL-Typ-Ticker das gesamte
            # Portfolio mit 30-38% WR destabilisieren.
            # Val-Precision wird am echten Trading-Threshold (long_thr) gemessen.
            # 0.55 = deutlich ueber Break-Even — stellt sicher, dass nur Ticker traden,
            # die auf dem Val-Set klar demonstriert haben dass sie profitabel sind.
            # Kein permanenter Ausschluss (EXCLUDED_TICKERS = set()), aber per-Fold-Gate:
            # Cross-Fold-Feedback uebernimmt die Qualitaetskontrolle.
            # Val-Filter nur als letztes Gate fuer klar ungeeignete Tickers (< 45%).
            MIN_TICKER_PRECISION = 0.45
            filter_thr = long_thr

            val_symbols_arr = df.loc[val_mask, "symbol"].values
            per_ticker_val_prec: Dict[str, float] = {}
            if valid_y4.sum() >= 10:
                for t_sym in np.unique(val_symbols_arr):
                    t_m = val_symbols_arr == t_sym
                    t_ens = long_ens_val[t_m]
                    t_y   = y_4bar_val[t_m]
                    t_valid = ~np.isnan(t_y)
                    if t_valid.sum() < 5:
                        per_ticker_val_prec[t_sym] = 0.50   # Nicht genug Val-Daten: neutral
                        continue
                    t_sigs = t_ens[t_valid] >= filter_thr
                    if t_sigs.sum() < 5:
                        # Zu wenig Signale bei aktuellem Threshold -> neutral
                        per_ticker_val_prec[t_sym] = 0.50
                        continue
                    per_ticker_val_prec[t_sym] = float(t_y[t_valid][t_sigs].mean())

            # ── Ensemble-Signal berechnen (2-von-3 Voting) ────────────────────
            long_probs_test  = [
                fold_preds.get(f"prob_{h}", np.full(n_te, 0.5))
                for h, _, _ in self._horizons
            ]
            short_probs_test = [
                fold_preds.get(f"short_prob_{h}", np.full(n_te, 0.5))
                for h, _, _ in self._horizons
            ]

            # ── Gewichtetes Ensemble: 4bar (70%) + 26bar (30%) ────────────────
            # Begruendung: 4bar hat konsistent hoehere AUC (~0.67) als 26bar (~0.57).
            # Striktes 2-von-2 Voting wuerde durch den schwachen 26bar-Classifier
            # fast alle validen 4bar-Signale herausfiltern.
            # => Wahrscheinlichkeits-Durchschnitt mit AUC-proportionalen Gewichten.
            _w = {"4bar": 0.70, "26bar": 0.30}

            long_ens  = np.zeros(n_te)
            short_ens = np.zeros(n_te)
            for h, _, _ in self._horizons:
                w = _w.get(h, 0.5)
                lp = fold_preds.get(f"prob_{h}",       np.full(n_te, 0.5))
                sp = fold_preds.get(f"short_prob_{h}", np.full(n_te, 0.5))
                long_ens  += w * lp
                short_ens += w * sp

            long_votes_arr  = (long_ens  > long_thr ).astype(int)
            short_votes_arr = (short_ens > short_thr).astype(int)

            signals    = np.where(
                long_ens > long_thr,
                np.where(long_ens >= short_ens, "LONG", "SHORT"),
                np.where(short_ens > short_thr, "SHORT", "NEUTRAL"),
            )

            # Crypto-spezifischer Threshold-Filter:
            # Session-Features (time_in_session, gap_pct_intraday, price_vs_session_high)
            # sind fuer 24/7-Crypto bedeutungslos -> niedrigere Signalqualitaet.
            # THRESHOLD_FLOOR_CRYPTO (0.65) filtert die schwachen Crypto-Signale raus.
            symbols_te = fold_preds["symbol"]   # frühzeitig definieren (wird unten nochmal referenziert)
            crypto_mask = np.array([
                any(str(s).endswith(suf) for suf in _CRYPTO_SYMBOLS_SUFFIXES)
                for s in symbols_te
            ])
            if crypto_mask.any():
                crypto_long_below  = crypto_mask & (signals == "LONG")  & (long_ens  < THRESHOLD_FLOOR_CRYPTO)
                crypto_short_below = crypto_mask & (signals == "SHORT") & (short_ens < THRESHOLD_FLOOR_CRYPTO)
                signals = signals.copy()
                signals[crypto_long_below | crypto_short_below] = "NEUTRAL"

            # Hard-Exclude: strukturelle Verlierer werden nie getraded
            if EXCLUDED_TICKERS:
                excl_mask = np.array([str(s) in EXCLUDED_TICKERS for s in symbols_te])
                if excl_mask.any():
                    signals = signals.copy()
                    signals[excl_mask] = "NEUTRAL"

            # Per-Ticker Val-Precision Filter
            # Ticker mit schlechter Val-Set Precision werden nicht getraded.
            if per_ticker_val_prec:
                low_prec_mask = np.array([
                    per_ticker_val_prec.get(str(s), 0.5) < MIN_TICKER_PRECISION
                    for s in symbols_te
                ])
                if low_prec_mask.any():
                    signals = signals if isinstance(signals, np.ndarray) else np.array(signals)
                    signals = signals.copy()
                    signals[low_prec_mask] = "NEUTRAL"
                    if self.verbose:
                        suppressed = {
                            str(s): round(per_ticker_val_prec.get(str(s), 0), 3)
                            for s in np.unique(symbols_te[low_prec_mask])
                        }
                        _safe_print(f"    Ticker suppressed (low val prec): {suppressed}")

            # Cross-Fold Feedback: Ticker sperren die im letzten Test-Fold < 40% WR hatten.
            # Setzt RL-Prinzip um: nicht welche Ticker, sondern wann nicht traden.
            if recent_test_wr:
                rolling_block = np.array([
                    recent_test_wr.get(str(s), 1.0) < CROSS_FOLD_BLOCK_WR
                    for s in symbols_te
                ])
                if rolling_block.any():
                    signals = signals.copy()
                    signals[rolling_block] = "NEUTRAL"
                    if self.verbose:
                        blocked = {
                            str(s): round(recent_test_wr[s], 3)
                            for s in np.unique(symbols_te[rolling_block])
                            if str(s) in recent_test_wr
                        }
                        _safe_print(f"    Cross-Fold Block (prev WR < {CROSS_FOLD_BLOCK_WR:.0%}): {blocked}")

            confidence = np.where(
                signals == "LONG",  long_ens,
                np.where(signals == "SHORT", short_ens, 0.0),
            )

            # Regime aus Daily-Features (regime_bull_prob etc.)
            regime_labels = _extract_dominant_regime(df.loc[test_mask])

            # Regime-Probs als Dict
            regime_probs_arr = _extract_regime_probs(df.loc[test_mask])

            # Position Sizing (asset-class-aware)
            symbols_te = fold_preds["symbol"]
            pos_sizes = np.array([
                compute_position_size(
                    signal=signals[i],
                    confidence=float(confidence[i]),
                    regime_probs=regime_probs_arr[i],
                    symbol=str(symbols_te[i]),
                )
                for i in range(n_te)
            ])

            fold_preds["signal"]          = signals
            fold_preds["confidence"]      = confidence
            fold_preds["long_votes"]      = long_votes_arr.astype(int)
            fold_preds["short_votes"]     = short_votes_arr.astype(int)
            fold_preds["position_size_pct"] = pos_sizes
            fold_preds["regime"]          = regime_labels
            fold_preds["fold_idx"]        = np.full(n_te, fold_idx, dtype=int)

            all_predictions.append(pd.DataFrame(fold_preds))

            # Cross-Fold Feedback aktualisieren: WR aus diesem Test-Fold fuer den naechsten.
            # LONG-Treffer: target_4bar == 1 (Preis stieg um Ziel in 4 Bars).
            # SHORT-Treffer: short_target_4bar == 1 (Preis fiel um Ziel in 4 Bars).
            sigs_arr = np.array(fold_preds["signal"])
            syms_arr = np.array(fold_preds["symbol"])
            y4_long  = df.loc[test_mask, "target_4bar"].values        if "target_4bar"        in df.columns else None
            y4_short = df.loc[test_mask, "short_target_4bar"].values  if "short_target_4bar"  in df.columns else None
            for sym_u in np.unique(syms_arr):
                m = syms_arr == sym_u
                long_m  = m & (sigs_arr == "LONG")
                short_m = m & (sigs_arr == "SHORT")
                wins = total = 0
                if y4_long  is not None and long_m.any():
                    y_sub = y4_long[long_m];  valid = ~np.isnan(y_sub)
                    wins  += int(y_sub[valid].sum()); total += int(valid.sum())
                    if self.verbose and str(sym_u) in ("GOOGL", "META"):
                        _safe_print(f"    [DBG] {sym_u} LONG signals={long_m.sum()} valid_targets={valid.sum()} wins={int(y_sub[valid].sum())}")
                if y4_short is not None and short_m.any():
                    y_sub = y4_short[short_m]; valid = ~np.isnan(y_sub)
                    wins  += int(y_sub[valid].sum()); total += int(valid.sum())
                    if self.verbose and str(sym_u) in ("GOOGL", "META"):
                        _safe_print(f"    [DBG] {sym_u} SHORT signals={short_m.sum()} valid_targets={valid.sum()} wins={int(y_sub[valid].sum())}")
                if total > 0:
                    sym_key = str(sym_u)
                    _cum_wins[sym_key]  = _cum_wins.get(sym_key, 0)  + wins
                    _cum_total[sym_key] = _cum_total.get(sym_key, 0) + total
            # Kumulierte WR über alle bisherigen Test-Folds (mindestens 3 Trades)
            recent_test_wr = {
                sym: _cum_wins[sym] / _cum_total[sym]
                for sym in _cum_total
                if _cum_total[sym] >= 3
            }

            if self.verbose:
                auc_items = sorted(horizon_val_aucs.items())
                auc_str = " | ".join(f"{k}:{v:.3f}" for k, v in auc_items)
                n_long    = int((signals == "LONG").sum())
                n_short   = int((signals == "SHORT").sum())
                _safe_print(
                    f"    ValAUC: {auc_str}"
                    f"  long_thr={long_thr:.2f}  short_thr={short_thr:.2f}"
                    f"  Signale: {n_long}L / {n_short}S / "
                    f"{n_te - n_long - n_short}N"
                )

        if not all_predictions:
            if self.verbose:
                _safe_print("  [LGBM-Intraday] WARN: Keine Predictions generiert.")
            return self._empty_result()

        result = pd.concat(all_predictions, ignore_index=True)
        self._is_fitted = True

        # Feature Importance aggregieren
        total_fi = sum(fold_fi_raw.values())
        if total_fi > 0:
            self.feature_importances = {
                k: v / total_fi for k, v in
                sorted(fold_fi_raw.items(), key=lambda x: -x[1])
            }

        if self.verbose:
            self._log_feature_importance()
            self._log_threshold_summary()

        return result

    # ── Signal fuer einen einzelnen Bar (Live-Prediction) ─────────────────────

    def predict_bar(
        self,
        features: pd.Series,
        fold_idx: int = -1,
    ) -> Dict:
        """
        Generiert Signal fuer einen einzelnen Intraday-Bar.

        Args:
            features: pd.Series mit ALL_FEATURE_COLS
            fold_idx: Welcher Fold verwendet werden soll (-1 = letzter)

        Returns:
            dict mit signal, confidence, long_votes, short_votes,
                  prob_4bar, prob_26bar, prob_78bar,
                  short_prob_4bar, short_prob_26bar, short_prob_78bar,
                  position_size_pct, regime
        """
        if not self._is_fitted:
            return self._neutral_prediction()

        # Letzter Fold
        if fold_idx == -1:
            fold_idx = max(self.optimal_thresholds.keys(), default=0)

        imputer   = self._imputers.get(fold_idx)
        feat_cols = [c for c in self._feature_cols if c in features.index]
        X = features[feat_cols].values.reshape(1, -1).astype(float)

        if imputer is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                X = imputer.transform(X)

        thresholds = self.optimal_thresholds.get(fold_idx, {"long": THRESHOLD_FLOOR, "short": THRESHOLD_FLOOR})
        long_thr   = thresholds["long"]
        short_thr  = thresholds["short"]

        # Long-Probs
        long_probs: Dict[str, float] = {}
        for h_key, _, _ in self._horizons:
            model = self.long_models.get((h_key, fold_idx))
            long_probs[h_key] = (
                float(model.predict_proba(X)[0, 1]) if model is not None else 0.5
            )

        # Short-Probs
        short_probs: Dict[str, float] = {}
        for h_key, _, _ in self._horizons:
            model = self.short_models.get((h_key, fold_idx))
            short_probs[h_key] = (
                float(model.predict_proba(X)[0, 1]) if model is not None else 0.5
            )

        # Gewichtetes Ensemble (gleiche Logik wie fit_predict)
        _w = {"4bar": 0.70, "26bar": 0.30}
        long_ens  = sum(_w.get(h, 0.5) * p for h, p in long_probs.items())
        short_ens = sum(_w.get(h, 0.5) * p for h, p in short_probs.items())

        long_votes  = int(long_ens  > long_thr)
        short_votes = int(short_ens > short_thr)

        # Symbol fuer Asset-Klassen-Erkennung (muss vor Crypto-Check stehen)
        sym_for_sizing = str(features.get("symbol", "")) if hasattr(features, "get") else ""

        # Hard-Exclude: strukturelle Verlierer nie traden
        if sym_for_sizing in EXCLUDED_TICKERS:
            return {"signal": "NEUTRAL", "confidence": 0.0, "long_prob": float(long_ens),
                    "short_prob": float(short_ens), "excluded": True}

        # Effektiver Threshold: Crypto braucht hoehere Konfidenz
        is_crypto_sym = any(sym_for_sizing.endswith(s) for s in _CRYPTO_SYMBOLS_SUFFIXES)
        effective_long_thr  = max(long_thr,  THRESHOLD_FLOOR_CRYPTO) if is_crypto_sym else long_thr
        effective_short_thr = max(short_thr, THRESHOLD_FLOOR_CRYPTO) if is_crypto_sym else short_thr

        if long_ens > effective_long_thr and long_ens >= short_ens:
            signal     = "LONG"
            confidence = float(long_ens)
        elif short_ens > effective_short_thr:
            signal     = "SHORT"
            confidence = float(short_ens)
        else:
            signal     = "NEUTRAL"
            confidence = 0.0

        # Regime aus Features
        regime_probs = {}
        for key in ["regime_bull_prob", "regime_bear_prob",
                    "regime_sideways_prob", "regime_crash_prob"]:
            rname = key.replace("regime_", "").replace("_prob", "")
            regime_probs[rname] = float(features.get(key, 0.25))

        pos_size = compute_position_size(signal, confidence, regime_probs, symbol=sym_for_sizing)
        regime   = max(regime_probs, key=regime_probs.get)

        return {
            "signal":            signal,
            "confidence":        confidence,
            "long_votes":        long_votes,
            "short_votes":       short_votes,
            "prob_4bar":         long_probs.get("4bar",  0.5),
            "prob_26bar":        long_probs.get("26bar", 0.5),
            "prob_78bar":        long_probs.get("78bar", 0.5),
            "short_prob_4bar":   short_probs.get("4bar",  0.5),
            "short_prob_26bar":  short_probs.get("26bar", 0.5),
            "short_prob_78bar":  short_probs.get("78bar", 0.5),
            "position_size_pct": pos_size,
            "regime":            regime,
        }

    # ── Threshold-Optimierung ─────────────────────────────────────────────────

    @staticmethod
    def _optimize_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
        """
        Scannt Thresholds 0.54 bis 0.80, waehlt den mit maximaler Precision (Win Rate).
        Mindestens 8 Signale erforderlich (Robustheit auf kleinen Val-Sets).

        Precision = Wins / Signals ~ Win Rate des Classifiers.
        Direktes Optimierungsziel: WR > 40%.

        Floor: THRESHOLD_FLOOR, Ceiling: THRESHOLD_CEILING.
        """
        best_thresh    = THRESHOLD_FLOOR
        best_precision = 0.0

        for t in np.arange(0.54, 0.82, 0.02):
            mask  = scores >= t
            n_sig = int(mask.sum())
            if n_sig < 12:   # Mindestens 12 Signale: sichert >= 10 Trades/Monat
                break
            wins      = int(y_true[mask].sum())
            precision = wins / n_sig
            if precision > best_precision:
                best_precision = precision
                best_thresh    = t

        return float(np.clip(best_thresh, THRESHOLD_FLOOR, THRESHOLD_CEILING))

    # ── Persistenz ────────────────────────────────────────────────────────────

    def save(self, path: str = "models/intraday_signal_model.pkl") -> None:
        """Speichert alle Modelle, Thresholds und Meta-Daten."""
        p = Path(path)
        p.parent.mkdir(exist_ok=True)
        state = {
            "long_models":          self.long_models,
            "short_models":         self.short_models,
            "optimal_thresholds":   self.optimal_thresholds,
            "feature_importances":  self.feature_importances,
            "_imputers":            self._imputers,
            "_is_fitted":           self._is_fitted,
            "_feature_cols":        self._feature_cols,
            "n_train_months":       self.n_train_months,
            "n_val_months":         self.n_val_months,
            "bar_minutes":          self.bar_minutes,
        }
        with open(p, "wb") as f:
            pickle.dump(state, f)
        if self.verbose:
            _safe_print(f"  [LGBM-Intraday] Modell gespeichert: {p}")

    def load(self, path: str = "models/intraday_signal_model.pkl") -> bool:
        """Laedt gespeicherte Modelle. Gibt True zurueck wenn erfolgreich."""
        p = Path(path)
        if not p.exists():
            return False
        with open(p, "rb") as f:
            state = pickle.load(f)
        for k, v in state.items():
            setattr(self, k, v)
        if self.verbose:
            _safe_print(f"  [LGBM-Intraday] Modell geladen: {p}")
        return True

    # ── Interne Hilfsmethoden ─────────────────────────────────────────────────

    def _empty_result(self) -> pd.DataFrame:
        cols = [
            "date", "timestamp", "symbol", "signal", "confidence",
            "long_votes", "short_votes",
            "prob_4bar", "prob_26bar", "prob_78bar",
            "short_prob_4bar", "short_prob_26bar", "short_prob_78bar",
            "position_size_pct", "regime", "fold_idx",
        ]
        return pd.DataFrame(columns=cols)

    def _neutral_prediction(self) -> Dict:
        return {
            "signal": "NEUTRAL", "confidence": 0.0,
            "long_votes": 0, "short_votes": 0,
            "prob_4bar": 0.5, "prob_26bar": 0.5, "prob_78bar": 0.5,
            "short_prob_4bar": 0.5, "short_prob_26bar": 0.5, "short_prob_78bar": 0.5,
            "position_size_pct": 0.0, "regime": "sideways",
        }

    def _log_feature_importance(self) -> None:
        if not self.feature_importances:
            return
        fi_path = MODEL_DIR / "intraday_feature_importance.json"
        with open(fi_path, "w", encoding="utf-8") as f:
            json.dump(self.feature_importances, f, indent=2)
        _safe_print("\n  [LGBM-Intraday] Top-10 Feature Importance:")
        for i, (feat, imp) in enumerate(
            sorted(self.feature_importances.items(), key=lambda x: -x[1])[:10], 1
        ):
            bar = "#" * int(imp * 40)
            _safe_print(f"       {i:>2}. {feat:<30} {imp:5.1%}  {bar}")
        _safe_print("")

    def _log_threshold_summary(self) -> None:
        if not self.optimal_thresholds:
            return
        long_thrs  = [v["long"]  for v in self.optimal_thresholds.values()]
        short_thrs = [v["short"] for v in self.optimal_thresholds.values()]
        _safe_print(
            f"\n  [LGBM-Intraday] Thresholds ({len(long_thrs)} Folds):"
            f"  Long: {min(long_thrs):.2f}-{max(long_thrs):.2f}"
            f" (Avg {np.mean(long_thrs):.2f})"
            f"  |  Short: {min(short_thrs):.2f}-{max(short_thrs):.2f}"
            f" (Avg {np.mean(short_thrs):.2f})"
        )
        th_json = MODEL_DIR / "intraday_optimal_thresholds.json"
        with open(th_json, "w", encoding="utf-8") as f:
            json.dump(
                {str(k): v for k, v in self.optimal_thresholds.items()},
                f, indent=2,
            )


# ── Hilfsfunktionen ───────────────────────────────────────────────────────────

def _extract_dominant_regime(df: pd.DataFrame) -> np.ndarray:
    """Ermittelt das dominante Regime pro Row aus den HMM-Posterior-Spalten."""
    regime_cols = {
        "bull":     "regime_bull_prob",
        "bear":     "regime_bear_prob",
        "sideways": "regime_sideways_prob",
        "crash":    "regime_crash_prob",
    }
    available = {k: v for k, v in regime_cols.items() if v in df.columns}
    if not available:
        return np.full(len(df), "sideways", dtype=object)

    probs_df = pd.DataFrame(
        {name: df[col].fillna(0.25) for name, col in available.items()}
    )
    return probs_df.idxmax(axis=1).values.astype(str)


def _extract_regime_probs(df: pd.DataFrame) -> List[Dict[str, float]]:
    """Extrahiert Regime-Wahrscheinlichkeits-Dicts pro Row."""
    regime_cols = {
        "bull":     "regime_bull_prob",
        "bear":     "regime_bear_prob",
        "sideways": "regime_sideways_prob",
        "crash":    "regime_crash_prob",
    }
    n = len(df)
    result = []
    for i in range(n):
        probs: Dict[str, float] = {}
        for name, col in regime_cols.items():
            probs[name] = float(df[col].iloc[i]) if col in df.columns else 0.25
        # Normieren falls noetig
        total = sum(probs.values())
        if total > 0:
            probs = {k: v / total for k, v in probs.items()}
        else:
            probs = {"bull": 0.25, "bear": 0.25, "sideways": 0.25, "crash": 0.25}
        result.append(probs)
    return result


def load_and_prepare_data(
    tickers:     List[str],
    start:       str,
    end:         str,
    bar_minutes: int = 15,
) -> pd.DataFrame:
    """
    Laedt Intraday-Bars + Daily-Features und kombiniert sie zu einem
    Feature-DataFrame mit 60 Spalten.

    Workflow:
      1. Daily-Bars laden (via backtest_ml.load_all_bars)
      2. Daily-Features berechnen (via backtest_ml.build_features)
      3. Intraday-Bars laden (via IntradayDataLoader)
      4. Intraday-Features berechnen (compute_intraday_features)
      5. Targets berechnen (compute_intraday_targets)
      6. Daily-Features per Forward-Fill an jeden Intraday-Bar anhaengen
      7. Kombinieren + sortieren

    Args:
        tickers:     Liste der zu ladenden Symbole
        start:       Start-Datum 'YYYY-MM-DD'
        end:         End-Datum 'YYYY-MM-DD'
        bar_minutes: 5 oder 15

    Returns:
        Combined DataFrame mit allen Features + Targets + date + timestamp + symbol
    """
    import os
    _safe_print(f"\n[LGBM-Intraday] Lade Daten fuer {tickers}  ({start} - {end})")

    # ── Daily-Features einmalig fuer alle Ticker vorladen ─────────────────────
    # daily_feats_all: {ticker: DataFrame mit FEATURE_COLS, Index=date}
    daily_feats_all: Optional[Dict[str, pd.DataFrame]] = None

    if _BACKTEST_OK and FEATURE_COLS:
        polygon_key = os.getenv("POLYGON_API_KEY", "")
        if not polygon_key:
            _safe_print("  WARN: POLYGON_API_KEY nicht gesetzt -- Daily-Features deaktiviert")
            _safe_print("        Setze POLYGON_API_KEY fuer 50 zusaetzliche Features (RSI, MACD, Regime...)")
        else:
            try:
                _safe_print(f"  Lade Daily-Features via Polygon fuer {tickers} ...")
                ticker_bars, market_bars = load_all_bars(
                    tickers, start, end, polygon_key, verbose=False
                )
                if ticker_bars:
                    feat_df = build_features(ticker_bars, market_bars, verbose=False)
                    if feat_df is not None and not feat_df.empty:
                        feat_df["date"] = pd.to_datetime(feat_df["date"])
                        daily_feats_all = {}
                        for sym in tickers:
                            sym_df = feat_df[feat_df["symbol"] == sym].copy()
                            if not sym_df.empty:
                                sym_daily = sym_df[
                                    ["date"] + [c for c in FEATURE_COLS if c in sym_df.columns]
                                ].drop_duplicates("date").set_index("date")
                                daily_feats_all[sym] = sym_daily
                        n_loaded = len(daily_feats_all)
                        _safe_print(f"  Daily-Features geladen: {n_loaded}/{len(tickers)} Ticker")
            except Exception as e:
                _safe_print(f"  WARN: Daily-Features fehlgeschlagen: {e}")

    combined_frames: List[pd.DataFrame] = []

    for ticker in tickers:
        _safe_print(f"  -> {ticker}...")

        # ── 1. Intraday-Bars laden ─────────────────────────────────────────
        intraday_df = pd.DataFrame()
        if _INTRADAY_OK:
            loader = IntradayDataLoader()
            asset_class = loader._guess_asset_class(ticker)
            if asset_class == 3:   # Crypto -> 15min via Alpaca/yfinance
                bars = loader.load_crypto_bars([ticker], start, end)
            elif asset_class == 1:  # Futures -> 5min via Polygon/Alpaca/yfinance
                bars = loader.load_futures_bars([ticker], start, end)
            else:                   # Aktien -> 5min/15min via Alpaca/yfinance
                bars = loader.load_stock_bars([ticker], start, end)
            intraday_df = bars.get(ticker, pd.DataFrame())

        if intraday_df.empty:
            _safe_print(f"    WARN: Keine Intraday-Daten fuer {ticker} -- uebersprungen")
            continue

        # DatetimeIndex sicherstellen
        if not isinstance(intraday_df.index, pd.DatetimeIndex):
            intraday_df.index = pd.to_datetime(intraday_df.index)
        intraday_df = intraday_df.sort_index()
        intraday_df.index.name = "timestamp"

        # Session-Filter: Aktien nur waehrend US-Trading-Hours (14:00-21:30 UTC)
        # Crypto (endet auf -USD) handelt 24/7, kein Filter
        is_crypto_ticker = any(ticker.endswith(s) for s in _CRYPTO_SYMBOLS_SUFFIXES)
        if not is_crypto_ticker:
            n_before = len(intraday_df)
            session_mask = intraday_df.index.map(is_us_trading_session)
            intraday_df  = intraday_df[session_mask]
            n_after = len(intraday_df)
            if n_before != n_after:
                _safe_print(
                    f"    Session-Filter: {n_before} → {n_after} Bars "
                    f"(entfernt: {n_before - n_after} After/Pre-Market Bars)"
                )

        if intraday_df.empty:
            _safe_print(f"    WARN: Nach Session-Filter keine Bars mehr fuer {ticker}")
            continue

        _safe_print(f"    Intraday: {len(intraday_df)} Bars")

        # ── 2. Intraday-Features berechnen ────────────────────────────────
        intraday_df = compute_intraday_features(intraday_df, bar_minutes=bar_minutes)

        # ── 3. Targets berechnen ──────────────────────────────────────────
        intraday_df = compute_intraday_targets(intraday_df, bar_minutes=bar_minutes)

        # Datum-Spalte
        intraday_df["date"]      = intraday_df.index.normalize()
        intraday_df["timestamp"] = intraday_df.index
        intraday_df["symbol"]    = ticker

        # ── 4. Daily-Features -- werden einmalig ausserhalb der Ticker-Schleife geladen
        #      (daily_feats_all wird vor der Schleife befuellt, hier nur Lookup)
        daily_feats: Optional[pd.DataFrame] = None
        if daily_feats_all is not None and ticker in daily_feats_all:
            daily_feats = daily_feats_all[ticker]

        # ── 5. Daily-Features per Forward-Fill an Intraday-Bars anhaengen ─
        if daily_feats is not None and not daily_feats.empty:
            # Merge ueber normalisiertes Datum: jeder Intraday-Bar bekommt die
            # Daily-Features des VORTAGES (nicht des gleichen Tages).
            #
            # WICHTIG: Historical daily_feats enthaelt den same-day-Close (z.B.
            # ret_1d = close_Apr14 / close_Apr13 - 1 fuer Apr14-Bars). In Live-Inference
            # ist nur der Morning-Cache verfuegbar, der beim Start geladen wird und
            # den Vortages-Close enthaelt. Ohne BDay(1)-Shift wuerde Training mit
            # Lookahead-Daten arbeiten (ret_1d, vwap_dev enthalten zukuenftige Close-Werte),
            # was zu 0.14-0.36 Inference-Scores statt der trainierten 0.55-0.70 fuehrt.
            date_col = pd.to_datetime(intraday_df["date"].values).normalize()
            # 1 Handelstag zurueck: Training sieht nur Vortagsdaten (identisch zu Live)
            prior_date_col = date_col - pd.tseries.offsets.BDay(1)
            # Sicherstellen dass daily_feats nach Datum sortiert ist
            daily_sorted = daily_feats.sort_index()
            for col in daily_feats.columns:
                # asof-Lookup: letzter verfuegbarer Tag <= (Intraday-Datum - 1 BD)
                vals = daily_sorted[col].reindex(
                    prior_date_col, method="ffill"
                ).values
                intraday_df[col] = vals
        else:
            # Platzhalter-Werte damit das Schema konsistent bleibt
            for col in FEATURE_COLS:
                if col not in intraday_df.columns:
                    intraday_df[col] = np.nan

        combined_frames.append(intraday_df.reset_index(drop=True))

    if not combined_frames:
        _safe_print("  [LGBM-Intraday] FEHLER: Keine Daten geladen.")
        return pd.DataFrame()

    combined = pd.concat(combined_frames, ignore_index=True)
    combined = combined.sort_values(["symbol", "timestamp"]).reset_index(drop=True)

    _safe_print(
        f"\n[LGBM-Intraday] Kombinierter Datensatz: {len(combined)} Bars, "
        f"{combined['symbol'].nunique()} Symbole"
    )
    return combined


# ── Backtest-Engine ───────────────────────────────────────────────────────────

def run_backtest(
    predictions:   pd.DataFrame,
    feature_df:    pd.DataFrame,
    capital:       float        = 10_000.0,
    bar_minutes:   int          = 15,
    save_results:  bool         = True,
    save_limits:   tuple        = (100, 50),
) -> Dict:
    """
    Simuliert Trades auf den Test-Folds (OOS-Daten aus fit_predict).

    Implementiert:
      - Kauf/Short bei Signal mit position_size_pct
      - Stop-Loss -3%, Trailing Stop
      - Overnight-Schutz (Aktien werden 30min vor Close geschlossen)
      - Equity-Kurve Tracking

    Args:
        predictions:  Output von fit_predict()
        feature_df:   Original-DataFrame mit 'close', 'timestamp', 'symbol'
        capital:      Startkapital
        bar_minutes:  Bar-Auflosung
        save_results: Ergebnisse als JSON speichern

    Returns:
        dict mit Performance-Metriken
    """
    _safe_print(f"\n[LGBM-Intraday] Starte Backtest  Kapital={capital:.0f}")

    if predictions.empty:
        _safe_print("  FEHLER: Keine Predictions vorhanden.")
        return {}

    # Nach Zeitstempel sortieren
    pred_sorted = predictions.sort_values("timestamp").reset_index(drop=True)

    # Preis-Lookup: {(symbol, timestamp): close_price}
    price_lookup: Dict[Tuple, float] = {}
    for _, row in feature_df.iterrows():
        ts  = pd.to_datetime(row["timestamp"])
        sym = row["symbol"]
        price_lookup[(sym, ts)] = float(row.get("close", 0.0))

    equity_curve: List[Dict] = []
    trade_log:    List[Dict] = []

    portfolio_cash     = capital
    open_positions:    Dict[str, dict] = {}   # {symbol: {side, entry, stop, size_cash}}
    closed_trades:     List[Dict] = []

    last_equity = capital
    equity_curve.append({"timestamp": str(pred_sorted["timestamp"].iloc[0]), "equity": capital})

    processed_bars = 0

    for _, row in pred_sorted.iterrows():
        ts     = pd.to_datetime(row["timestamp"])
        symbol = str(row["symbol"])
        signal = str(row["signal"])
        conf   = float(row.get("confidence", 0.0))
        pos_pct = float(row.get("position_size_pct", 0.0))
        regime  = str(row.get("regime", "sideways"))

        # Aktueller Preis
        close_price = price_lookup.get((symbol, ts), 0.0)
        if close_price <= 0:
            continue

        processed_bars += 1

        # ── Offene Positionen verwalten: Stops pruefen ─────────────────────
        to_close = []
        for sym, pos in open_positions.items():
            pos_price = price_lookup.get((sym, ts), 0.0)
            if pos_price <= 0:
                continue

            new_stop, should_close = apply_trailing_stop(
                entry_price=pos["entry"],
                current_price=pos_price,
                stop_price=pos["stop"],
                side=pos["side"],
            )
            pos["stop"] = new_stop

            # Profit-Target pruefen (asymmetrisches R:R)
            profit_target = pos.get("profit_target", None)
            if profit_target is not None:
                if pos["side"] == "long"  and pos_price >= profit_target:
                    should_close = True
                elif pos["side"] == "short" and pos_price <= profit_target:
                    should_close = True

            # Overnight-Schutz: Aktien 30min vor Close schliessen
            if not sym.endswith("-USD") and is_near_session_close(ts, bar_minutes):
                should_close = True

            # Maximale Haltedauer: verhindert multi-Tag Crypto-Positionen
            # und Trades die den 4-Bar-Horizont weit ueberschreiten.
            hold_min = (ts - pd.to_datetime(pos["entry_ts"])).total_seconds() / 60
            if hold_min >= MAX_HOLD_MINUTES:
                should_close = True

            if should_close:
                to_close.append(sym)

        for sym in to_close:
            pos        = open_positions.pop(sym)
            exit_price = price_lookup.get((sym, ts), pos["entry"])
            if pos["side"] == "long":
                ret_pct = (exit_price - pos["entry"]) / pos["entry"]
            else:
                ret_pct = (pos["entry"] - exit_price) / pos["entry"]

            # Transaktionskosten: 0.05% pro Seite
            ret_pct -= 0.001
            pnl = pos["size_cash"] * ret_pct
            portfolio_cash += pos["size_cash"] + pnl

            trade_rec = {
                "symbol":      sym,
                "side":        pos["side"],
                "entry_ts":    str(pos["entry_ts"]),
                "exit_ts":     str(ts),
                "entry_price": pos["entry"],
                "exit_price":  exit_price,
                "ret_pct":     round(float(ret_pct), 6),
                "pnl":         round(float(pnl), 2),
                "duration_bars": int(pos.get("duration_bars", 0)),
            }
            closed_trades.append(trade_rec)

        # Haltedauer erhoehen
        for sym, pos in open_positions.items():
            pos["duration_bars"] = pos.get("duration_bars", 0) + 1

        # ── Neue Position eroeffnen ────────────────────────────────────────
        if signal in ("LONG", "SHORT") and symbol not in open_positions and pos_pct > 0:
            current_equity = portfolio_cash + sum(
                p["size_cash"] for p in open_positions.values()
            )
            size_cash = current_equity * pos_pct

            # Risk-Check
            current_positions_for_check = {
                sym: {"pct": p["size_cash"] / max(current_equity, 1),
                      "side": p["side"],
                      "sector": DEFAULT_SECTOR_MAP.get(sym, "XLK")}
                for sym, p in open_positions.items()
            }
            allowed, reason = check_risk_constraints(
                symbol=symbol,
                signal=signal,
                position_size_pct=pos_pct,
                current_positions=current_positions_for_check,
                portfolio_value=current_equity,
                bar_minutes=bar_minutes,
            )

            if allowed and size_cash <= portfolio_cash:
                portfolio_cash -= size_cash
                stop_init = (
                    close_price * (1.0 - STOP_LOSS_PCT)
                    if signal == "LONG"
                    else close_price * (1.0 + STOP_LOSS_PCT)
                )
                # Profit-Target: PROFIT_TARGET_MULTIPLIER * Stop ueber Entry
                # 0 = deaktiviert (None → kein Target-Check)
                target_pct = STOP_LOSS_PCT * PROFIT_TARGET_MULTIPLIER
                profit_target_init = (
                    None if PROFIT_TARGET_MULTIPLIER == 0
                    else close_price * (1.0 + target_pct) if signal == "LONG"
                    else close_price * (1.0 - target_pct)
                )
                open_positions[symbol] = {
                    "side":          "long" if signal == "LONG" else "short",
                    "entry":         close_price,
                    "stop":          stop_init,
                    "profit_target": profit_target_init,
                    "size_cash":     size_cash,
                    "entry_ts":      ts,
                    "duration_bars": 0,
                    "regime":        regime,
                }

        # Equity-Snapshot (jede Stunde)
        if processed_bars % (4 if bar_minutes == 15 else 12) == 0:
            mark_to_market = sum(
                p["size_cash"] * (
                    1.0 + (price_lookup.get((sym, ts), p["entry"]) - p["entry"])
                    / p["entry"] * (1.0 if p["side"] == "long" else -1.0)
                )
                for sym, p in open_positions.items()
            )
            current_equity = portfolio_cash + mark_to_market
            equity_curve.append({"timestamp": str(ts), "equity": round(current_equity, 2)})

    # Alle offenen Positionen am Ende schliessen
    for sym, pos in list(open_positions.items()):
        last_ts = pred_sorted["timestamp"].iloc[-1]
        exit_p  = price_lookup.get((sym, pd.to_datetime(last_ts)), pos["entry"])
        if pos["side"] == "long":
            ret_pct = (exit_p - pos["entry"]) / pos["entry"]
        else:
            ret_pct = (pos["entry"] - exit_p) / pos["entry"]
        ret_pct -= 0.001
        pnl = pos["size_cash"] * ret_pct
        portfolio_cash += pos["size_cash"] + pnl
        closed_trades.append({
            "symbol": sym, "side": pos["side"],
            "entry_ts": str(pos["entry_ts"]), "exit_ts": str(last_ts),
            "entry_price": pos["entry"], "exit_price": exit_p,
            "ret_pct": round(float(ret_pct), 6), "pnl": round(float(pnl), 2),
            "duration_bars": int(pos.get("duration_bars", 0)),
        })

    final_equity = portfolio_cash

    # ── Performance-Metriken ──────────────────────────────────────────────────
    total_return = (final_equity - capital) / capital

    # Equity-Kurve in Series fuer Sharpe/Drawdown
    eq_series = pd.Series(
        [e["equity"] for e in equity_curve],
        index=pd.to_datetime([e["timestamp"] for e in equity_curve]),
    )

    # Annualisierter Sharpe — auf Tagesbasis resampelt.
    # Die Equity-Kurve wird auf jedem pred_sorted-Row geupdated (1 Row pro Ticker pro Bar),
    # also N_tickers * bars_per_day Eintraege/Tag. Direktes pct_change() wuerde die
    # intraday-Varianz N_tickers-fach ueberzaehlen und den Sharpe kuenstlich senken.
    # Loesung: auf Tagesschluss (last value per day) resampeln -> echte Daily Returns.
    eq_daily = eq_series.resample("B").last().dropna()
    daily_returns = eq_daily.pct_change().dropna()
    if len(daily_returns) >= 5 and daily_returns.std() > 0:
        sharpe = float(daily_returns.mean() / daily_returns.std() * np.sqrt(252))
    else:
        sharpe = 0.0

    # Max Drawdown
    rolling_max = eq_series.cummax()
    drawdown    = (eq_series - rolling_max) / rolling_max
    max_dd      = float(drawdown.min())

    # Trade-Statistiken
    n_trades   = len(closed_trades)
    wins       = [t for t in closed_trades if t["ret_pct"] > 0]
    losses     = [t for t in closed_trades if t["ret_pct"] <= 0]
    win_rate   = len(wins) / max(n_trades, 1)
    avg_win    = np.mean([t["ret_pct"] for t in wins])    if wins   else 0.0
    avg_loss   = np.mean([t["ret_pct"] for t in losses])  if losses else 0.0
    gross_win  = sum(t["pnl"] for t in wins)
    gross_loss = abs(sum(t["pnl"] for t in losses))
    profit_factor = gross_win / max(gross_loss, 1e-6)
    avg_duration = float(np.mean([t["duration_bars"] for t in closed_trades])) if closed_trades else 0.0

    # Performance pro Ticker
    perf_per_ticker: Dict[str, dict] = {}
    for sym in set(t["symbol"] for t in closed_trades):
        sym_trades  = [t for t in closed_trades if t["symbol"] == sym]
        sym_wins    = [t for t in sym_trades if t["ret_pct"] > 0]
        sym_pnl     = sum(t["pnl"] for t in sym_trades)
        perf_per_ticker[sym] = {
            "n_trades":  len(sym_trades),
            "win_rate":  len(sym_wins) / max(len(sym_trades), 1),
            "total_pnl": round(sym_pnl, 2),
        }

    # Performance pro Regime
    perf_per_regime: Dict[str, dict] = {}
    for regime in ("bull", "bear", "sideways", "crash"):
        r_trades = [t for t in closed_trades if t.get("regime", "") == regime]
        if not r_trades:
            continue
        r_wins = [t for t in r_trades if t["ret_pct"] > 0]
        perf_per_regime[regime] = {
            "n_trades":  len(r_trades),
            "win_rate":  len(r_wins) / max(len(r_trades), 1),
            "total_pnl": round(sum(t["pnl"] for t in r_trades), 2),
        }

    # Performance pro Asset-Klasse
    def _asset_class_label(sym: str) -> str:
        if any(sym.endswith(s) for s in ("-USD", "-USDT", "-BTC")):
            return "Crypto"
        if sym.endswith("=F"):
            return "Futures"
        return "Aktien"

    perf_per_asset_class: Dict[str, dict] = {}
    for cls in ("Aktien", "Crypto", "Futures"):
        cls_trades = [t for t in closed_trades if _asset_class_label(t["symbol"]) == cls]
        if not cls_trades:
            continue
        cls_wins = [t for t in cls_trades if t["ret_pct"] > 0]
        perf_per_asset_class[cls] = {
            "n_trades":  len(cls_trades),
            "win_rate":  len(cls_wins) / max(len(cls_trades), 1),
            "total_pnl": round(sum(t["pnl"] for t in cls_trades), 2),
            "symbols":   sorted(set(t["symbol"] for t in cls_trades)),
        }

    metrics = {
        "sharpe_ratio":        round(sharpe, 4),
        "total_return_pct":    round(total_return * 100, 2),
        "max_drawdown_pct":    round(max_dd * 100, 2),
        "win_rate":            round(win_rate, 4),
        "profit_factor":       round(profit_factor, 4),
        "n_trades":            n_trades,
        "avg_trade_duration_bars": round(avg_duration, 1),
        "avg_win_pct":         round(float(avg_win) * 100, 3),
        "avg_loss_pct":        round(float(avg_loss) * 100, 3),
        "final_equity":        round(final_equity, 2),
        "initial_capital":     capital,
        "performance_per_ticker":      perf_per_ticker,
        "performance_per_regime":      perf_per_regime,
        "performance_per_asset_class": perf_per_asset_class,
        "equity_curve_length":         len(equity_curve),
        "bar_minutes":                 bar_minutes,
    }

    # ── Output ────────────────────────────────────────────────────────────────
    _safe_print(f"\n{'='*60}")
    _safe_print(f"  [LGBM-Intraday] Backtest-Ergebnis")
    _safe_print(f"{'='*60}")
    _safe_print(f"  Sharpe Ratio:        {sharpe:+.3f}")
    _safe_print(f"  Total Return:        {total_return*100:+.2f}%")
    _safe_print(f"  Max Drawdown:        {max_dd*100:.2f}%")
    _safe_print(f"  Win Rate:            {win_rate*100:.1f}%")
    _safe_print(f"  Profit Factor:       {profit_factor:.3f}")
    _safe_print(f"  Anzahl Trades:       {n_trades}")
    _safe_print(f"  Avg Haltedauer:      {avg_duration:.1f} Bars")
    _safe_print(f"  Endkapital:          {final_equity:.2f}")
    _safe_print(f"  Bar-Auflosung:       {bar_minutes}min")

    if perf_per_ticker:
        _safe_print(f"\n  Performance pro Ticker:")
        for sym, perf in sorted(perf_per_ticker.items(), key=lambda x: -x[1]["total_pnl"]):
            _safe_print(
                f"    {sym:<8}  Trades:{perf['n_trades']:>4}  "
                f"WinRate:{perf['win_rate']*100:>5.1f}%  "
                f"PnL:{perf['total_pnl']:>8.2f}"
            )

    if perf_per_regime:
        _safe_print(f"\n  Performance pro Regime:")
        for regime, perf in perf_per_regime.items():
            _safe_print(
                f"    {regime:<10}  Trades:{perf['n_trades']:>4}  "
                f"WinRate:{perf['win_rate']*100:>5.1f}%  "
                f"PnL:{perf['total_pnl']:>8.2f}"
            )

    if perf_per_asset_class:
        _safe_print(f"\n  Performance pro Asset-Klasse:")
        for cls in ("Aktien", "Crypto", "Futures"):
            if cls not in perf_per_asset_class:
                continue
            perf = perf_per_asset_class[cls]
            _safe_print(
                f"    {cls:<10}  Trades:{perf['n_trades']:>4}  "
                f"WinRate:{perf['win_rate']*100:>5.1f}%  "
                f"PnL:{perf['total_pnl']:>8.2f}  "
                f"Symbole: {', '.join(perf['symbols'])}"
            )

    # Benchmark-Vergleich: bisheriges 11-Aktien-Ergebnis
    _safe_print(f"\n  Vergleich mit 11-Aktien-Baseline:")
    _safe_print(f"    {'Metrik':<22}  {'11 Aktien (Baseline)':>22}  {'Aktuell':>12}")
    _safe_print(f"    {'-'*60}")
    _safe_print(f"    {'Sharpe Ratio':<22}  {'2.197':>22}  {sharpe:>+11.3f}")
    _safe_print(f"    {'Total Return':<22}  {'+74.7%':>22}  {total_return*100:>+10.2f}%")
    _safe_print(f"    {'Max Drawdown':<22}  {'n/a':>22}  {max_dd*100:>10.2f}%")
    _safe_print(f"    {'Win Rate':<22}  {'n/a':>22}  {win_rate*100:>9.1f}%")
    _safe_print(f"    {'Profit Factor':<22}  {'n/a':>22}  {profit_factor:>12.3f}")
    _safe_print(f"    {'Trades':<22}  {'n/a':>22}  {n_trades:>12}")

    _safe_print(f"{'='*60}\n")

    if save_results:
        report_path = RESULTS_DIR / "intraday_lgbm_report.json"
        full_report = {
            **metrics,
            "equity_curve": equity_curve[-save_limits[0]:],
            "trade_log":    closed_trades[-save_limits[1]:],
        }
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(full_report, f, indent=2, default=str)
        _safe_print(f"  Ergebnisse gespeichert: {report_path}")

    return metrics


# ── CLI Entry Point ───────────────────────────────────────────────────────────

def main():
    today_str = date.today().strftime("%Y-%m-%d")

    parser = argparse.ArgumentParser(
        description="LightGBM Intraday Signal-Modell fuer Gamebreaking Trading Bot"
    )
    parser.add_argument(
        "--tickers", nargs="*", default=["AAPL", "TSLA", "NVDA", "AMD"],
        help="Ticker-Symbole (Default: AAPL TSLA NVDA AMD)"
    )
    parser.add_argument(
        "--start", default="2024-01-01",
        help="Start-Datum YYYY-MM-DD (Default: 2024-01-01)"
    )
    parser.add_argument(
        "--end", default=today_str,
        help=f"End-Datum YYYY-MM-DD (Default: {today_str})"
    )
    parser.add_argument(
        "--bar-minutes", type=int, default=15, choices=[5, 15],
        help="Bar-Auflosung in Minuten: 5 oder 15 (Default: 15)"
    )
    parser.add_argument(
        "--capital", type=float, default=10_000.0,
        help="Startkapital fuer Backtest (Default: 10000)"
    )
    parser.add_argument(
        "--backtest", action="store_true",
        help="Backtest-Modus: Equity-Kurve + Performance-Metriken berechnen"
    )
    parser.add_argument(
        "--save-model", action="store_true", default=True,
        help="Modell nach Training speichern (Default: True)"
    )
    parser.add_argument(
        "--load-model", action="store_true",
        help="Gespeichertes Modell laden statt neu trainieren"
    )
    parser.add_argument(
        "--n-train-months", type=int, default=9,
        help="Trainings-Fenster in Monaten (Default: 9)"
    )
    parser.add_argument(
        "--n-val-months", type=int, default=2,
        help="Validierungs-Fenster in Monaten (Default: 2)"
    )

    args = parser.parse_args()

    _safe_print(f"\n{'='*60}")
    _safe_print(f"  LightGBM Intraday Signal-Modell")
    _safe_print(f"  Ticker:  {args.tickers}")
    _safe_print(f"  Periode: {args.start} - {args.end}")
    _safe_print(f"  Bars:    {args.bar_minutes}min")
    _safe_print(f"  Kapital: {args.capital:.0f}")
    _safe_print(f"{'='*60}\n")

    # Modell initialisieren
    model = IntradayWalkForwardModel(
        n_train_months  = args.n_train_months,
        n_val_months    = args.n_val_months,
        bar_minutes     = args.bar_minutes,
        verbose         = True,
    )

    # Gespeichertes Modell laden?
    if args.load_model:
        success = model.load()
        if not success:
            _safe_print("  WARN: Kein gespeichertes Modell gefunden -- starte Training.")

    if not model._is_fitted:
        # Daten laden und vorbereiten
        feature_df = load_and_prepare_data(
            tickers     = args.tickers,
            start       = args.start,
            end         = args.end,
            bar_minutes = args.bar_minutes,
        )

        if feature_df.empty:
            _safe_print("  FEHLER: Keine Daten geladen. Bitte API-Keys pruefen.")
            _safe_print("  Benoetigt: ALPACA_API_KEY oder POLYGON_API_KEY")
            sys.exit(1)

        # Walk-Forward Training
        predictions = model.fit_predict(feature_df)

        if args.save_model:
            model.save()

        # Backtest
        if args.backtest and not predictions.empty:
            metrics = run_backtest(
                predictions  = predictions,
                feature_df   = feature_df,
                capital      = args.capital,
                bar_minutes  = args.bar_minutes,
                save_results = True,
            )
    else:
        _safe_print("  Modell geladen -- kein Training erforderlich.")
        if args.backtest:
            _safe_print(
                "  HINWEIS: Fuer Backtest ohne --load-model neu trainieren."
            )


if __name__ == "__main__":
    main()
