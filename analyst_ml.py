#!/usr/bin/env python3
"""
analyst_ml.py  --  ML Feature Engineering fuer Signal-Modell (v2 - Optimiert)
==============================================================================
Berechnet 33 Features fuer jeden (Ticker, Datum) aus historischen Polygon-Bars.
Kein Lookahead: Row fuer Datum t verwendet ausschliesslich Daten bis t.

Feature-Gruppen:
  A. Price Action  (7 Features): Returns, Volatilitaet, ATR, Gap
  B. Technical     (7 Features): RSI, MACD, Bollinger, OBV, VWAP
  C. Volume        (2 Features): Volume Ratio, Volume Trend
  D. Regime        (4 Features): EMA-Ratio, 52W Position, Tage seit High
  E. Cross-Asset   (5 Features): SPY/VIX Returns, Relative Strength
  F. Advanced      (8 Features): Orderflow, VWAP-ZScore, MomQuality,
                                  Sektor-Momentum, Vol-Regime, Breadth, Earnings

Target-Labels (nur fuer Training, nutzen Zukunftsdaten):
  target_1d         = Preis in 1 Tag > Einstieg + Kosten (0.3%)
  target_5d         = Preis in 5 Tagen > Einstieg + Kosten (0.6%)
  target_21d        = Preis in 21 Tagen > Einstieg + Kosten (1.0%)
  target_risk_adj_5d = 5d Return / ATR_norm (Risk-Adjusted, fuer Regression)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

FEATURE_CACHE = Path("data_cache/features")
FEATURE_CACHE.mkdir(parents=True, exist_ok=True)

# 30 Bars Mindest-Warmup; Vol-Regime (63d) und andere Features
# greifen fruehestens ab Bar 63 -- vorher gelten sichere Defaultwerte
MIN_BARS_REQUIRED = 30

# Profit-Schwellen pro Horizont (Transaktionskosten einkalkuliert)
TARGET_CONFIG = {
    "target_1d":  (1,  0.003),
    "target_5d":  (5,  0.006),
    "target_21d": (21, 0.010),
}

# Sektor-ETF Mapping: Ticker -> naechster Sektor-ETF
# Unbekannte Ticker fallen auf XLK (Tech) zurueck
DEFAULT_SECTOR_MAP: dict[str, str] = {
    # Technology
    "AAPL": "XLK", "MSFT": "XLK", "NVDA": "XLK", "AMD": "XLK",
    "TSLA": "XLK", "META": "XLK", "AMZN": "XLK", "GOOGL": "XLK",
    "MVIS": "XLK", "SPCE": "XLK", "GOEV": "XLK", "NKLA": "XLK", "IDAI": "XLK",
    # Consumer Discretionary
    "AMC": "XLY", "GME": "XLY", "MULN": "XLY", "BBBY": "XLY",
    "WKHS": "XLY",
    # Industrials
    "RIDE": "XLI",
    # Healthcare / Biotech
    "SAVA": "XLV", "CRTX": "XLV", "AGTC": "XLV", "AGIO": "XLV",
    "AKBA": "XLV", "CLOV": "XLV",
    # Consumer Staples
    "SNDL": "XLP", "TLRY": "XLP",
}

FEATURE_COLS = [
    # A. Price Action
    "ret_1d", "ret_5d", "ret_21d",
    "vol_5d", "vol_21d",
    "atr_14_norm",
    "gap_pct",
    # B. Technical
    "rsi_14",
    "macd_norm", "macd_hist_norm",
    "bb_width", "bb_pos",
    "obv_slope_norm",
    "vwap_dev",
    # C. Volume
    "vol_ratio",
    "vol_trend_5d",
    # D. Regime (ticker-level)
    "ema50_200_ratio",
    "dist_52w_high",
    "dist_52w_low",
    "days_since_high_norm",
    # E. Cross-Asset
    "spy_ret_1d", "spy_ret_5d",
    "vixy_norm",
    "vixy_change_1d",
    "rel_strength_5d",
    # F. Advanced
    "orderflow_proxy",    # Up-Bar Volumen-Anteil letzte 5 Tage (Institutional Flow Proxy)
    "vwap_zscore",        # Z-Score Kurs vs. 20d VWAP Mittelwert
    "momentum_quality",   # Anteil Trendrichtungs-Tage der letzten 20 Tage
    "sector_rel_5d",      # Sektor-ETF Performance vs. SPY (5 Tage)
    "sector_rel_21d",     # Sektor-ETF Performance vs. SPY (21 Tage)
    "vol_regime",         # vol_5d / vol_63d -- Volatilitaets-Regime (>1 = expandierend)
    "market_breadth",     # Anteil Watchlist-Ticker ueber 50d EMA
    "earnings_proximity", # Placeholder 0.0 (Earnings-API nicht implementiert)
    # G. Markt-Regime (HMM, Phase 2.7 -- werden extern per RegimeDetector befuellt)
    "regime_bull_prob",     # P(Bull-Regime) laut HMM-Posterior
    "regime_bear_prob",     # P(Bear-Regime)
    "regime_sideways_prob", # P(Sideways-Regime)
    "regime_crash_prob",    # P(Crash-Regime)
    # H. Short-spezifisch (Phase 2.8)
    "short_breakdown",      # Preis < 50d-Tief UND Volumen > 2x Avg (0/1)
    "short_failed_bounce",  # Bounce nach Drop, unter EMA20 geblieben (0/1)
    "short_pressure_10d",   # Anteil Down-Tage mit steigendem Vol (letzte 10 Tage)
    "vixy_accel_5d",        # VIXY 5-Tage-Return (Panik-Beschleunigung)
    "rel_weakness_21d",     # -(ticker_ret_21d - spy_ret_21d) -- neg = Underperformer
    # I. Multi-Asset (Stufe 5)
    "asset_class",          # 0=Stock, 1=Future, 2=Forex, 3=Crypto
    "gold_usd_corr_20d",    # Rollende 20d Korrelation Gold vs. Dollar-Staerke
    "btc_ndx_corr_20d",     # Rollende 20d Korrelation BTC vs. Nasdaq
    "oil_vix_ratio",        # Oil/VIX Verhaeltnis (normiert)
    "yield_curve_proxy",    # 10Y Treasury Yield (TNX)
    # J. ForecastTrader als Feature (Stufe 5)
    "forecast_signal",      # -1=bearish, 0=neutral, 1=bullish
    "forecast_confidence",  # 0.0-1.0 Opus-Confidence des Forecast
    "system_iq_score",      # 0.0-1.0 Gamebreaking System-IQ (aus market_context.json)
]

# ── Top-20 Features nach LightGBM Importance (Stufe 6) ───────────────────────
# Ausgewaehlt aus FEATURE_COLS basierend auf OOS-Importance-Ranking ueber alle Folds.
# Reduziert PPO-Observation von 50 auf 20 Features pro Ticker (obs_dim -60%).
# Reihenfolge entspricht Feature-Kategorien (nicht Rang), um Interpretation zu erleichtern.
TOP20_FEATURE_COLS = [
    # A. Price Action (4) -- hoechste Importance in allen Folds
    "ret_1d", "ret_5d",
    "vol_5d", "atr_14_norm",
    # B. Technical (5) -- dominante Signalgeber
    "rsi_14",
    "macd_norm",
    "bb_pos",
    "vwap_dev", "vwap_zscore",
    # C. Volume / Vol-Regime (2)
    "vol_ratio",
    "vol_regime",
    # D. Regime Ticker-Level (3)
    "ema50_200_ratio",
    "dist_52w_high",
    "days_since_high_norm",
    # E. Cross-Asset (3)
    "spy_ret_1d", "spy_ret_5d",
    "rel_strength_5d",
    # G. Markt-Regime HMM (3) -- wichtig fuer Crash/Bear-Schutz
    "regime_bull_prob",
    "regime_bear_prob",
    "regime_crash_prob",
]
assert len(TOP20_FEATURE_COLS) == 20, f"TOP20 hat {len(TOP20_FEATURE_COLS)} Features (erwartet: 20)"
assert all(f in FEATURE_COLS for f in TOP20_FEATURE_COLS), \
    "TOP20_FEATURE_COLS enthaelt Spalten, die nicht in FEATURE_COLS sind"


# Short-Target-Konfiguration (Phase 2.8)
SHORT_TARGET_CONFIG = {
    "short_target_1d":  (1,  0.003),   # Short profitiert wenn Preis in 1d >= 0.3% faellt
    "short_target_5d":  (5,  0.006),
    "short_target_21d": (21, 0.010),
}


# ── Technische Indikatoren ─────────────────────────────────────────────────────

def _ema_series(prices: np.ndarray, period: int) -> np.ndarray:
    """EMA als numpy Array. Erster gueltiger Wert ab Index period-1."""
    if len(prices) < period:
        return np.full(len(prices), np.nan)
    k = 2.0 / (period + 1.0)
    result = np.full(len(prices), np.nan)
    result[period - 1] = prices[:period].mean()
    for i in range(period, len(prices)):
        result[i] = prices[i] * k + result[i - 1] * (1.0 - k)
    return result


def _rsi_series(closes: np.ndarray, period: int = 14) -> np.ndarray:
    """RSI als numpy Array (Wilder Smoothing)."""
    if len(closes) < period + 1:
        return np.full(len(closes), 50.0)
    deltas = np.diff(closes)
    result = np.full(len(closes), np.nan)

    gains  = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    avg_gain = gains[:period].mean()
    avg_loss = losses[:period].mean()

    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        rs = avg_gain / (avg_loss + 1e-10)
        result[i + 1] = 100.0 - (100.0 / (1.0 + rs))

    return result


def _atr_series(highs: np.ndarray, lows: np.ndarray,
                closes: np.ndarray, period: int = 14) -> np.ndarray:
    """ATR mit Wilder Smoothing."""
    if len(closes) < 2:
        return np.zeros(len(closes))
    tr = np.zeros(len(closes))
    tr[1:] = np.maximum(
        highs[1:] - lows[1:],
        np.maximum(
            np.abs(highs[1:] - closes[:-1]),
            np.abs(lows[1:]  - closes[:-1]),
        ),
    )
    result = np.full(len(closes), np.nan)
    if len(closes) <= period:
        return result
    result[period] = tr[1:period + 1].mean()
    for i in range(period + 1, len(closes)):
        result[i] = (result[i - 1] * (period - 1) + tr[i]) / period
    return result


def _obv_series(closes: np.ndarray, volumes: np.ndarray) -> np.ndarray:
    """On-Balance Volume."""
    obv = np.zeros(len(closes))
    for i in range(1, len(closes)):
        if closes[i] > closes[i - 1]:
            obv[i] = obv[i - 1] + volumes[i]
        elif closes[i] < closes[i - 1]:
            obv[i] = obv[i - 1] - volumes[i]
        else:
            obv[i] = obv[i - 1]
    return obv


def _linreg_slope(y: np.ndarray) -> float:
    """Normierter Steigungskoeffizient einer linearen Regression."""
    if len(y) < 2:
        return 0.0
    x  = np.arange(len(y), dtype=float)
    xm, ym = x.mean(), y.mean()
    denom = ((x - xm) ** 2).sum()
    if denom == 0:
        return 0.0
    slope = ((x - xm) * (y - ym)).sum() / denom
    return float(slope / (abs(ym) + 1e-10))


# ── Feature-Engineering Klasse ─────────────────────────────────────────────────

class FeatureEngineer:
    """
    Berechnet den vollstaendigen Feature-Datensatz aus gecachten Polygon-Bars.
    Kein API-Kontakt noetig -- arbeitet ausschliesslich mit lokalen DataFrames.
    """

    def build_full_dataset(
        self,
        ticker_bars:       dict[str, pd.DataFrame],
        market_bars:       dict[str, pd.DataFrame],
        trigger_only:      bool = True,
        sector_map:        Optional[dict[str, str]] = None,
        cross_asset_df:    Optional[pd.DataFrame] = None,
        asset_class_map:   Optional[dict[str, int]] = None,
    ) -> pd.DataFrame:
        """
        Baut Feature-Matrix fuer alle Ticker und Datumsangaben.

        Args:
            ticker_bars:     {symbol: OHLCV DataFrame}
            market_bars:     {symbol: OHLCV DataFrame} -- SPY, VIXY, Sektor-ETFs
            trigger_only:    Wenn True, nur Zeilen mit Volume-Spike oder Volat.-Trigger
            sector_map:      {ticker: sektor_etf} -- Standard: DEFAULT_SECTOR_MAP
            cross_asset_df:  Optional DataFrame mit Cross-Asset-Features (Stufe 5)
                             Spalten: gold_usd_corr_20d, btc_ndx_corr_20d,
                                      oil_vix_ratio, yield_curve_proxy
            asset_class_map: Optional {symbol: 0/1/2/3} fuer Asset-Klassen-Feature

        Returns:
            DataFrame mit Spalten FEATURE_COLS + ['date', 'symbol', 'price', 'volume']
        """
        _sector_map = sector_map if sector_map is not None else DEFAULT_SECTOR_MAP

        spy_bars    = market_bars.get("SPY")
        vixy_bars   = market_bars.get("VIXY")

        spy_closes  = spy_bars["close"].values  if spy_bars  is not None else None
        vixy_closes = vixy_bars["close"].values if vixy_bars is not None else None
        spy_index   = spy_bars.index            if spy_bars  is not None else None
        vixy_index  = vixy_bars.index           if vixy_bars is not None else None

        # Market Breadth einmalig vorberechnen (% Ticker ueber 50d EMA je Datum)
        market_breadth_by_date = self._compute_market_breadth(ticker_bars)

        frames: list[pd.DataFrame] = []
        for symbol, df in ticker_bars.items():
            if df is None or len(df) < MIN_BARS_REQUIRED:
                continue

            # Sektor-ETF fuer diesen Ticker bestimmen
            etf_name  = _sector_map.get(symbol, "XLK")
            sector_df = market_bars.get(etf_name)
            if sector_df is None:
                sector_df = market_bars.get("SPY")
            sec_closes = sector_df["close"].values if sector_df is not None else None
            sec_index  = sector_df.index           if sector_df is not None else None

            frame = self._compute_ticker_features(
                symbol, df,
                spy_closes, spy_index,
                vixy_closes, vixy_index,
                trigger_only,
                sec_closes, sec_index,
                market_breadth_by_date,
            )
            if frame is not None and not frame.empty:
                frames.append(frame)

        if not frames:
            return pd.DataFrame(
                columns=["date", "symbol", "price", "volume"] + FEATURE_COLS
            )

        result = pd.concat(frames, ignore_index=True)
        result = result.sort_values(["date", "symbol"]).reset_index(drop=True)

        # G. Regime-Features: Standard 0.25 (gleichmaessig verteilt).
        # Werden spaeter in backtest_ml.py durch RegimeDetector-Output ueberschrieben.
        for col in ["regime_bull_prob", "regime_bear_prob",
                    "regime_sideways_prob", "regime_crash_prob"]:
            if col not in result.columns:
                result[col] = 0.25

        # H. Short-Features: Standard 0.0
        for col in ["short_breakdown", "short_failed_bounce", "short_pressure_10d",
                    "vixy_accel_5d", "rel_weakness_21d"]:
            if col not in result.columns:
                result[col] = 0.0

        # I. Multi-Asset Features (Stufe 5)
        # asset_class: Lookup aus asset_class_map (default 0 = Stock)
        if asset_class_map is not None:
            result["asset_class"] = result["symbol"].map(
                lambda s: float(asset_class_map.get(s, 0))
            )
        else:
            result["asset_class"] = 0.0

        # Cross-Asset Features: per Datum aus cross_asset_df mergen (forward-fill)
        cross_asset_cols = ["gold_usd_corr_20d", "btc_ndx_corr_20d",
                            "oil_vix_ratio", "yield_curve_proxy"]
        if cross_asset_df is not None and not cross_asset_df.empty:
            # Normalisiere Index des cross_asset_df
            ca_df = cross_asset_df.copy()
            ca_df.index = pd.DatetimeIndex(ca_df.index).normalize()
            if hasattr(ca_df.index, "tz") and ca_df.index.tz is not None:
                ca_df.index = ca_df.index.tz_localize(None)

            # Stelle sicher dass alle Spalten vorhanden sind
            for col in cross_asset_cols:
                if col not in ca_df.columns:
                    ca_df[col] = 0.0

            # result["date"] zu DatetimeIndex konvertieren fuer Merge
            result["_date_dt"] = pd.to_datetime(result["date"]).dt.normalize()
            ca_subset = ca_df[cross_asset_cols].copy()
            ca_subset.index.name = "_date_dt"
            ca_subset = ca_subset.reset_index()

            result = result.merge(
                ca_subset, on="_date_dt", how="left", suffixes=("", "_ca")
            )
            result = result.drop(columns=["_date_dt"])

            for col in cross_asset_cols:
                if col not in result.columns:
                    result[col] = 0.0
                result[col] = result[col].fillna(0.0)
        else:
            for col in cross_asset_cols:
                result[col] = 0.0

        # J. ForecastTrader Features: Standard 0.0 (werden extern befuellt)
        for col in ["forecast_signal", "forecast_confidence", "system_iq_score"]:
            if col not in result.columns:
                result[col] = 0.0

        return result

    def add_targets(
        self,
        feature_df:  pd.DataFrame,
        ticker_bars: dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        """
        Fuegt Target-Spalten hinzu. Verwendet Zukunftsdaten -- NUR fuer Training!

        Targets:
          target_1d/5d/21d  -- binaer (Profit > Schwelle)
          target_risk_adj_5d -- 5d Return / ATR_norm (Regressions-Target fuer Magnitude)
        """
        if feature_df.empty:
            for col in TARGET_CONFIG:
                feature_df[col] = np.nan
            feature_df["target_risk_adj_5d"] = np.nan
            return feature_df

        result_parts = []
        for symbol, grp in feature_df.groupby("symbol"):
            bars = ticker_bars.get(symbol)
            grp  = grp.copy()
            if bars is None or bars.empty:
                for col in TARGET_CONFIG:
                    grp[col] = np.nan
                grp["target_risk_adj_5d"] = np.nan
                result_parts.append(grp)
                continue

            closes = bars["close"].values.astype(float)
            highs  = bars["high"].values.astype(float) if "high" in bars.columns else closes.copy()
            lows   = bars["low"].values.astype(float)  if "low"  in bars.columns else closes.copy()
            n      = len(closes)

            # ATR fuer Risk-Adjusted Target
            atr_vals = _atr_series(highs, lows, closes, 14)

            # Timezone-robustes Date-Array
            bar_date_arr = np.array([
                ts.date() if hasattr(ts, "date") else pd.Timestamp(ts).date()
                for ts in bars.index
            ])

            feat_dates = [
                d.date() if hasattr(d, "date") else pd.Timestamp(d).date()
                for d in grp["date"]
            ]

            # Binaere Targets (1d, 5d, 21d)
            for target_col, (n_days, min_profit) in TARGET_CONFIG.items():
                targets = []
                for fd in feat_dates:
                    pos = np.searchsorted(bar_date_arr, fd)
                    if pos >= n or bar_date_arr[pos] != fd:
                        targets.append(np.nan)
                        continue
                    future_pos = pos + n_days
                    if future_pos >= n:
                        targets.append(np.nan)
                        continue
                    ret = closes[future_pos] / closes[pos] - 1.0
                    targets.append(1 if ret > min_profit else 0)
                grp[target_col] = targets

            # Risk-Adjusted Target: 5d Return / ATR_norm
            # Gewichtet Trades die viel Profit relativ zum Risiko liefern hoeher
            risk_adj = []
            for fd in feat_dates:
                pos = np.searchsorted(bar_date_arr, fd)
                if pos >= n or bar_date_arr[pos] != fd:
                    risk_adj.append(np.nan)
                    continue
                future_pos = pos + 5
                if future_pos >= n:
                    risk_adj.append(np.nan)
                    continue
                ret   = closes[future_pos] / closes[pos] - 1.0
                atr_n = (atr_vals[pos] / closes[pos]
                         if (not np.isnan(atr_vals[pos]) and closes[pos] > 0)
                         else 0.02)
                val   = float(np.clip(ret / max(atr_n, 1e-6), -10.0, 10.0))
                risk_adj.append(val)
            grp["target_risk_adj_5d"] = risk_adj

            result_parts.append(grp)

        if not result_parts:
            return feature_df

        return pd.concat(result_parts, ignore_index=True)

    def add_short_targets(
        self,
        feature_df:  pd.DataFrame,
        ticker_bars: dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        """
        Fuegt Short-Target-Spalten hinzu. Verwendet Zukunftsdaten -- NUR fuer Training!

        Short-Targets: 1 wenn Preis um >= threshold FAELLT (profitabel fuer Short)
          short_target_1d/5d/21d   -- binaer (Short profitiert)
          short_target_risk_adj_5d  -- -(5d Return) / ATR_norm (positiv = Short gewinnt)
        """
        if feature_df.empty:
            for col in SHORT_TARGET_CONFIG:
                feature_df[col] = np.nan
            feature_df["short_target_risk_adj_5d"] = np.nan
            return feature_df

        result_parts = []
        for symbol, grp in feature_df.groupby("symbol"):
            bars = ticker_bars.get(symbol)
            grp  = grp.copy()
            if bars is None or bars.empty:
                for col in SHORT_TARGET_CONFIG:
                    grp[col] = np.nan
                grp["short_target_risk_adj_5d"] = np.nan
                result_parts.append(grp)
                continue

            closes = bars["close"].values.astype(float)
            highs  = bars["high"].values.astype(float) if "high" in bars.columns else closes.copy()
            lows   = bars["low"].values.astype(float)  if "low"  in bars.columns else closes.copy()
            n      = len(closes)

            atr_vals = _atr_series(highs, lows, closes, 14)

            bar_date_arr = np.array([
                ts.date() if hasattr(ts, "date") else pd.Timestamp(ts).date()
                for ts in bars.index
            ])
            feat_dates = [
                d.date() if hasattr(d, "date") else pd.Timestamp(d).date()
                for d in grp["date"]
            ]

            # Binaere Short-Targets: 1 wenn Preis um >= threshold FAELLT
            for target_col, (n_days, min_drop) in SHORT_TARGET_CONFIG.items():
                targets = []
                for fd in feat_dates:
                    pos = np.searchsorted(bar_date_arr, fd)
                    if pos >= n or bar_date_arr[pos] != fd:
                        targets.append(np.nan)
                        continue
                    future_pos = pos + n_days
                    if future_pos >= n:
                        targets.append(np.nan)
                        continue
                    ret = closes[future_pos] / closes[pos] - 1.0
                    targets.append(1 if ret < -min_drop else 0)
                grp[target_col] = targets

            # Risk-Adjusted Short-Target: -(5d Return) / ATR_norm
            # Positiv = Short profitabel
            risk_adj = []
            for fd in feat_dates:
                pos = np.searchsorted(bar_date_arr, fd)
                if pos >= n or bar_date_arr[pos] != fd:
                    risk_adj.append(np.nan)
                    continue
                future_pos = pos + 5
                if future_pos >= n:
                    risk_adj.append(np.nan)
                    continue
                ret   = closes[future_pos] / closes[pos] - 1.0
                atr_n = (atr_vals[pos] / closes[pos]
                         if (not np.isnan(atr_vals[pos]) and closes[pos] > 0)
                         else 0.02)
                val   = float(np.clip(-ret / max(atr_n, 1e-6), -10.0, 10.0))
                risk_adj.append(val)
            grp["short_target_risk_adj_5d"] = risk_adj

            result_parts.append(grp)

        if not result_parts:
            return feature_df

        return pd.concat(result_parts, ignore_index=True)

    def get_feature_cols(self) -> list[str]:
        return list(FEATURE_COLS)

    # ── Market Breadth Vorberechnung ──────────────────────────────────────────

    def _compute_market_breadth(
        self, ticker_bars: dict[str, pd.DataFrame]
    ) -> dict:
        """
        Fuer jeden Handelstag: Anteil der Ticker deren Kurs ueber dem 50d EMA liegt.
        Returns: {date: float} 0.0 (alle unter EMA) bis 1.0 (alle ueber EMA)
        """
        date_above: dict = {}  # {date: [n_above, n_total]}

        for symbol, df in ticker_bars.items():
            if df is None or len(df) < 55:
                continue
            closes = df["close"].values.astype(float)
            ema50  = _ema_series(closes, 50)
            dates  = [
                d.date() if hasattr(d, "date") else pd.Timestamp(d).date()
                for d in df.index
            ]
            for i, d in enumerate(dates):
                if i < 49 or np.isnan(ema50[i]):
                    continue
                if d not in date_above:
                    date_above[d] = [0, 0]
                date_above[d][1] += 1
                if closes[i] > ema50[i]:
                    date_above[d][0] += 1

        return {d: v[0] / max(v[1], 1) for d, v in date_above.items()}

    # ── Interne Berechnung ────────────────────────────────────────────────────

    def _compute_ticker_features(
        self,
        symbol:                 str,
        df:                     pd.DataFrame,
        spy_closes:             Optional[np.ndarray],
        spy_index,
        vixy_closes:            Optional[np.ndarray],
        vixy_index,
        trigger_only:           bool,
        sector_closes:          Optional[np.ndarray] = None,
        sector_index            = None,
        market_breadth_by_date: Optional[dict] = None,
    ) -> Optional[pd.DataFrame]:
        """Berechnet alle Features (A-F) fuer einen einzelnen Ticker."""
        if df.empty or len(df) < MIN_BARS_REQUIRED:
            return None

        closes  = df["close"].values.astype(float)
        opens   = df["open"].values.astype(float)   if "open"   in df.columns else closes.copy()
        highs   = df["high"].values.astype(float)   if "high"   in df.columns else closes.copy()
        lows    = df["low"].values.astype(float)    if "low"    in df.columns else closes.copy()
        volumes = df["volume"].values.astype(float)  if "volume" in df.columns else np.ones(len(closes))
        vwaps   = df["vwap"].values.astype(float)   if "vwap"   in df.columns else closes.copy()
        dates   = df.index

        n = len(closes)

        # ── Vorberechnete Serien ──────────────────────────────────────────────
        ema12  = _ema_series(closes, 12)
        ema26  = _ema_series(closes, 26)
        ema50  = _ema_series(closes, 50)
        ema200 = _ema_series(closes, 200)
        ema20  = _ema_series(closes, 20)
        rsi    = _rsi_series(closes, 14)
        atr    = _atr_series(highs, lows, closes, 14)
        obv    = _obv_series(closes, volumes)

        macd_line   = ema12 - ema26
        macd_signal = _ema_series(np.where(np.isnan(macd_line), 0, macd_line), 9)
        macd_hist   = macd_line - macd_signal

        bb_upper = np.full(n, np.nan)
        bb_lower = np.full(n, np.nan)
        for i in range(19, n):
            window = closes[i - 19:i + 1]
            std    = window.std(ddof=1)
            bb_upper[i] = ema20[i] + 2 * std
            bb_lower[i] = ema20[i] - 2 * std

        bb_width = np.where(ema20 > 0, (bb_upper - bb_lower) / ema20, np.nan)
        bb_pos   = np.where(
            (bb_upper - bb_lower) > 0,
            (closes - bb_lower) / (bb_upper - bb_lower),
            0.5,
        )

        vol_20d_avg = np.full(n, np.nan)
        for i in range(20, n):
            vol_20d_avg[i] = volumes[i - 20:i].mean()

        rows = []

        for i in range(MIN_BARS_REQUIRED, n):
            date_val = dates[i].date() if hasattr(dates[i], "date") else dates[i]
            price    = closes[i]
            volume   = volumes[i]

            if price <= 0:
                continue

            # ── A. Price Action ───────────────────────────────────────────────
            ret_1d  = (closes[i] / closes[i - 1]  - 1.0) if i >= 1  else np.nan
            ret_5d  = (closes[i] / closes[i - 5]  - 1.0) if i >= 5  else np.nan
            ret_21d = (closes[i] / closes[i - 21] - 1.0) if i >= 21 else np.nan

            rets_5  = np.diff(closes[max(0, i - 5):i + 1])  / closes[max(0, i - 5):i]
            rets_21 = np.diff(closes[max(0, i - 21):i + 1]) / closes[max(0, i - 21):i]
            vol_5d  = rets_5.std(ddof=1)  * np.sqrt(252) if len(rets_5)  > 1 else np.nan
            vol_21d = rets_21.std(ddof=1) * np.sqrt(252) if len(rets_21) > 1 else np.nan

            atr_14_norm = (atr[i] / price) if (not np.isnan(atr[i]) and price > 0) else np.nan
            gap_pct     = (opens[i] - closes[i - 1]) / closes[i - 1] if i >= 1 else np.nan

            # ── B. Technical ──────────────────────────────────────────────────
            rsi_14      = rsi[i] if not np.isnan(rsi[i]) else 50.0
            macd_norm   = (macd_line[i]  / price) if not np.isnan(macd_line[i])  else 0.0
            macd_hist_n = (macd_hist[i]  / price) if not np.isnan(macd_hist[i])  else 0.0
            bb_w        = bb_width[i] if not np.isnan(bb_width[i]) else 0.0
            bb_p        = np.clip(bb_pos[i], 0.0, 1.0) if not np.isnan(bb_pos[i]) else 0.5

            obv_slope_norm = _linreg_slope(obv[i - 5:i + 1]) if i >= 5 else 0.0
            vwap_dev       = (closes[i] - vwaps[i]) / vwaps[i] if vwaps[i] > 0 else 0.0

            # ── C. Volume ─────────────────────────────────────────────────────
            vol_ratio = (
                volume / vol_20d_avg[i]
                if (not np.isnan(vol_20d_avg[i]) and vol_20d_avg[i] > 0)
                else 1.0
            )
            vol_trend = _linreg_slope(volumes[max(0, i - 5):i + 1]) if i >= 5 else 0.0

            # ── D. Regime ─────────────────────────────────────────────────────
            ema50_200_ratio = (
                ema50[i] / ema200[i] - 1.0
                if (not np.isnan(ema50[i]) and not np.isnan(ema200[i]) and ema200[i] > 0)
                else 0.0
            )

            window_252 = closes[max(0, i - 252):i + 1]
            hi52       = window_252.max()
            lo52       = window_252.min()
            dist_52w_h = (closes[i] - hi52) / hi52 if hi52 > 0 else 0.0
            dist_52w_l = (closes[i] - lo52) / lo52 if lo52 > 0 else 0.0

            days_since_high = 0
            for j in range(i, max(0, i - 252) - 1, -1):
                if closes[j] >= hi52:
                    days_since_high = i - j
                    break
            days_since_high_norm = days_since_high / 252.0

            # ── E. Cross-Asset ────────────────────────────────────────────────
            spy_ret_1d = spy_ret_5d = 0.0
            vixy_norm  = vixy_change = 0.0
            rel_strength_5d = 0.0

            if spy_closes is not None and spy_index is not None:
                _tz     = spy_index.tz
                dt      = pd.Timestamp(date_val, tz=_tz) if _tz is not None else pd.Timestamp(date_val)
                spy_pos = spy_index.searchsorted(dt, side="right") - 1
                if spy_pos >= 1 and spy_pos < len(spy_closes):
                    spy_ret_1d = spy_closes[spy_pos] / spy_closes[spy_pos - 1] - 1.0
                if spy_pos >= 5 and spy_pos < len(spy_closes):
                    spy_ret_5d = spy_closes[spy_pos] / spy_closes[spy_pos - 5] - 1.0
                rel_strength_5d = (ret_5d - spy_ret_5d) if not np.isnan(ret_5d) else 0.0

            if vixy_closes is not None and vixy_index is not None:
                _tz     = vixy_index.tz
                dt      = pd.Timestamp(date_val, tz=_tz) if _tz is not None else pd.Timestamp(date_val)
                vix_pos = vixy_index.searchsorted(dt, side="right") - 1
                if vix_pos >= 1 and vix_pos < len(vixy_closes):
                    vix_ma20   = vixy_closes[max(0, vix_pos - 20):vix_pos + 1].mean()
                    vixy_norm  = vixy_closes[vix_pos] / (vix_ma20 + 1e-10)
                    vixy_change = vixy_closes[vix_pos] / vixy_closes[vix_pos - 1] - 1.0

            # ── F. Advanced Features ──────────────────────────────────────────

            # F1. Orderflow Proxy: Anteil Up-Bar Volumen an Gesamtvolumen (letzte 5 Tage)
            # Proxy fuer institutionelles Kaufinteresse (keine Intraday-Daten noetig)
            orderflow_proxy = 0.5
            if i >= 4:
                seg_opens  = opens[i - 4:i + 1]
                seg_closes = closes[i - 4:i + 1]
                seg_vols   = volumes[i - 4:i + 1]
                up_vol     = float(np.where(seg_closes >= seg_opens, seg_vols, 0.0).sum())
                tot_vol    = float(seg_vols.sum())
                orderflow_proxy = up_vol / tot_vol if tot_vol > 0 else 0.5

            # F2. VWAP Z-Score: Mean-Reversion Signal
            # Z-Score des Kurses relativ zum 20d VWAP Mittelwert
            vwap_zscore = 0.0
            if i >= 19:
                vwap_win  = vwaps[i - 19:i + 1]
                close_win = closes[i - 19:i + 1]
                vwap_mean = float(vwap_win.mean())
                close_std = float(close_win.std(ddof=1))
                if close_std > 1e-10 and vwap_mean > 0:
                    vwap_zscore = float(
                        np.clip((closes[i] - vwap_mean) / close_std, -3.0, 3.0)
                    )

            # F3. Momentum Quality: Anteil Tage in Trendrichtung (letzte 20 Tage)
            momentum_quality = 0.5
            if i >= 20:
                daily_ret_arr = np.diff(closes[i - 20:i + 1])
                n_arr = len(daily_ret_arr)
                if n_arr > 0:
                    trend_dir = np.sign(ret_21d) if (not np.isnan(ret_21d) and ret_21d != 0) else 1.0
                    if trend_dir >= 0:
                        momentum_quality = float((daily_ret_arr > 0).sum()) / n_arr
                    else:
                        momentum_quality = float((daily_ret_arr < 0).sum()) / n_arr

            # F4 & F5. Sektor-Momentum vs. SPY (5d und 21d)
            sector_rel_5d  = 0.0
            sector_rel_21d = 0.0
            if sector_closes is not None and sector_index is not None:
                _tz_s   = sector_index.tz
                dt_s    = (pd.Timestamp(date_val, tz=_tz_s)
                           if _tz_s is not None else pd.Timestamp(date_val))
                sec_pos = sector_index.searchsorted(dt_s, side="right") - 1

                # SPY 21d Return fuer Normierung vorberechnen
                spy_ret_21d = 0.0
                if spy_closes is not None and spy_index is not None:
                    _tz_spy = spy_index.tz
                    dt_spy  = (pd.Timestamp(date_val, tz=_tz_spy)
                               if _tz_spy is not None else pd.Timestamp(date_val))
                    spy_p   = spy_index.searchsorted(dt_spy, side="right") - 1
                    if spy_p >= 21 and spy_p < len(spy_closes):
                        spy_ret_21d = spy_closes[spy_p] / spy_closes[spy_p - 21] - 1.0

                if sec_pos >= 5 and sec_pos < len(sector_closes):
                    sec_ret_5d    = sector_closes[sec_pos] / sector_closes[sec_pos - 5] - 1.0
                    sector_rel_5d = sec_ret_5d - spy_ret_5d

                if sec_pos >= 21 and sec_pos < len(sector_closes):
                    sec_ret_21d    = sector_closes[sec_pos] / sector_closes[sec_pos - 21] - 1.0
                    sector_rel_21d = sec_ret_21d - spy_ret_21d

            # F6. Volatility Regime: vol_5d / vol_63d
            # > 1.0: Volatilitaet expandiert (Risk-Off Signal)
            # < 1.0: Volatilitaet kontrahiert (stabiles Umfeld)
            vol_regime = 1.0
            if i >= 63:
                rets_63     = np.diff(closes[i - 63:i + 1]) / np.maximum(closes[i - 63:i], 1e-10)
                vol_63d_val = float(rets_63.std(ddof=1)) * np.sqrt(252)
                if not np.isnan(vol_5d) and vol_63d_val > 1e-10:
                    vol_regime = float(np.clip(vol_5d / vol_63d_val, 0.1, 5.0))

            # F7. Market Breadth: % Watchlist-Ticker ueber 50d EMA
            market_breadth_val = float(
                market_breadth_by_date.get(date_val, 0.5)
                if market_breadth_by_date else 0.5
            )

            # F8. Earnings Proximity (Placeholder -- Polygon Earnings-API nicht integriert)
            earnings_proximity = 0.0

            # ── H. Short-spezifische Features (Phase 2.8) ─────────────────────

            # H1. Breakdown: Preis unter 50d-Tief bei hohem Volumen
            short_breakdown = 0.0
            if i >= 50:
                low_50d = closes[max(0, i - 49):i].min()  # exkl. aktueller Bar
                if closes[i] < low_50d and vol_ratio >= 2.0:
                    short_breakdown = 1.0

            # H2. Failed Bounce: Kurzfristige Rally (>2%), aber unter EMA20
            short_failed_bounce = 0.0
            if (not np.isnan(ret_5d) and ret_5d > 0.02
                    and not np.isnan(ema20[i]) and ema20[i] > 0
                    and closes[i] < ema20[i]):
                short_failed_bounce = 1.0

            # H3. Short Pressure: Anteil Down-Tage mit steigendem Vol (letzte 10 Tage)
            short_pressure_10d = 0.0
            if i >= 10:
                seg_c = closes[i - 10:i + 1]
                seg_v = volumes[i - 10:i + 1]
                count_short_pressure = 0
                for k in range(1, 11):
                    if seg_c[k] < seg_c[k - 1] and seg_v[k] > seg_v[k - 1]:
                        count_short_pressure += 1
                short_pressure_10d = count_short_pressure / 10.0

            # H4. VIXY 5d Acceleration (Panik-Beschleunigung)
            vixy_accel_5d = 0.0
            if vixy_closes is not None and vixy_index is not None:
                _tz_vx = vixy_index.tz
                dt_vx  = (pd.Timestamp(date_val, tz=_tz_vx)
                          if _tz_vx is not None else pd.Timestamp(date_val))
                vx_pos = vixy_index.searchsorted(dt_vx, side="right") - 1
                if vx_pos >= 5 and vx_pos < len(vixy_closes):
                    vx_now  = vixy_closes[vx_pos]
                    vx_5ago = vixy_closes[vx_pos - 5]
                    if vx_5ago > 0 and not np.isnan(vx_now) and not np.isnan(vx_5ago):
                        vixy_accel_5d = float(np.clip(vx_now / vx_5ago - 1.0, -1.0, 5.0))

            # H5. Relative Weakness 21d: -(ticker vs SPY), positiv = Underperformer
            spy_ret_21d_h = 0.0
            if spy_closes is not None and spy_index is not None:
                _tz_s21 = spy_index.tz
                dt_s21  = (pd.Timestamp(date_val, tz=_tz_s21)
                           if _tz_s21 is not None else pd.Timestamp(date_val))
                sp21 = spy_index.searchsorted(dt_s21, side="right") - 1
                if sp21 >= 21 and sp21 < len(spy_closes):
                    spy_ret_21d_h = spy_closes[sp21] / spy_closes[sp21 - 21] - 1.0
            rel_weakness_21d = 0.0
            if not np.isnan(ret_21d):
                rel_weakness_21d = float(np.clip(-(ret_21d - spy_ret_21d_h), -1.0, 1.0))

            # ── Volume-Trigger Check (optional) ──────────────────────────────
            if trigger_only:
                is_trigger = (
                    vol_ratio >= 3.5 or
                    (not np.isnan(ret_1d) and abs(ret_1d) >= 0.01)
                )
                if not is_trigger:
                    continue

            rows.append({
                "date":               date_val,
                "symbol":             symbol,
                "price":              price,
                "volume":             volume,
                # A
                "ret_1d":             ret_1d,
                "ret_5d":             ret_5d,
                "ret_21d":            ret_21d,
                "vol_5d":             vol_5d,
                "vol_21d":            vol_21d,
                "atr_14_norm":        atr_14_norm,
                "gap_pct":            gap_pct,
                # B
                "rsi_14":             rsi_14,
                "macd_norm":          macd_norm,
                "macd_hist_norm":     macd_hist_n,
                "bb_width":           bb_w,
                "bb_pos":             bb_p,
                "obv_slope_norm":     obv_slope_norm,
                "vwap_dev":           vwap_dev,
                # C
                "vol_ratio":          vol_ratio,
                "vol_trend_5d":       vol_trend,
                # D
                "ema50_200_ratio":    ema50_200_ratio,
                "dist_52w_high":      dist_52w_h,
                "dist_52w_low":       dist_52w_l,
                "days_since_high_norm": days_since_high_norm,
                # E
                "spy_ret_1d":         spy_ret_1d,
                "spy_ret_5d":         spy_ret_5d,
                "vixy_norm":          vixy_norm,
                "vixy_change_1d":     vixy_change,
                "rel_strength_5d":    rel_strength_5d,
                # F
                "orderflow_proxy":    orderflow_proxy,
                "vwap_zscore":        vwap_zscore,
                "momentum_quality":   momentum_quality,
                "sector_rel_5d":      sector_rel_5d,
                "sector_rel_21d":     sector_rel_21d,
                "vol_regime":         vol_regime,
                "market_breadth":     market_breadth_val,
                "earnings_proximity": earnings_proximity,
                # G. Regime (default 0.25 -- wird spaeter durch HMM-Output ersetzt)
                "regime_bull_prob":     0.25,
                "regime_bear_prob":     0.25,
                "regime_sideways_prob": 0.25,
                "regime_crash_prob":    0.25,
                # H. Short-spezifisch
                "short_breakdown":      short_breakdown,
                "short_failed_bounce":  short_failed_bounce,
                "short_pressure_10d":   short_pressure_10d,
                "vixy_accel_5d":        vixy_accel_5d,
                "rel_weakness_21d":     rel_weakness_21d,
            })

        if not rows:
            return None
        return pd.DataFrame(rows)

    # ── Cache-Verwaltung ──────────────────────────────────────────────────────

    def save_features(self, df: pd.DataFrame, name: str = "features") -> Path:
        """Speichert Feature-Matrix als Parquet."""
        path = FEATURE_CACHE / f"{name}.parquet"
        df.to_parquet(path, index=False)
        return path

    def load_features(self, name: str = "features") -> Optional[pd.DataFrame]:
        """Laedt gecachte Feature-Matrix."""
        path = FEATURE_CACHE / f"{name}.parquet"
        if path.exists():
            return pd.read_parquet(path)
        return None


# ── Stufe 5: Forecast-Feature Injection ──────────────────────────────────────

def inject_forecast_features(
    feature_df:   pd.DataFrame,
    signals_file: str = "signals.json",
    context_file: str = "market_context.json",
) -> pd.DataFrame:
    """
    Befuellt forecast_signal, forecast_confidence und system_iq_score
    aus signals.json und market_context.json.

    Args:
        feature_df:   Feature-DataFrame (muss 'symbol' und 'date' Spalten haben)
        signals_file: Pfad zu signals.json (Opus-Empfehlungen)
        context_file: Pfad zu market_context.json (System-IQ)

    Returns:
        Aktualisierter DataFrame (in-place modifiziert, aber auch zurueckgegeben)
    """
    import json

    df = feature_df.copy()

    # Sicherstellen dass die Spalten vorhanden sind
    for col in ["forecast_signal", "forecast_confidence", "system_iq_score"]:
        if col not in df.columns:
            df[col] = 0.0

    # ── signals.json ────────────────────────────────────────────────────────
    try:
        sig_path = Path(signals_file)
        if sig_path.exists():
            with open(sig_path, "r", encoding="utf-8") as f:
                raw = json.load(f)

            # signals.json kann ein einzelnes Dict oder eine Liste sein
            if isinstance(raw, dict):
                signals = [raw]
            elif isinstance(raw, list):
                signals = raw
            else:
                signals = []

            for sig in signals:
                confidence = float(sig.get("confidence", 0.0))
                confirmed  = bool(sig.get("confirmed", False))

                # Nur validierte Signale einbeziehen
                if not confirmed and confidence < 0.95:
                    continue

                symbol = str(sig.get("symbol", "")).upper()
                action = str(sig.get("action", "")).upper()

                # Forecast-Signal: +1 fuer BUY, -1 fuer SELL
                if action == "BUY":
                    forecast_val = 1.0
                elif action == "SELL":
                    forecast_val = -1.0
                else:
                    forecast_val = 0.0

                # Auf alle Zeilen des Symbols setzen
                mask = df["symbol"].str.upper() == symbol
                if mask.any():
                    df.loc[mask, "forecast_signal"]     = forecast_val
                    df.loc[mask, "forecast_confidence"] = confidence

    except Exception as e:
        import logging
        logging.getLogger(__name__).warning(
            f"[inject_forecast_features] signals.json Fehler: {e}"
        )

    # ── market_context.json ──────────────────────────────────────────────────
    try:
        ctx_path = Path(context_file)
        if ctx_path.exists():
            with open(ctx_path, "r", encoding="utf-8") as f:
                ctx = json.load(f)

            system_iq = float(ctx.get("system_iq", 0.0))
            system_iq = float(np.clip(system_iq, 0.0, 1.0))

            # Datum aus market_context.json extrahieren falls vorhanden
            ctx_date_str = ctx.get("date", None)
            if ctx_date_str:
                try:
                    ctx_date = pd.Timestamp(ctx_date_str).normalize()
                    ctx_date_mask = pd.to_datetime(df["date"]).dt.normalize() == ctx_date
                    df.loc[ctx_date_mask, "system_iq_score"] = system_iq
                except Exception:
                    # Ohne gueltiges Datum: global auf alle Zeilen setzen
                    df["system_iq_score"] = system_iq
            else:
                # Kein Datum: global auf alle Zeilen setzen
                df["system_iq_score"] = system_iq

    except Exception as e:
        import logging
        logging.getLogger(__name__).warning(
            f"[inject_forecast_features] market_context.json Fehler: {e}"
        )

    return df
