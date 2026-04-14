#!/usr/bin/env python3
"""
multi_asset_data.py -- Multi-Asset Daten-Provider fuer Stufe 5
==============================================================
Ladet historische OHLCV-Daten via yfinance fuer:
  Futures: ES=F, NQ=F, GC=F, CL=F
  Forex:   EURUSD=X, GBPUSD=X, USDJPY=X
  Crypto:  BTC-USD, ETH-USD, SOL-USD, XRP-USD, ADA-USD, AVAX-USD, LINK-USD, MATIC-USD

Gibt Daten im gleichen Format wie ticker_bars zurueck (OHLCV DataFrame mit DatetimeIndex).
Asset-Klassen: 0=Stock, 1=Future, 2=Forex, 3=Crypto

Cross-Asset Features (werden in Haupt-DataFrame eingefuegt):
  - gold_usd_corr_20d:  Rollende 20d Korrelation GC=F vs. 1/EURUSD=X (Dollar-Staerke-Proxy)
  - btc_ndx_corr_20d:   Rollende 20d Korrelation BTC-USD vs. NQ=F
  - oil_vix_ratio:      CL=F Close / VIXY Close (normiert auf 20d Mittel)
  - yield_curve_proxy:  TNX (^TNX) via yfinance (10Y Treasury Yield)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

try:
    import yfinance as yf
    _YF_OK = True
except ImportError:
    _YF_OK = False
    print("[multi_asset_data] WARN: yfinance nicht installiert -> pip install yfinance")

logger = logging.getLogger(__name__)

# ── Asset-Klassen-Konstanten ──────────────────────────────────────────────────

ASSET_CLASS_STOCK  = 0
ASSET_CLASS_FUTURE = 1
ASSET_CLASS_FOREX  = 2
ASSET_CLASS_CRYPTO = 3

# ── Symbol-Dictionaries ───────────────────────────────────────────────────────

FUTURES_SYMBOLS = {
    "ES=F": "S&P500 Fut",
    "NQ=F": "Nasdaq Fut",
    "GC=F": "Gold Fut",
    "CL=F": "Oil Fut",
}

FOREX_SYMBOLS = {
    "EURUSD=X": "EUR/USD",
    "GBPUSD=X": "GBP/USD",
    "USDJPY=X": "USD/JPY",
}

CRYPTO_SYMBOLS = {
    "BTC-USD":  "Bitcoin",
    "ETH-USD":  "Ethereum",
    "SOL-USD":  "Solana",
    "XRP-USD":  "Ripple",
    "ADA-USD":  "Cardano",
    "AVAX-USD": "Avalanche",
    "LINK-USD": "Chainlink",
    "MATIC-USD": "Polygon",
}

ASSET_CLASS_MAP: dict[str, int] = {
    **{s: ASSET_CLASS_FUTURE for s in FUTURES_SYMBOLS},
    **{s: ASSET_CLASS_FOREX   for s in FOREX_SYMBOLS},
    **{s: ASSET_CLASS_CRYPTO  for s in CRYPTO_SYMBOLS},
}

ALL_SYMBOLS = list(FUTURES_SYMBOLS) + list(FOREX_SYMBOLS) + list(CRYPTO_SYMBOLS)


# ── Hilfsfunktionen ──────────────────────────────────────────────────────────

def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalisiert Spaltenname zu lowercase, entfernt Timezone, normalisiert Index."""
    df = df.copy()
    df.columns = [c.lower() for c in df.columns]

    # Stelle sicher dass die richtigen Spalten vorhanden sind
    col_map = {}
    for col in df.columns:
        lc = col.lower()
        if lc in ("open", "high", "low", "close", "volume"):
            col_map[col] = lc
        elif "open" in lc:
            col_map[col] = "open"
        elif "high" in lc:
            col_map[col] = "high"
        elif "low" in lc:
            col_map[col] = "low"
        elif "close" in lc or "adj" in lc:
            col_map[col] = "close"
        elif "vol" in lc:
            col_map[col] = "volume"
    df = df.rename(columns=col_map)

    # Nur OHLCV behalten
    keep = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
    df = df[keep]

    # volume auffuellen falls nicht vorhanden (Forex hat kein echtes Volume)
    if "volume" not in df.columns:
        df["volume"] = 0.0

    # Timezone entfernen und auf Tage normalisieren
    if hasattr(df.index, "tz") and df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index = pd.DatetimeIndex(df.index).normalize()

    # Nur Tage mit gueltigen Close-Werten behalten
    if "close" in df.columns:
        df = df[df["close"].notna() & (df["close"] > 0)]

    return df


def _download_single(symbol: str, start: str, end: str) -> Optional[pd.DataFrame]:
    """Laedt einen einzelnen Ticker via yfinance."""
    if not _YF_OK:
        return None
    try:
        raw = yf.download(symbol, start=start, end=end, progress=False, auto_adjust=True)
        if raw is None or raw.empty:
            return None

        # yfinance gibt manchmal MultiIndex-Spalten zurueck
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)

        df = _normalize_df(raw)
        if df.empty:
            return None
        return df
    except Exception as e:
        logger.warning(f"[multi_asset_data] Download-Fehler {symbol}: {e}")
        return None


# ── Haupt-Klasse ─────────────────────────────────────────────────────────────

class MultiAssetDataLoader:
    """
    Laedt und cached Multi-Asset OHLCV-Daten fuer Stufe 5 RL-Training.
    """

    def __init__(self, cache_dir: str = "data_cache/multi_asset"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ── Cache-Hilfsmethoden ──────────────────────────────────────────────────

    def _cache_path(self, symbol: str, start: str, end: str) -> Path:
        safe_sym = symbol.replace("/", "_").replace("=", "_").replace("^", "_")
        return self.cache_dir / f"{safe_sym}_{start}_{end}.parquet"

    def _load_cache(self, symbol: str, start: str, end: str) -> Optional[pd.DataFrame]:
        p = self._cache_path(symbol, start, end)
        if p.exists():
            try:
                df = pd.read_parquet(p)
                logger.debug(f"[multi_asset_data] Cache-Hit: {symbol}")
                return df
            except Exception as e:
                logger.warning(f"[multi_asset_data] Cache-Lesefehler {symbol}: {e}")
        return None

    def _save_cache(self, symbol: str, start: str, end: str, df: pd.DataFrame) -> None:
        p = self._cache_path(symbol, start, end)
        try:
            df.to_parquet(p)
        except Exception as e:
            logger.warning(f"[multi_asset_data] Cache-Schreibfehler {symbol}: {e}")

    # ── Laden ────────────────────────────────────────────────────────────────

    def load_all(
        self,
        start: str,
        end: str,
        cache_dir: str = "data_cache/multi_asset",
    ) -> dict[str, pd.DataFrame]:
        """
        Laedt alle Multi-Asset-Daten (Futures + Forex + Crypto) via yfinance.

        Args:
            start:     Startdatum (YYYY-MM-DD)
            end:       Enddatum   (YYYY-MM-DD)
            cache_dir: Cache-Verzeichnis (ueberschreibt __init__-Wert)

        Returns:
            {symbol: OHLCV_DataFrame} -- Nur Symbole fuer die Daten vorhanden sind.
        """
        if cache_dir != "data_cache/multi_asset":
            self.cache_dir = Path(cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        result: dict[str, pd.DataFrame] = {}

        symbols_to_load = list(ALL_SYMBOLS)

        for symbol in symbols_to_load:
            # MATIC-USD Fallback: Polygon wurde zu POL-USD umbenannt
            candidates = [symbol]
            if symbol == "MATIC-USD":
                candidates = ["MATIC-USD", "POL-USD"]

            for candidate in candidates:
                df = self._load_cache(candidate, start, end)
                if df is None:
                    df = _download_single(candidate, start, end)
                    if df is not None and not df.empty:
                        self._save_cache(candidate, start, end, df)

                if df is not None and not df.empty:
                    # Speichere unter dem Original-Symbolnamen wenn wir Fallback verwendet haben
                    store_key = symbol
                    result[store_key] = df
                    if candidate != symbol:
                        logger.info(f"[multi_asset_data] {symbol} -> Fallback {candidate} OK")
                    break
            else:
                logger.warning(f"[multi_asset_data] Keine Daten fuer {symbol} ({start} - {end})")

        logger.info(f"[multi_asset_data] Geladen: {len(result)}/{len(symbols_to_load)} Symbole")
        return result

    def load_symbol(self, symbol: str, start: str, end: str) -> Optional[pd.DataFrame]:
        """Laedt einen einzelnen Ticker mit Cache."""
        df = self._load_cache(symbol, start, end)
        if df is None:
            df = _download_single(symbol, start, end)
            if df is not None and not df.empty:
                self._save_cache(symbol, start, end, df)
        return df

    # ── Cross-Asset Features ─────────────────────────────────────────────────

    def compute_cross_asset_features(
        self,
        ticker_bars: dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        """
        Berechnet Cross-Asset-Features aus dem kombinierten Bar-Dictionary.

        Args:
            ticker_bars: Kombiniertes {symbol: OHLCV_df} Dictionary
                         (muss GC=F, EURUSD=X, BTC-USD, NQ=F, CL=F enthalten)

        Returns:
            DataFrame mit DatetimeIndex und Spalten:
              gold_usd_corr_20d, btc_ndx_corr_20d, oil_vix_ratio, yield_curve_proxy
        """
        # Hilfsfunktion: Close-Serie aus ticker_bars extrahieren, auf gemeinsamen Index ausrichten
        def get_close(sym: str) -> Optional[pd.Series]:
            df = ticker_bars.get(sym)
            if df is None or df.empty or "close" not in df.columns:
                return None
            s = df["close"].copy()
            s.index = pd.DatetimeIndex(s.index).normalize()
            if hasattr(s.index, "tz") and s.index.tz is not None:
                s.index = s.index.tz_localize(None)
            return s

        gc_close     = get_close("GC=F")
        eurusd_close = get_close("EURUSD=X")
        btc_close    = get_close("BTC-USD")
        nq_close     = get_close("NQ=F")
        cl_close     = get_close("CL=F")

        # VIXY aus ticker_bars falls vorhanden (fuer oil_vix_ratio)
        vixy_close = get_close("VIXY")

        # 10Y Treasury Yield separat laden (wird nicht im Standard-Dict behalten)
        tnx_close = get_close("^TNX")
        if tnx_close is None:
            # Versuche direkten Download falls nicht im Dict
            if _YF_OK:
                try:
                    tnx_start = "2000-01-01"
                    # Wir nutzen den zeitlichen Bereich aus gc_close falls vorhanden
                    if gc_close is not None and len(gc_close) > 0:
                        tnx_start = str(gc_close.index.min().date())
                    tnx_raw = yf.download("^TNX", start=tnx_start, progress=False, auto_adjust=True)
                    if tnx_raw is not None and not tnx_raw.empty:
                        if isinstance(tnx_raw.columns, pd.MultiIndex):
                            tnx_raw.columns = tnx_raw.columns.get_level_values(0)
                        tnx_raw.columns = [c.lower() for c in tnx_raw.columns]
                        if "close" in tnx_raw.columns:
                            tnx_close = tnx_raw["close"]
                            tnx_close.index = pd.DatetimeIndex(tnx_close.index).normalize()
                            if hasattr(tnx_close.index, "tz") and tnx_close.index.tz is not None:
                                tnx_close.index = tnx_close.index.tz_localize(None)
                except Exception as e:
                    logger.warning(f"[multi_asset_data] TNX-Download-Fehler: {e}")

        # Gemeinsamen Datums-Index aufbauen (Schnittmenge aller verfuegbaren Serien)
        index_sets = [s.index for s in [gc_close, eurusd_close, btc_close, nq_close] if s is not None]
        if not index_sets:
            logger.warning("[multi_asset_data] Keine Basis-Serien fuer Cross-Asset-Features verfuegbar")
            return pd.DataFrame(columns=["gold_usd_corr_20d", "btc_ndx_corr_20d",
                                         "oil_vix_ratio", "yield_curve_proxy"])

        # Union aller verfuegbaren Daten (nicht Schnittmenge), forward-fill fehlende Werte
        all_dates = index_sets[0]
        for idx in index_sets[1:]:
            all_dates = all_dates.union(idx)
        all_dates = all_dates.sort_values()

        def reindex_ffill(s: Optional[pd.Series]) -> pd.Series:
            if s is None:
                return pd.Series(np.nan, index=all_dates)
            return s.reindex(all_dates).ffill()

        gc_s     = reindex_ffill(gc_close)
        eurusd_s = reindex_ffill(eurusd_close)
        btc_s    = reindex_ffill(btc_close)
        nq_s     = reindex_ffill(nq_close)
        cl_s     = reindex_ffill(cl_close)
        vixy_s   = reindex_ffill(vixy_close)
        tnx_s    = reindex_ffill(tnx_close)

        result_df = pd.DataFrame(index=all_dates)

        # 1. gold_usd_corr_20d: Rollende 20d Korrelation GC=F vs. 1/EURUSD (Dollar-Staerke)
        if not gc_s.isna().all() and not eurusd_s.isna().all():
            dxy_proxy = 1.0 / eurusd_s.replace(0, np.nan)
            result_df["gold_usd_corr_20d"] = gc_s.rolling(20).corr(dxy_proxy)
        else:
            result_df["gold_usd_corr_20d"] = 0.0

        # 2. btc_ndx_corr_20d: Rollende 20d Korrelation BTC-USD vs. NQ=F
        if not btc_s.isna().all() and not nq_s.isna().all():
            result_df["btc_ndx_corr_20d"] = btc_s.rolling(20).corr(nq_s)
        else:
            result_df["btc_ndx_corr_20d"] = 0.0

        # 3. oil_vix_ratio: CL=F Close / VIXY Close (normiert auf 20d Mittel)
        if not cl_s.isna().all() and not vixy_s.isna().all():
            raw_ratio = cl_s / vixy_s.replace(0, np.nan)
            ma20 = raw_ratio.rolling(20).mean()
            result_df["oil_vix_ratio"] = (raw_ratio / ma20.replace(0, np.nan)).fillna(1.0)
        elif not cl_s.isna().all():
            # Kein VIXY: normiere Oil auf eigenen 20d-Schnitt
            ma20 = cl_s.rolling(20).mean()
            result_df["oil_vix_ratio"] = (cl_s / ma20.replace(0, np.nan)).fillna(1.0)
        else:
            result_df["oil_vix_ratio"] = 1.0

        # 4. yield_curve_proxy: TNX (10Y Treasury Yield)
        if not tnx_s.isna().all():
            result_df["yield_curve_proxy"] = tnx_s
        else:
            result_df["yield_curve_proxy"] = 0.0

        # NaN durch 0 auffuellen (erste 20 Tage wegen Rolling-Window)
        result_df = result_df.fillna(0.0)

        return result_df

    # ── Asset-Klasse ─────────────────────────────────────────────────────────

    @staticmethod
    def get_asset_class(symbol: str) -> int:
        """
        Gibt Asset-Klasse zurueck: 0=Stock, 1=Future, 2=Forex, 3=Crypto.
        Unbekannte Symbole werden als Stock (0) behandelt.
        """
        return ASSET_CLASS_MAP.get(symbol, ASSET_CLASS_STOCK)

    # ── Trading-Hours-Maske ───────────────────────────────────────────────────

    @staticmethod
    def get_trading_hours_mask(symbol: str, dates: pd.DatetimeIndex) -> np.ndarray:
        """
        Gibt boolean-Array zurueck -- True wenn das Asset an diesem Datum handelt.

        Regeln:
          Stock  (0): Nur Wochentage (Mo-Fr)
          Future (1): Wochentage + Samstag (ausser So)
          Forex  (2): Nur Wochentage
          Crypto (3): Immer True (7 Tage; yfinance gibt Daily bars = immer True)
        """
        ac = ASSET_CLASS_MAP.get(symbol, ASSET_CLASS_STOCK)
        dow = np.asarray(dates.dayofweek)  # 0=Mo, 6=So -- immer numpy array

        if ac == ASSET_CLASS_CRYPTO:
            return np.ones(len(dates), dtype=bool)
        elif ac == ASSET_CLASS_FUTURE:
            # Futures handeln Mo-Sa (Sa = 5), kein Sonntag (6)
            return (dow != 6).astype(bool)
        else:
            # Stock und Forex: nur Wochentage (Mo-Fr)
            return (dow < 5).astype(bool)
