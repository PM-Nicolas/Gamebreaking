#!/usr/bin/env python3
"""
intraday_data.py -- Intraday-Daten Provider (5min / 15min)
==========================================================
Ladet historische OHLCV Intraday-Bars:
  Aktien/Futures  ->  5-Minuten Bars via Alpaca (Fallback: Polygon)
  Crypto          -> 15-Minuten Bars via yfinance

Alpaca Free-Tier bietet bis zu 5 Jahre historische Minute-Daten fuer US-Aktien.
yfinance liefert 15min Crypto-Daten (60 Tage kostenlos, kein Key noetig).

Env-Variablen:
  ALPACA_API_KEY     -- Alpaca API Key (https://alpaca.markets)
  ALPACA_SECRET_KEY  -- Alpaca Secret Key
  POLYGON_API_KEY    -- Polygon Fallback (optional)

Cache: data_cache/intraday/<SYMBOL>/<resolution>_<start>_<end>.parquet
"""

from __future__ import annotations

import os
import logging
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Alpaca Imports (optional) ─────────────────────────────────────────────────

_ALPACA_PY_OK = False
_ALPACA_TRADE_OK = False

try:
    from alpaca.data.historical import StockHistoricalDataClient, CryptoHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest, CryptoBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    from alpaca.data.enums import Adjustment
    _ALPACA_PY_OK = True
except ImportError:
    pass

if not _ALPACA_PY_OK:
    try:
        import alpaca_trade_api as tradeapi
        _ALPACA_TRADE_OK = True
    except ImportError:
        pass

try:
    import yfinance as yf
    _YF_OK = True
except ImportError:
    _YF_OK = False
    logger.warning("[intraday_data] yfinance nicht installiert -> pip install yfinance")

# ── Konstanten ────────────────────────────────────────────────────────────────

BAR_MINUTES_STOCK  = 5    # 5min fuer Aktien und Futures
BAR_MINUTES_CRYPTO = 15   # 15min fuer Crypto
BARS_PER_DAY_STOCK = 78   # US-Markt: 9:30-16:00 = 6.5h * 12 = 78 Bars
BARS_PER_DAY_CRYPTO = 96  # 24h / 15min = 96 Bars

CACHE_DIR = Path("data_cache/intraday")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CACHE_TTL_HOURS = 24   # Cache ist 24 Stunden gueltig

# Asset-Klassen (aus multi_asset_data)
_CRYPTO_SUFFIXES = ("-USD", "-USDT", "-BTC")
_FUTURES_SUFFIXES = ("=F",)
_FOREX_SUFFIXES = ("=X",)

EMPTY_COLS = ["open", "high", "low", "close", "volume"]


# ── Intraday Data Loader ──────────────────────────────────────────────────────

class IntradayDataLoader:
    """
    Laedt und cached Intraday-OHLCV-Bars fuer Aktien, Futures und Crypto.

    Prioritaet:
      Aktien  -> Alpaca (alpaca-py oder alpaca-trade-api) -> yfinance
      Futures -> yfinance -> Alpaca
      Crypto  -> yfinance (15min, 59-Tage-Chunks)
    """

    def __init__(self):
        self._alpaca_key    = os.getenv("ALPACA_API_KEY", "")
        self._alpaca_secret = os.getenv("ALPACA_SECRET_KEY", "")
        self._polygon_key   = os.getenv("POLYGON_API_KEY", "")

        # Alpaca-py Client (lazy init)
        self._alpaca_client = None

    # ── Public API ────────────────────────────────────────────────────────────

    def load_stock_bars(
        self,
        symbols: List[str],
        start:   str,
        end:     str,
    ) -> Dict[str, pd.DataFrame]:
        """
        Laedt 5-Minuten-Bars fuer Aktien-Symbole.

        Quellen (nach Prioritaet):
          1. Alpaca via alpaca-py
          2. Alpaca via alpaca-trade-api
          3. yfinance (nur letzte 60 Tage)

        Returns:
          {symbol: DataFrame mit OHLCV, DatetimeIndex (tz-naive UTC)}
        """
        result: Dict[str, pd.DataFrame] = {}

        if _ALPACA_PY_OK and self._alpaca_key:
            result = self._load_stock_alpaca_py(symbols, start, end)
        elif _ALPACA_TRADE_OK and self._alpaca_key:
            result = self._load_stock_alpaca_trade(symbols, start, end)

        # Fallback: yfinance fuer fehlende Symbole
        missing = [s for s in symbols if s not in result or result[s].empty]
        if missing and _YF_OK:
            logger.info(f"  [intraday] yfinance Fallback fuer {len(missing)} Symbole (max 60 Tage)")
            for sym in missing:
                try:
                    cache = self._cache_path(sym, "5min", start, end)
                    if self._cache_valid(cache):
                        result[sym] = pd.read_parquet(cache)
                        continue
                    raw = yf.download(sym, start=start, end=end,
                                      interval="5m", progress=False, auto_adjust=True)
                    df = self._normalize_bars(raw)
                    if not df.empty:
                        cache.parent.mkdir(parents=True, exist_ok=True)
                        df.to_parquet(cache)
                    result[sym] = df
                except Exception as e:
                    logger.warning(f"  [intraday] yfinance 5min {sym}: {e}")
                    result[sym] = pd.DataFrame(columns=EMPTY_COLS)

        # Leere DataFrames fuer nicht geladene Symbole
        for sym in symbols:
            if sym not in result:
                result[sym] = pd.DataFrame(columns=EMPTY_COLS)

        return result

    # ── Symbol-Konvertierung BTC-USD -> BTC/USD (Alpaca Crypto Format) ──────────

    @staticmethod
    def _to_alpaca_crypto(symbol: str) -> str:
        """BTC-USD -> BTC/USD fuer Alpaca Crypto API."""
        if "-" in symbol and symbol.endswith("-USD"):
            return symbol.replace("-USD", "/USD")
        return symbol

    def load_crypto_bars(
        self,
        symbols: List[str],
        start:   str,
        end:     str,
    ) -> Dict[str, pd.DataFrame]:
        """
        Laedt 15-Minuten-Bars fuer Crypto-Symbole.
        Quellen (nach Prioritaet):
          1. Alpaca CryptoHistoricalDataClient (volle History, kein Limit)
          2. yfinance 15min (Fallback, nur letzte 60 Tage)

        Returns:
          {symbol: DataFrame mit OHLCV, DatetimeIndex (tz-naive UTC)}
        """
        result: Dict[str, pd.DataFrame] = {}

        # Versuch 1: Alpaca Crypto (empfohlen fuer historische Daten)
        if _ALPACA_PY_OK and self._alpaca_key:
            result = self._load_crypto_alpaca_py(symbols, start, end)

        # Versuch 2: yfinance Fallback fuer fehlende Symbole
        missing = [s for s in symbols if s not in result or result[s].empty]
        if missing:
            yf_result = self._load_crypto_yfinance(missing, start, end)
            for sym in missing:
                if sym in yf_result and not yf_result[sym].empty:
                    result[sym] = yf_result[sym]

        for sym in symbols:
            if sym not in result:
                result[sym] = pd.DataFrame(columns=EMPTY_COLS)
        return result

    def _load_crypto_alpaca_py(
        self,
        symbols: List[str],
        start:   str,
        end:     str,
    ) -> Dict[str, pd.DataFrame]:
        """Laedt 15min Crypto-Bars via Alpaca CryptoHistoricalDataClient."""
        result: Dict[str, pd.DataFrame] = {}
        try:
            client = CryptoHistoricalDataClient(
                api_key=self._alpaca_key,
                secret_key=self._alpaca_secret,
            )
        except Exception as e:
            logger.warning(f"  [intraday] Alpaca Crypto Client-Init: {e}")
            return result

        chunks = self._chunk_date_range(start, end, chunk_days=90)

        for sym in symbols:
            alpaca_sym = self._to_alpaca_crypto(sym)
            cache = self._cache_path(sym, "15min_alpaca", start, end)
            if self._cache_valid(cache):
                try:
                    result[sym] = pd.read_parquet(cache)
                    continue
                except Exception:
                    pass

            frames = []
            try:
                for chunk_start, chunk_end in chunks:
                    try:
                        req = CryptoBarsRequest(
                            symbol_or_symbols=alpaca_sym,
                            timeframe=TimeFrame(15, TimeFrameUnit.Minute),
                            start=datetime.strptime(chunk_start, "%Y-%m-%d"),
                            end=datetime.strptime(chunk_end, "%Y-%m-%d"),
                        )
                        bars = client.get_crypto_bars(req)
                        df_raw = bars.df if hasattr(bars, "df") else None
                        if df_raw is not None and not df_raw.empty:
                            if isinstance(df_raw.index, pd.MultiIndex):
                                lvl0 = df_raw.index.get_level_values(0)
                                if alpaca_sym in lvl0:
                                    df_raw = df_raw.loc[alpaca_sym]
                            frames.append(self._normalize_bars(df_raw))
                    except Exception as e:
                        logger.debug(f"  [intraday] Alpaca Crypto Chunk {sym} "
                                     f"{chunk_start}-{chunk_end}: {e}")

                if frames:
                    df = pd.concat(frames).sort_index()
                    df = df[~df.index.duplicated(keep="last")]
                    df = df.dropna(subset=["close"])
                    logger.info(f"  [intraday] Alpaca Crypto {sym}: {len(df)} Bars")
                else:
                    df = pd.DataFrame(columns=EMPTY_COLS)
                    logger.warning(f"  [intraday] Alpaca Crypto {sym}: keine Daten")

                cache.parent.mkdir(parents=True, exist_ok=True)
                df.to_parquet(cache)
                result[sym] = df

            except Exception as e:
                logger.warning(f"  [intraday] Alpaca Crypto {sym}: {e}")
                result[sym] = pd.DataFrame(columns=EMPTY_COLS)

        return result

    def _load_crypto_yfinance(
        self,
        symbols: List[str],
        start:   str,
        end:     str,
    ) -> Dict[str, pd.DataFrame]:
        """Laedt 15min Crypto-Bars via yfinance (nur letzte 60 Tage)."""
        result: Dict[str, pd.DataFrame] = {}
        if not _YF_OK:
            return result

        for sym in symbols:
            cache = self._cache_path(sym, "15min", start, end)
            if self._cache_valid(cache):
                try:
                    result[sym] = pd.read_parquet(cache)
                    continue
                except Exception:
                    pass

            try:
                chunks = self._chunk_date_range(start, end, chunk_days=59)
                frames = []
                for chunk_start, chunk_end in chunks:
                    try:
                        raw = yf.download(
                            sym,
                            start=chunk_start,
                            end=chunk_end,
                            interval="15m",
                            progress=False,
                            auto_adjust=True,
                        )
                        df_chunk = self._normalize_bars(raw)
                        if not df_chunk.empty:
                            frames.append(df_chunk)
                        # Kurze Pause um yfinance nicht zu ueberlasten
                        time.sleep(0.2)
                    except Exception as e:
                        logger.warning(f"  [intraday] yfinance 15min Chunk {sym} "
                                       f"{chunk_start}-{chunk_end}: {e}")

                if frames:
                    df = pd.concat(frames).sort_index()
                    df = df[~df.index.duplicated(keep="last")]
                    df = df.dropna(subset=["close"])
                else:
                    df = pd.DataFrame(columns=EMPTY_COLS)

                cache.parent.mkdir(parents=True, exist_ok=True)
                df.to_parquet(cache)
                result[sym] = df

            except Exception as e:
                logger.warning(f"  [intraday] Crypto-Bars {sym} fehlgeschlagen: {e}")
                result[sym] = pd.DataFrame(columns=EMPTY_COLS)

        return result

    def _load_futures_polygon(
        self,
        symbols: List[str],
        start:   str,
        end:     str,
    ) -> Dict[str, pd.DataFrame]:
        """
        Laedt 5min Futures-Bars via Polygon.io (erfordert POLYGON_API_KEY).
        Polygon-Futures-Ticker: I:ESM24, O:ES, X:BTCUSD etc.
        Fuer Standard-yfinance Futures-Symbole (ES=F) wird direkt der Polygon-
        Aggregates-Endpunkt verwendet mit dem Ticker ohne '=F'.
        """
        result: Dict[str, pd.DataFrame] = {}
        if not self._polygon_key:
            return result

        import requests as _req

        # yfinance Symbol (ES=F) -> Polygon Futures Ticker (versuche direkt und mit I:-Prefix)
        def _to_polygon_ticker(sym: str) -> List[str]:
            base = sym.replace("=F", "")
            return [f"I:{base}", base]

        base_url = "https://api.polygon.io/v2/aggs/ticker"
        chunks = self._chunk_date_range(start, end, chunk_days=90)

        for sym in symbols:
            cache = self._cache_path(sym, "5min_poly", start, end)
            if self._cache_valid(cache):
                try:
                    result[sym] = pd.read_parquet(cache)
                    continue
                except Exception:
                    pass

            frames = []
            polygon_tickers = _to_polygon_ticker(sym)

            for poly_ticker in polygon_tickers:
                if frames:
                    break
                for chunk_start, chunk_end in chunks:
                    try:
                        url = (f"{base_url}/{poly_ticker}/range/5/minute/"
                               f"{chunk_start}/{chunk_end}")
                        resp = _req.get(url, params={
                            "adjusted": "true",
                            "sort": "asc",
                            "limit": 50000,
                            "apiKey": self._polygon_key,
                        }, timeout=30)
                        if resp.status_code == 200:
                            data = resp.json().get("results", [])
                            if data:
                                df_chunk = pd.DataFrame(data)
                                df_chunk["timestamp"] = pd.to_datetime(
                                    df_chunk["t"], unit="ms", utc=True
                                ).dt.tz_localize(None)
                                df_chunk = df_chunk.rename(columns={
                                    "o": "open", "h": "high", "l": "low",
                                    "c": "close", "v": "volume",
                                })
                                df_chunk = df_chunk.set_index("timestamp")[
                                    ["open", "high", "low", "close", "volume"]
                                ]
                                frames.append(df_chunk)
                        time.sleep(0.15)
                    except Exception as e:
                        logger.debug(f"  [intraday] Polygon Futures {poly_ticker} "
                                     f"{chunk_start}-{chunk_end}: {e}")

            if frames:
                df = pd.concat(frames).sort_index()
                df = df[~df.index.duplicated(keep="last")]
                df = df.dropna(subset=["close"])
                logger.info(f"  [intraday] Polygon Futures {sym}: {len(df)} Bars")
            else:
                df = pd.DataFrame(columns=EMPTY_COLS)

            cache.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cache)
            result[sym] = df

        return result

    def load_futures_bars(
        self,
        symbols: List[str],
        start:   str,
        end:     str,
    ) -> Dict[str, pd.DataFrame]:
        """
        Laedt 5-Minuten-Bars fuer Futures via yfinance (Fallback: Alpaca).

        Returns:
          {symbol: DataFrame mit OHLCV, DatetimeIndex (tz-naive UTC)}
        """
        result: Dict[str, pd.DataFrame] = {}

        for sym in symbols:
            cache = self._cache_path(sym, "5min_fut", start, end)
            if self._cache_valid(cache):
                try:
                    result[sym] = pd.read_parquet(cache)
                    continue
                except Exception:
                    pass

            df = pd.DataFrame(columns=EMPTY_COLS)

            # Versuch 1: Polygon (volle historische Daten, wenn Key vorhanden)
            if self._polygon_key:
                try:
                    poly_res = self._load_futures_polygon([sym], start, end)
                    df = poly_res.get(sym, pd.DataFrame(columns=EMPTY_COLS))
                except Exception as e:
                    logger.warning(f"  [intraday] Polygon Futures {sym}: {e}")

            # Versuch 2: Alpaca (als Fallback falls kein Polygon-Key)
            if df.empty and _ALPACA_PY_OK and self._alpaca_key:
                try:
                    res = self._load_stock_alpaca_py([sym], start, end)
                    df = res.get(sym, pd.DataFrame(columns=EMPTY_COLS))
                except Exception as e:
                    logger.warning(f"  [intraday] Alpaca 5min Futures {sym}: {e}")

            # Versuch 3: yfinance (nur letzte 60 Tage)
            if df.empty and _YF_OK:
                try:
                    raw = yf.download(sym, start=start, end=end,
                                      interval="5m", progress=False, auto_adjust=True)
                    df = self._normalize_bars(raw)
                except Exception as e:
                    logger.debug(f"  [intraday] yfinance 5min Futures {sym}: {e}")

            cache.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cache)
            result[sym] = df

        return result

    def load_all_intraday(
        self,
        ticker_bars_daily:   Dict[str, pd.DataFrame],
        multi_asset_symbols: List[str],
        start:               str,
        end:                 str,
    ) -> Dict[str, pd.DataFrame]:
        """
        Laedt Intraday-Bars fuer alle Symbole und routet nach Asset-Klasse.

        Args:
          ticker_bars_daily:   {symbol: daily_df} -- bestehende Aktien-Bars
          multi_asset_symbols: Liste aus multi_asset_data (Futures/Forex/Crypto)
          start, end:          Zeitraum 'YYYY-MM-DD'

        Returns:
          {symbol: intraday_df (5min oder 15min)}
        """
        result: Dict[str, pd.DataFrame] = {}

        # Asset-Klassen bestimmen
        try:
            from multi_asset_data import ASSET_CLASS_MAP as MA_CLASS_MAP
        except ImportError:
            MA_CLASS_MAP = {}

        # Symbole kategorisieren
        stock_syms:   List[str] = []
        future_syms:  List[str] = []
        crypto_syms:  List[str] = []

        all_symbols = list(ticker_bars_daily.keys()) + [
            s for s in multi_asset_symbols if s not in ticker_bars_daily
        ]

        for sym in all_symbols:
            ac = MA_CLASS_MAP.get(sym, self._guess_asset_class(sym))
            if ac == 3:
                crypto_syms.append(sym)
            elif ac == 1:
                future_syms.append(sym)
            else:
                stock_syms.append(sym)  # Stocks und Forex als Stock-Bars

        logger.info(f"  [intraday] Lade: {len(stock_syms)} Aktien, "
                    f"{len(future_syms)} Futures, {len(crypto_syms)} Crypto")

        if stock_syms:
            bars = self.load_stock_bars(stock_syms, start, end)
            result.update(bars)
            loaded = sum(1 for df in bars.values() if not df.empty)
            logger.info(f"  [intraday] Aktien: {loaded}/{len(stock_syms)} geladen")

        if future_syms:
            bars = self.load_futures_bars(future_syms, start, end)
            result.update(bars)
            loaded = sum(1 for df in bars.values() if not df.empty)
            logger.info(f"  [intraday] Futures: {loaded}/{len(future_syms)} geladen")

        if crypto_syms:
            bars = self.load_crypto_bars(crypto_syms, start, end)
            result.update(bars)
            loaded = sum(1 for df in bars.values() if not df.empty)
            logger.info(f"  [intraday] Crypto: {loaded}/{len(crypto_syms)} geladen")

        # Warnings fuer leere Symbole
        for sym, df in result.items():
            if df.empty:
                logger.warning(f"  [intraday] WARN: Keine Intraday-Daten fuer {sym}")

        return result

    # ── Normalisierung ────────────────────────────────────────────────────────

    def _normalize_bars(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalisiert einen rohen DataFrame auf einheitliches Format:
          - Spaltennamen lowercase
          - DatetimeIndex, tz-naive (UTC-normalisiert)
          - Pflicht-Spalten: open, high, low, close, volume
          - NaN-Rows (close) entfernt
          - Nach Index sortiert
        """
        if df is None or df.empty:
            return pd.DataFrame(columns=EMPTY_COLS)

        df = df.copy()

        # MultiIndex Spalten (yfinance 0.2+)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Lowercase
        df.columns = [str(c).lower() for c in df.columns]

        # DatetimeIndex sicherstellen
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)

        # Zeitzone entfernen (UTC-normalisiert)
        if df.index.tzinfo is not None:
            df.index = df.index.tz_convert("UTC").tz_localize(None)

        # Pflicht-Spalten mit 0 auffuellen wenn fehlend
        for col in EMPTY_COLS:
            if col not in df.columns:
                df[col] = 0.0

        # Nur relevante Spalten behalten
        df = df[EMPTY_COLS]

        # NaN in close entfernen
        df = df.dropna(subset=["close"])

        # Sortieren
        df = df.sort_index()

        return df

    # ── Alpaca Backends ───────────────────────────────────────────────────────

    def _load_stock_alpaca_py(
        self,
        symbols: List[str],
        start:   str,
        end:     str,
    ) -> Dict[str, pd.DataFrame]:
        """Laedt 5min-Bars via alpaca-py (StockHistoricalDataClient)."""
        result: Dict[str, pd.DataFrame] = {}

        try:
            client = StockHistoricalDataClient(
                api_key=self._alpaca_key,
                secret_key=self._alpaca_secret,
            )
        except Exception as e:
            logger.warning(f"  [intraday] Alpaca-py Client-Init fehlgeschlagen: {e}")
            return result

        # Batches von 3 Monaten wegen Timeout-Limits
        chunks = self._chunk_date_range(start, end, chunk_days=90)

        for sym in symbols:
            cache = self._cache_path(sym, "5min", start, end)
            if self._cache_valid(cache):
                try:
                    result[sym] = pd.read_parquet(cache)
                    continue
                except Exception:
                    pass

            frames = []
            try:
                for chunk_start, chunk_end in chunks:
                    try:
                        req = StockBarsRequest(
                            symbol_or_symbols=sym,
                            timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                            start=datetime.strptime(chunk_start, "%Y-%m-%d"),
                            end=datetime.strptime(chunk_end, "%Y-%m-%d"),
                            adjustment=Adjustment.SPLIT,  # Split-bereinigt (verhindert Fake-Returns)
                        )
                        bars = client.get_stock_bars(req)
                        df_raw = bars.df if hasattr(bars, "df") else bars.data.get(sym)
                        if df_raw is not None and not df_raw.empty:
                            # Bei multi-symbol response: Level 0 = symbol
                            if isinstance(df_raw.index, pd.MultiIndex):
                                if sym in df_raw.index.get_level_values(0):
                                    df_raw = df_raw.loc[sym]
                            frames.append(self._normalize_bars(df_raw))
                    except Exception as e:
                        logger.debug(f"  [intraday] Alpaca-py Chunk {sym} "
                                     f"{chunk_start}-{chunk_end}: {e}")

                if frames:
                    df = pd.concat(frames).sort_index()
                    df = df[~df.index.duplicated(keep="last")]
                    df = df.dropna(subset=["close"])
                else:
                    df = pd.DataFrame(columns=EMPTY_COLS)

                cache.parent.mkdir(parents=True, exist_ok=True)
                df.to_parquet(cache)
                result[sym] = df

            except Exception as e:
                logger.warning(f"  [intraday] Alpaca-py {sym}: {e}")
                result[sym] = pd.DataFrame(columns=EMPTY_COLS)

        return result

    def _load_stock_alpaca_trade(
        self,
        symbols: List[str],
        start:   str,
        end:     str,
    ) -> Dict[str, pd.DataFrame]:
        """Laedt 5min-Bars via alpaca-trade-api (Legacy)."""
        result: Dict[str, pd.DataFrame] = {}

        try:
            api = tradeapi.REST(
                key_id=self._alpaca_key,
                secret_key=self._alpaca_secret,
                base_url="https://data.alpaca.markets",
            )
        except Exception as e:
            logger.warning(f"  [intraday] alpaca-trade-api Init fehlgeschlagen: {e}")
            return result

        chunks = self._chunk_date_range(start, end, chunk_days=90)

        for sym in symbols:
            cache = self._cache_path(sym, "5min", start, end)
            if self._cache_valid(cache):
                try:
                    result[sym] = pd.read_parquet(cache)
                    continue
                except Exception:
                    pass

            frames = []
            try:
                for chunk_start, chunk_end in chunks:
                    try:
                        bars = api.get_bars(
                            sym,
                            "5Min",
                            start=chunk_start,
                            end=chunk_end,
                            adjustment="split",  # Split-bereinigt
                            limit=10000,
                        ).df
                        if bars is not None and not bars.empty:
                            frames.append(self._normalize_bars(bars))
                    except Exception as e:
                        logger.debug(f"  [intraday] alpaca-trade-api Chunk {sym} "
                                     f"{chunk_start}-{chunk_end}: {e}")

                if frames:
                    df = pd.concat(frames).sort_index()
                    df = df[~df.index.duplicated(keep="last")]
                    df = df.dropna(subset=["close"])
                else:
                    df = pd.DataFrame(columns=EMPTY_COLS)

                cache.parent.mkdir(parents=True, exist_ok=True)
                df.to_parquet(cache)
                result[sym] = df

            except Exception as e:
                logger.warning(f"  [intraday] alpaca-trade-api {sym}: {e}")
                result[sym] = pd.DataFrame(columns=EMPTY_COLS)

        return result

    # ── Hilfs-Methoden ────────────────────────────────────────────────────────

    def _chunk_date_range(
        self,
        start:      str,
        end:        str,
        chunk_days: int = 59,
    ) -> List[Tuple[str, str]]:
        """
        Teilt Zeitraum in Chunks auf.

        Returns:
          Liste von (chunk_start, chunk_end) als 'YYYY-MM-DD' Strings.
        """
        s = datetime.strptime(start, "%Y-%m-%d")
        e = datetime.strptime(end,   "%Y-%m-%d")
        chunks = []
        cur = s
        while cur < e:
            chunk_end = min(cur + timedelta(days=chunk_days), e)
            chunks.append((cur.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")))
            cur = chunk_end + timedelta(days=1)
        return chunks

    def _cache_path(
        self,
        symbol:     str,
        resolution: str,
        start:      str,
        end:        str,
    ) -> Path:
        """Gibt den Cache-Pfad fuer ein Symbol zurueck."""
        safe = symbol.replace(":", "_").replace("/", "_").replace("=", "_")
        return CACHE_DIR / safe / f"{resolution}_{start}_{end}.parquet"

    def _cache_valid(self, path: Path) -> bool:
        """Prueft ob Cache-Datei existiert und juenger als CACHE_TTL_HOURS ist."""
        if not path.exists():
            return False
        age = datetime.now() - datetime.fromtimestamp(path.stat().st_mtime)
        return age.total_seconds() < CACHE_TTL_HOURS * 3600

    def _guess_asset_class(self, symbol: str) -> int:
        """
        Errät Asset-Klasse aus Symbol-Suffix wenn ASSET_CLASS_MAP nicht verfuegbar.
        0=Stock, 1=Future, 2=Forex, 3=Crypto
        """
        for suf in _CRYPTO_SUFFIXES:
            if symbol.endswith(suf):
                return 3
        for suf in _FUTURES_SUFFIXES:
            if symbol.endswith(suf):
                return 1
        for suf in _FOREX_SUFFIXES:
            if symbol.endswith(suf):
                return 2
        return 0
