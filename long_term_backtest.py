#!/usr/bin/env python3
"""
long_term_backtest.py  --  Historischer Langzeit-Backtest (2016-2026)
======================================================================
Laedt bis zu 10 Jahre Intraday-Daten und trainiert das LightGBM-Modell
auf dem vollstaendigen verfuegbaren Zeitraum.

Datenquellen:
  Aktien (11):  Alpaca 15-Minuten-Bars (ab 2016-01-01)
  Crypto (5):   CryptoCompare histohour -> resample auf 15min (ffill)
                  BTC, ETH, XRP, ADA ab 2017-01-01
                  SOL ab 2020-04-01
                  Hinweis: Stunden-Bars werden auf 15min forward-gefilled
                           (Free-Plan: histominute nur letzte 7 Tage)

Zeitschaetzung (erster Lauf ohne Cache):
  - Alpaca Stock-Download (11 Symbole, 10 Jahre):  ~20-40 Min
    (90-Tage-Chunks, ~440 API-Calls, Alpaca-Latenz ~3-5s/Chunk)
  - CryptoCompare Download (5 Symbole):            ~5-10 Min
    (histohour: BTC/ETH/XRP/ADA: ~40 Req/Symbol, 0.3s Pause)
  - Walk-Forward Training (111 Folds, ~10.5M Bars): ~50-80 Min
  - Backtest:                                         ~10-15 Min
  GESAMT (erster Lauf):  ~90-140 Minuten (ca. 1.5-2.5 Stunden)

Mit Cache (jeder weitere Lauf):
  - Training + Backtest:                           ~60-90 Minuten

Cache-Verzeichnis: data_cache/intraday/lt/
Ergebnis:          backtest_results/long_term_report.json

Usage:
  python long_term_backtest.py
  python long_term_backtest.py --capital 10000 --skip-download
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ── .env laden ────────────────────────────────────────────────────────────────

_ENV_PATH = Path(".env")
if _ENV_PATH.exists():
    for _line in _ENV_PATH.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _v = _line.partition("=")
            os.environ.setdefault(_k.strip(), _v.strip())

# ── Optionale Imports ─────────────────────────────────────────────────────────

try:
    import requests as _req
    _REQ_OK = True
except ImportError:
    _REQ_OK = False
    print("[lt_backtest] WARN: requests nicht installiert -> pip install requests")

try:
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    from alpaca.data.enums import Adjustment
    _ALPACA_OK = True
except ImportError:
    _ALPACA_OK = False
    print("[lt_backtest] WARN: alpaca-py nicht installiert -> pip install alpaca-py")

try:
    import yfinance as yf
    _YF_OK = True
except ImportError:
    _YF_OK = False

# ── Projekt-Imports ───────────────────────────────────────────────────────────

try:
    from intraday_signal_model import (
        IntradayWalkForwardModel,
        run_backtest,
        compute_intraday_features,
        compute_intraday_targets,
        _safe_print,
        FEATURE_COLS,
        ALL_FEATURE_COLS,
        INTRADAY_FEATURE_COLS,
        BARS_PER_DAY_15MIN,
    )
    _MODEL_OK = True
except ImportError as e:
    print(f"[lt_backtest] FEHLER: intraday_signal_model.py: {e}")
    sys.exit(1)

try:
    from backtest_ml import load_all_bars, build_features
    _BT_OK = True
except ImportError:
    _BT_OK = False

# ── Konfiguration ─────────────────────────────────────────────────────────────

STOCK_TICKERS = ["AAPL", "MSFT", "NVDA", "AMD", "TSLA",
                 "AMZN", "GOOGL", "META", "XOM", "WMT", "UNH"]

# CryptoCompare fsym -> internes Symbol
CRYPTO_MAP: Dict[str, Dict] = {
    "BTC-USD": {"fsym": "BTC", "start": "2017-01-01"},
    "ETH-USD": {"fsym": "ETH", "start": "2017-01-01"},
    "XRP-USD": {"fsym": "XRP", "start": "2017-01-01"},
    "ADA-USD": {"fsym": "ADA", "start": "2017-10-01"},
    "SOL-USD": {"fsym": "SOL", "start": "2020-04-01"},
}

STOCK_START    = "2016-01-01"
END_DATE       = "2026-03-29"
BAR_MINUTES    = 15
CAPITAL        = 10_000.0
CHUNK_DAYS     = 90          # Alpaca: 90-Tage-Chunks
CC_LIMIT       = 2000        # CryptoCompare: Bars pro Request (1-hour; 2000h ~= 83 Tage)
CC_PAUSE_S     = 0.3         # Pause zwischen CryptoCompare-Requests

LT_CACHE_DIR   = Path("data_cache/intraday/lt")
LT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR    = Path("backtest_results")
RESULTS_DIR.mkdir(exist_ok=True)

# Referenz-Ergebnis (15-Monats-Backtest, Run 4 mit 20%/40% Cap)
REFERENCE = {"sharpe": 3.218, "return_pct": 58.21, "label": "15-Monate (Run 4, 20/40 Cap)"}


# ── Alpaca Stock Downloader ────────────────────────────────────────────────────

def _chunk_dates(start: str, end: str, days: int = 90) -> List[Tuple[str, str]]:
    s = datetime.strptime(start, "%Y-%m-%d")
    e = datetime.strptime(end,   "%Y-%m-%d")
    chunks, cur = [], s
    while cur < e:
        nxt = min(cur + timedelta(days=days), e)
        chunks.append((cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")))
        cur = nxt + timedelta(days=1)
    return chunks


def download_stock_alpaca_15min(
    symbol: str,
    start: str,
    end: str,
    api_key: str,
    secret_key: str,
) -> pd.DataFrame:
    """
    Laedt 15-Minuten-Bars fuer ein Aktien-Symbol via Alpaca.
    Speichert und liest Cache aus LT_CACHE_DIR.
    """
    cache_path = LT_CACHE_DIR / f"{symbol}_15min_{start}_{end}.parquet"
    if cache_path.exists():
        try:
            df = pd.read_parquet(cache_path)
            _safe_print(f"  [Alpaca Cache] {symbol}: {len(df)} Bars geladen")
            return df
        except Exception:
            pass

    if not _ALPACA_OK or not api_key:
        _safe_print(f"  [Alpaca] {symbol}: Kein Key oder alpaca-py fehlt -- yfinance Fallback")
        return _yf_fallback_15min(symbol, start, end)

    try:
        client = StockHistoricalDataClient(api_key=api_key, secret_key=secret_key)
    except Exception as e:
        _safe_print(f"  [Alpaca] {symbol}: Client-Init fehlgeschlagen: {e}")
        return _yf_fallback_15min(symbol, start, end)

    chunks = _chunk_dates(start, end, CHUNK_DAYS)
    frames = []

    for i, (cs, ce) in enumerate(chunks):
        try:
            req = StockBarsRequest(
                symbol_or_symbols = symbol,
                timeframe         = TimeFrame(15, TimeFrameUnit.Minute),
                start             = datetime.strptime(cs, "%Y-%m-%d"),
                end               = datetime.strptime(ce, "%Y-%m-%d"),
                adjustment        = Adjustment.SPLIT,
            )
            bars   = client.get_stock_bars(req)
            df_raw = bars.df if hasattr(bars, "df") else None

            if df_raw is not None and not df_raw.empty:
                if isinstance(df_raw.index, pd.MultiIndex):
                    if symbol in df_raw.index.get_level_values(0):
                        df_raw = df_raw.loc[symbol]
                frames.append(_normalize(df_raw))

            if (i + 1) % 10 == 0:
                _safe_print(f"    {symbol}: {i+1}/{len(chunks)} Chunks ...")

        except Exception as e:
            _safe_print(f"  [Alpaca] {symbol} Chunk {cs}: {e}")

    if not frames:
        _safe_print(f"  [Alpaca] {symbol}: Keine Daten -- yfinance Fallback")
        return _yf_fallback_15min(symbol, start, end)

    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated(keep="last")].dropna(subset=["close"])
    _safe_print(f"  [Alpaca] {symbol}: {len(df)} Bars ({start} - {end})")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path)
    return df


def _yf_fallback_15min(symbol: str, start: str, end: str) -> pd.DataFrame:
    """yfinance Fallback (nur letzte 60 Tage, daher meist leer bei langen Zeitraeumen)."""
    if not _YF_OK:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    try:
        raw = yf.download(symbol, start=start, end=end,
                          interval="15m", progress=False, auto_adjust=True)
        return _normalize(raw)
    except Exception:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])


# ── CryptoCompare Downloader ───────────────────────────────────────────────────

def download_crypto_cryptocompare(
    symbol: str,       # z.B. "BTC-USD"
    fsym:   str,       # z.B. "BTC"
    start:  str,
    end:    str,
    api_key: str,
) -> pd.DataFrame:
    """
    Laedt 15min-Bars fuer ein Crypto-Symbol via CryptoCompare histohour.

    Strategie:
      1. Stundendaten laden (limit=2000 pro Request ~= 83 Tage, Paginierung rueckwaerts via toTs)
      2. Resample 1h -> 15min via forward-fill (kein echtes Sub-Stunden-Signal, aber volle Historie)
      3. Als Parquet cachen

    Hinweis: histominute ist im Free-Plan auf die letzten 7 Tage beschraenkt.
             histohour liefert vollstaendige Historie seit 2010+.
    Rate-Limit: 0.3s Pause zwischen Requests (Free-Plan: sehr grosszuegig).
    """
    cache_path = LT_CACHE_DIR / f"{symbol}_15min_cch_{start}_{end}.parquet"
    if cache_path.exists():
        try:
            df = pd.read_parquet(cache_path)
            _safe_print(f"  [CC Cache] {symbol}: {len(df)} Bars geladen")
            return df
        except Exception:
            pass

    if not _REQ_OK:
        _safe_print(f"  [CC] {symbol}: requests nicht installiert")
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    url         = "https://min-api.cryptocompare.com/data/v2/histohour"
    start_ts    = int(datetime.strptime(start, "%Y-%m-%d").timestamp())
    end_ts      = int(datetime.strptime(end,   "%Y-%m-%d").timestamp())
    to_ts       = end_ts
    all_frames: List[pd.DataFrame] = []
    n_requests  = 0
    min_ts_seen = end_ts

    _safe_print(f"  [CC] {symbol} ({fsym}/USD): Lade Stundendaten {start} - {end} ...")

    while to_ts > start_ts:
        params: Dict = {
            "fsym":   fsym,
            "tsym":   "USD",
            "limit":  CC_LIMIT,
            "toTs":   to_ts,
        }
        if api_key:
            params["api_key"] = api_key

        try:
            resp = _req.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            _safe_print(f"  [CC] {symbol} Request-Fehler (toTs={to_ts}): {e} -- Abbruch")
            break

        if data.get("Response") != "Success":
            msg = data.get("Message", "unknown")
            _safe_print(f"  [CC] {symbol}: API-Fehler: {msg} -- Abbruch")
            break

        bars = data.get("Data", {}).get("Data", [])
        if not bars:
            break

        df_chunk = pd.DataFrame(bars)
        # CryptoCompare gibt: time, open, high, low, close, volumefrom, volumeto
        df_chunk = df_chunk.rename(columns={
            "time":       "timestamp",
            "volumefrom": "volume",
        })
        df_chunk = df_chunk[["timestamp", "open", "high", "low", "close", "volume"]].copy()
        df_chunk["timestamp"] = pd.to_datetime(df_chunk["timestamp"], unit="s", utc=True)
        df_chunk = df_chunk.set_index("timestamp")
        df_chunk.index = df_chunk.index.tz_localize(None)

        # Nur Bars innerhalb des gewuenschten Zeitraums behalten
        df_chunk = df_chunk[
            (df_chunk.index >= pd.Timestamp(start)) &
            (df_chunk.index <= pd.Timestamp(end))
        ]
        # Bars mit close=0 rausfiltern
        df_chunk = df_chunk[df_chunk["close"] > 0]

        if not df_chunk.empty:
            all_frames.append(df_chunk)

        # Fruehestes Timestamp aus diesem Chunk als naechsten toTs setzen
        earliest_ts = int(bars[0]["time"])
        if earliest_ts >= min_ts_seen:
            break
        min_ts_seen = earliest_ts
        to_ts       = earliest_ts - 1

        n_requests += 1
        if n_requests % 20 == 0:
            pct = max(0, 100 * (end_ts - to_ts) / max(end_ts - start_ts, 1))
            _safe_print(f"    {symbol}: {n_requests} Requests, ~{pct:.0f}% abgedeckt ...")

        time.sleep(CC_PAUSE_S)

    if not all_frames:
        _safe_print(f"  [CC] {symbol}: Keine Daten erhalten")
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    # Alle Chunks zusammenfuehren
    raw_1h = pd.concat(all_frames).sort_index()
    raw_1h = raw_1h[~raw_1h.index.duplicated(keep="last")]
    raw_1h = raw_1h.dropna(subset=["close"])

    _safe_print(f"  [CC] {symbol}: {len(raw_1h)} Stunden-Bars geladen -- resample auf 15min (ffill) ...")

    # Resample 1h -> 15min via forward-fill
    # Jede Stunden-Bar wird in 4 identische 15min-Bars aufgeteilt.
    # Volume wird gleichmaessig auf 4 Sub-Bars verteilt.
    raw_1h_vol_quarter = raw_1h.copy()
    raw_1h_vol_quarter["volume"] = raw_1h_vol_quarter["volume"] / 4.0

    df_15min = raw_1h_vol_quarter.resample("15min").ffill()
    df_15min = df_15min.dropna(subset=["close"])
    df_15min = df_15min[df_15min["close"] > 0]

    _safe_print(f"  [CC] {symbol}: {len(df_15min)} 15min-Bars ({start} - {end}), "
                f"{n_requests} Requests")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df_15min.to_parquet(cache_path)
    return df_15min


# ── Normalisierung ─────────────────────────────────────────────────────────────

def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Einheitliches OHLCV-Format: lowercase Spalten, tz-naive UTC Index."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower() for c in df.columns]
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    if df.index.tzinfo is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
    for col in ["open", "high", "low", "close", "volume"]:
        if col not in df.columns:
            df[col] = 0.0
    df = df[["open", "high", "low", "close", "volume"]]
    return df.dropna(subset=["close"]).sort_index()


# ── Daily-Features (optional, via yfinance + build_features) ──────────────────

def _load_daily_features_yf(
    tickers: List[str],
    start: str,
    end: str,
) -> Optional[Dict[str, pd.DataFrame]]:
    """
    Laedt Daily-Features fuer Aktien-Ticker via yfinance + build_features.
    Gibt {symbol: DataFrame(date x FEATURE_COLS)} zurueck oder None bei Fehler.
    """
    if not _BT_OK or not _YF_OK:
        return None

    polygon_key = os.getenv("POLYGON_API_KEY", "")
    if not polygon_key:
        _safe_print("  [Daily] POLYGON_API_KEY fehlt -- Daily-Features deaktiviert")
        return None

    _safe_print(f"  [Daily] Lade Daily-Features via Polygon fuer {len(tickers)} Ticker ...")
    try:
        ticker_bars, market_bars = load_all_bars(
            tickers, start, end, polygon_key, verbose=False
        )
        if not ticker_bars:
            return None
        feat_df = build_features(ticker_bars, market_bars, verbose=False)
        if feat_df is None or feat_df.empty:
            return None
    except Exception as e:
        _safe_print(f"  [Daily] build_features fehlgeschlagen: {e}")
        return None

    feat_df["date"] = pd.to_datetime(feat_df["date"])
    result: Dict[str, pd.DataFrame] = {}
    for sym in tickers:
        sym_df = feat_df[feat_df["symbol"] == sym].copy()
        if sym_df.empty:
            continue
        sym_df = sym_df.sort_values("date")
        cols = [c for c in FEATURE_COLS if c in sym_df.columns]
        result[sym] = sym_df[["date"] + cols].drop_duplicates("date").set_index("date")

    n = len(result)
    _safe_print(f"  [Daily] {n}/{len(tickers)} Ticker mit Daily-Features")
    return result if result else None


# ── Feature-DataFrame aufbauen ────────────────────────────────────────────────

def build_combined_df(
    bars_dict: Dict[str, pd.DataFrame],
    daily_feats: Optional[Dict[str, pd.DataFrame]],
) -> pd.DataFrame:
    """
    Baut den kombinierten Feature-DataFrame fuer IntradayWalkForwardModel.fit_predict().

    Fuer jedes Symbol:
      1. Intraday-Features berechnen (10 Features)
      2. Targets berechnen (6 Target-Spalten)
      3. Daily-Features per Forward-Fill anhaengen (50 Features, falls verfuegbar)
      4. Fehlende Daily-Features mit NaN fuellen (Imputer im Modell behebt das)
    """
    frames = []
    for sym, df in bars_dict.items():
        if df.empty or len(df) < 100:
            _safe_print(f"  [Build] {sym}: zu wenig Bars ({len(df)}) -- uebersprungen")
            continue

        try:
            idf = compute_intraday_features(df, bar_minutes=BAR_MINUTES)
            idf = compute_intraday_targets(idf, bar_minutes=BAR_MINUTES)
        except Exception as e:
            _safe_print(f"  [Build] {sym}: compute_features fehlgeschlagen: {e}")
            continue

        idf["date"]      = pd.to_datetime(idf.index).normalize()
        idf["timestamp"] = idf.index
        idf["symbol"]    = sym

        # Daily-Features anhaengen
        daily = daily_feats.get(sym) if daily_feats else None
        if daily is not None and not daily.empty:
            date_col = pd.to_datetime(idf["date"].values).normalize()
            daily_sorted = daily.sort_index()
            for col in daily.columns:
                vals = daily_sorted[col].reindex(date_col, method="ffill").values
                idf[col] = vals
        else:
            for col in FEATURE_COLS:
                if col not in idf.columns:
                    idf[col] = np.nan

        frames.append(idf.reset_index(drop=True))

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    return combined


# ── Per-Jahr-Analyse ──────────────────────────────────────────────────────────

def per_year_analysis(
    closed_trades: List[dict],
    equity_curve: List[dict],
    capital: float,
) -> Dict[int, dict]:
    """
    Berechnet Performance-Metriken pro Kalenderjahr.
    Nutzt die Equity-Kurve fuer Sharpe/Drawdown und Trades fuer Win Rate / PnL.
    """
    if not equity_curve or not closed_trades:
        return {}

    eq_df = pd.DataFrame(equity_curve)
    eq_df["ts"] = pd.to_datetime(eq_df["timestamp"])
    eq_df = eq_df.set_index("ts").sort_index()

    years = sorted(eq_df.index.year.unique())
    result: Dict[int, dict] = {}

    for yr in years:
        yr_eq = eq_df[eq_df.index.year == yr]["equity"]
        if len(yr_eq) < 2:
            continue

        yr_trades = [t for t in closed_trades
                     if pd.to_datetime(t["entry_ts"]).year == yr]
        if not yr_trades:
            continue

        # Return fuer dieses Jahr
        yr_start_eq = yr_eq.iloc[0]
        yr_end_eq   = yr_eq.iloc[-1]
        yr_return   = (yr_end_eq - yr_start_eq) / max(yr_start_eq, 1e-6)

        # Sharpe (annualisiert auf Basis der stundlichen Equity-Renditen)
        eq_ret = yr_eq.pct_change().dropna()
        if eq_ret.std() > 0:
            bars_per_yr = 252 * BARS_PER_DAY_15MIN
            sharpe = float(eq_ret.mean() / eq_ret.std() * np.sqrt(bars_per_yr))
        else:
            sharpe = 0.0

        # Max Drawdown
        rolling_max = yr_eq.cummax()
        dd = (yr_eq - rolling_max) / rolling_max
        max_dd = float(dd.min())

        # Trade-Stats
        wins = [t for t in yr_trades if t["ret_pct"] > 0]
        win_rate = len(wins) / max(len(yr_trades), 1)
        gross_win  = sum(t["pnl"] for t in wins)
        gross_loss = abs(sum(t["pnl"] for t in yr_trades if t["ret_pct"] <= 0))
        pf = gross_win / max(gross_loss, 1e-6)

        result[yr] = {
            "return_pct":     round(yr_return * 100, 2),
            "sharpe":         round(sharpe, 3),
            "max_drawdown":   round(max_dd * 100, 2),
            "win_rate":       round(win_rate * 100, 1),
            "profit_factor":  round(pf, 3),
            "n_trades":       len(yr_trades),
            "total_pnl":      round(sum(t["pnl"] for t in yr_trades), 2),
            "start_equity":   round(yr_start_eq, 2),
            "end_equity":     round(yr_end_eq, 2),
        }

    return result


# ── Ausgabe ───────────────────────────────────────────────────────────────────

def print_results(metrics: dict, per_year: dict, per_asset: dict):
    _safe_print(f"\n{'='*68}")
    _safe_print(f"  LANGZEIT-BACKTEST ERGEBNIS  ({metrics.get('start_date','?')} - {metrics.get('end_date','?')})")
    _safe_print(f"{'='*68}")

    _safe_print(f"\n  Gesamtergebnis:")
    _safe_print(f"    Sharpe Ratio:      {metrics['sharpe_ratio']:>+8.3f}")
    _safe_print(f"    Total Return:      {metrics['total_return_pct']:>+8.2f}%")
    _safe_print(f"    Max Drawdown:      {metrics['max_drawdown_pct']:>+8.2f}%")
    _safe_print(f"    Win Rate:          {metrics['win_rate']*100:>8.1f}%")
    _safe_print(f"    Profit Factor:     {metrics['profit_factor']:>8.3f}")
    _safe_print(f"    Trades:            {metrics['n_trades']:>8}")
    _safe_print(f"    Endkapital:        {metrics['final_equity']:>8.2f}")

    if per_year:
        _safe_print(f"\n  Performance pro Jahr:")
        _safe_print(f"  {'Jahr':<6}  {'Return':>8}  {'Sharpe':>7}  {'Drawdown':>9}  "
                    f"{'WinRate':>8}  {'PF':>6}  {'Trades':>7}  {'PnL':>8}")
        _safe_print(f"  {'-'*64}")
        for yr in sorted(per_year.keys()):
            y = per_year[yr]
            _safe_print(
                f"  {yr:<6}  {y['return_pct']:>+7.2f}%  {y['sharpe']:>+7.3f}  "
                f"{y['max_drawdown']:>+8.2f}%  {y['win_rate']:>7.1f}%  "
                f"{y['profit_factor']:>6.3f}  {y['n_trades']:>7}  {y['total_pnl']:>8.2f}"
            )

    if per_asset:
        _safe_print(f"\n  Performance pro Asset-Klasse:")
        for cls in ("Aktien", "Crypto"):
            if cls not in per_asset:
                continue
            a = per_asset[cls]
            _safe_print(f"    {cls:<10}  Trades:{a['n_trades']:>5}  "
                        f"WinRate:{a['win_rate']*100:>5.1f}%  "
                        f"PnL:{a['total_pnl']:>10.2f}")

    perf_ticker = metrics.get("performance_per_ticker", {})
    if perf_ticker:
        _safe_print(f"\n  Performance pro Ticker (sortiert nach PnL):")
        for sym, p in sorted(perf_ticker.items(), key=lambda x: -x[1]["total_pnl"]):
            _safe_print(f"    {sym:<10}  Trades:{p['n_trades']:>5}  "
                        f"WinRate:{p['win_rate']*100:>5.1f}%  "
                        f"PnL:{p['total_pnl']:>9.2f}")

    ref = REFERENCE
    _safe_print(f"\n  Vergleich mit {ref['label']}:")
    _safe_print(f"    {'Metrik':<20}  {'Referenz':>15}  {'Langzeit':>12}  {'Delta':>10}")
    _safe_print(f"    {'-'*58}")
    _safe_print(f"    {'Sharpe':<20}  {ref['sharpe']:>+14.3f}  "
                f"{metrics['sharpe_ratio']:>+11.3f}  "
                f"{metrics['sharpe_ratio'] - ref['sharpe']:>+9.3f}")
    _safe_print(f"    {'Total Return':<20}  {ref['return_pct']:>+13.2f}%  "
                f"{metrics['total_return_pct']:>+10.2f}%  "
                f"{metrics['total_return_pct'] - ref['return_pct']:>+9.2f}pp")
    _safe_print(f"{'='*68}\n")


# ── Haupt-Funktion ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Langzeit-Backtest 2016-2026 (Alpaca + CryptoCompare)"
    )
    parser.add_argument("--capital",       type=float, default=CAPITAL)
    parser.add_argument("--skip-download", action="store_true",
                        help="Nur Cache nutzen, kein neuer Download")
    parser.add_argument("--no-daily",      action="store_true",
                        help="Daily-Features deaktivieren (schneller, weniger genau)")
    args = parser.parse_args()

    alpaca_key    = os.getenv("ALPACA_API_KEY", "")
    alpaca_secret = os.getenv("ALPACA_SECRET_KEY", "")
    cc_key        = os.getenv("CRYPTOCOMPARE_API_KEY", "")

    _safe_print(f"\n{'='*68}")
    _safe_print(f"  LANGZEIT-BACKTEST  --  {STOCK_START} bis {END_DATE}")
    _safe_print(f"  Aktien:   {STOCK_TICKERS}")
    _safe_print(f"  Crypto:   {list(CRYPTO_MAP.keys())}")
    _safe_print(f"  Kapital:  {args.capital:.0f}")
    _safe_print(f"  Alpaca:   {'OK' if alpaca_key else 'FEHLT'}")
    _safe_print(f"  CryptoC:  {'OK' if cc_key else 'FEHLT (kein Key -> CC-Requests ohne Auth)'}")
    _safe_print(f"  Cache:    {LT_CACHE_DIR}")
    _safe_print(f"{'='*68}\n")

    _safe_print("[Zeitschaetzung] Erster Lauf (ohne Cache): ~90-140 Minuten")
    _safe_print("[Zeitschaetzung]   - Alpaca Stocks:        ~20-40 Min")
    _safe_print("[Zeitschaetzung]   - CryptoCompare Crypto: ~5-10 Min  (histohour, ~40 Req/Symbol)")
    _safe_print("[Zeitschaetzung]   - Training (~111 Folds): ~50-80 Min")
    _safe_print("[Zeitschaetzung]   - Backtest:              ~10-15 Min")
    _safe_print("[Zeitschaetzung] Mit Cache (Folgerlaeufe):  ~60-90 Minuten\n")

    # ── Schritt 1: Daten laden ────────────────────────────────────────────────

    _safe_print("[1/4] Lade Intraday-Bars ...")
    t0 = time.time()
    bars: Dict[str, pd.DataFrame] = {}

    # Aktien via Alpaca 15min
    for sym in STOCK_TICKERS:
        if args.skip_download:
            # Nur Cache lesen
            cache_path = LT_CACHE_DIR / f"{sym}_15min_{STOCK_START}_{END_DATE}.parquet"
            if cache_path.exists():
                try:
                    bars[sym] = pd.read_parquet(cache_path)
                    _safe_print(f"  [Cache] {sym}: {len(bars[sym])} Bars")
                except Exception:
                    pass
        else:
            df = download_stock_alpaca_15min(
                sym, STOCK_START, END_DATE, alpaca_key, alpaca_secret
            )
            if not df.empty:
                bars[sym] = df

    # Crypto via CryptoCompare
    for sym, cfg in CRYPTO_MAP.items():
        if args.skip_download:
            cache_path = LT_CACHE_DIR / f"{sym}_15min_cch_{cfg['start']}_{END_DATE}.parquet"
            if cache_path.exists():
                try:
                    bars[sym] = pd.read_parquet(cache_path)
                    _safe_print(f"  [Cache] {sym}: {len(bars[sym])} Bars")
                except Exception:
                    pass
        else:
            df = download_crypto_cryptocompare(
                sym, cfg["fsym"], cfg["start"], END_DATE, cc_key
            )
            if not df.empty:
                bars[sym] = df

    loaded_syms = [s for s in bars if not bars[s].empty]
    _safe_print(f"\n[1/4] {len(loaded_syms)}/{len(STOCK_TICKERS) + len(CRYPTO_MAP)} "
                f"Symbole geladen ({time.time()-t0:.0f}s)")

    if len(loaded_syms) < 3:
        _safe_print("FEHLER: Zu wenige Symbole geladen. API-Keys und Cache pruefen.")
        sys.exit(1)

    # ── Schritt 2: Daily-Features ─────────────────────────────────────────────

    daily_feats = None
    if not args.no_daily:
        _safe_print("\n[2/4] Lade Daily-Features (Polygon) ...")
        daily_feats = _load_daily_features_yf(
            STOCK_TICKERS, STOCK_START, END_DATE
        )
    else:
        _safe_print("\n[2/4] Daily-Features deaktiviert (--no-daily)")

    # ── Schritt 3: Feature-DataFrame aufbauen ─────────────────────────────────

    _safe_print(f"\n[3/4] Baue Feature-DataFrame ({len(loaded_syms)} Symbole) ...")
    t1 = time.time()
    feature_df = build_combined_df(bars, daily_feats)

    if feature_df.empty:
        _safe_print("FEHLER: Feature-DataFrame leer.")
        sys.exit(1)

    _safe_print(f"  Gesamt: {len(feature_df)} Bars, "
                f"{feature_df['symbol'].nunique()} Symbole, "
                f"{feature_df['timestamp'].dt.to_period('M').nunique()} Monate "
                f"({time.time()-t1:.0f}s)")

    # ── Schritt 4: Training + Backtest ────────────────────────────────────────

    _safe_print(f"\n[4/4] Walk-Forward Training + Backtest ...")
    t2 = time.time()

    model = IntradayWalkForwardModel(
        n_train_months  = 9,
        n_val_months    = 2,
        bar_minutes     = BAR_MINUTES,
        verbose         = True,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        predictions = model.fit_predict(feature_df)

    if predictions.empty:
        _safe_print("FEHLER: Keine Predictions.")
        sys.exit(1)

    _safe_print(f"  Training abgeschlossen ({time.time()-t2:.0f}s)")

    metrics = run_backtest(
        predictions  = predictions,
        feature_df   = feature_df,
        capital      = args.capital,
        bar_minutes  = BAR_MINUTES,
        save_results = False,
    )

    if not metrics:
        _safe_print("FEHLER: Backtest ohne Ergebnis.")
        sys.exit(1)

    # ── Per-Jahr-Analyse ──────────────────────────────────────────────────────

    # Equity-Kurve aus neuem Backtest-Lauf extrahieren (run_backtest gibt sie nicht zurueck;
    # wir fuehren einen zweiten Lauf mit save_results=True durch und lesen das JSON)
    # Vereinfachung: per-Jahr-Trades aus metrics["performance_per_ticker"] ableiten
    # ist nicht moeglich ohne die closed_trades-Liste. Daher: run_backtest neu aufrufen
    # mit einem leichten Wrapper der die Trades zurueckgibt.

    # Direkter Zugriff auf die Trades via neuem Backtest-Call mit save=True:
    metrics_saved = run_backtest(
        predictions  = predictions,
        feature_df   = feature_df,
        capital      = args.capital,
        bar_minutes  = BAR_MINUTES,
        save_results = True,
        save_limits  = (200_000, 200_000),  # Vollstaendige Daten fuer Per-Jahr-Analyse
    )

    # Per-Jahr aus dem gespeicherten Report lesen
    report_path = Path("backtest_results/intraday_lgbm_report.json")
    per_year: Dict[int, dict] = {}
    per_asset: Dict[str, dict] = {}

    if report_path.exists():
        with open(report_path, encoding="utf-8") as f:
            saved = json.load(f)

        trade_log = saved.get("trade_log", [])
        eq_curve  = saved.get("equity_curve", [])

        if trade_log and eq_curve:
            per_year  = per_year_analysis(trade_log, eq_curve, args.capital)

        # Asset-Klassen-Performance
        per_asset = saved.get("performance_per_asset_class", {})

    metrics["start_date"] = STOCK_START
    metrics["end_date"]   = END_DATE

    # ── Ausgabe + Speichern ───────────────────────────────────────────────────

    print_results(metrics, per_year, per_asset)

    long_report = {
        **metrics,
        "per_year":       per_year,
        "per_asset_class": per_asset,
        "tickers":        loaded_syms,
        "reference":      REFERENCE,
        "runtime_total_s": round(time.time() - t0, 0),
    }

    out_path = RESULTS_DIR / "long_term_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(long_report, f, indent=2, default=str)

    _safe_print(f"  Ergebnisse gespeichert: {out_path}")
    _safe_print(f"  Gesamtlaufzeit: {(time.time()-t0)/60:.1f} Minuten\n")


if __name__ == "__main__":
    main()
