#!/usr/bin/env python3
"""
polygon_data.py  —  Polygon.io Historical Data Fetcher
=======================================================
Holt OHLCV-Daten (1-Minuten- und Tages-Bars) + News von Polygon.io.
Cached alles lokal als Parquet-Dateien in data_cache/polygon/.

Unterstützt:
  · Tages-Bars     (10+ Jahre History für jedes Ticker)
  · Minuten-Bars   (in 90-Tage-Chunks wegen API-Limit)
  · News           (historisch, nach Datum gefiltert)
  · Ticker-Details (Market Cap, Name, Sektor)
  · Index-Daten    (I:VIX, I:SPX via Polygon Indizes)

API-Key:  Umgebungsvariable POLYGON_API_KEY
Cache:    data_cache/polygon/<TICKER>/<timespan>_<from>_<to>.parquet
"""

import os
import json
import time
import requests
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional

try:
    import yfinance as yf
    _YF_OK = True
except ImportError:
    _YF_OK = False

# ── Konfiguration ──────────────────────────────────────────────────────────────
POLYGON_API_KEY = os.getenv("POLYGON_API_KEY", "")
BASE_URL        = "https://api.polygon.io"
CACHE_DIR       = Path("data_cache/polygon")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Rate-Limit Delay — automatisch angepasst nach Plan:
#   Free-Plan:      5  req/min  ->  13.0s Delay
#   Starter-Plan:  100 req/min  ->   0.7s Delay
#   Developer+:    unlimitiert  ->   0.1s Delay
# Wird nach erstem 429 automatisch auf 13s erhöht.
RATE_LIMIT_DELAY  = 0.7    # Startwert (passt für Starter-Plan)
RATE_LIMIT_RETRY  = 13.0   # Fallback nach 429 (Free-Plan)
MAX_RETRIES       = 5      # Maximale Wiederholungen bei 429

# VIX-Proxy: I:VIX erfordert Indizes-Subscription -> VIXY ETF als Ersatz
# VIXY (ProShares VIX Short-Term Futures ETF) korreliert stark mit VIX
VIX_PROXY_TICKER  = "VIXY"


class PolygonDataFetcher:
    """
    Haupt-Client für Polygon.io REST API.
    Alle Methoden cachen Ergebnisse lokal — beim zweiten Aufruf kein API-Kontakt.
    """

    def __init__(self, api_key: str = POLYGON_API_KEY):
        if not api_key:
            raise ValueError(
                "POLYGON_API_KEY fehlt. "
                "Setze: set POLYGON_API_KEY=dein_key  (Windows)"
                "  oder  export POLYGON_API_KEY=dein_key  (Unix)"
            )
        self.api_key = api_key
        self.session = requests.Session()
        self.session.params = {"apiKey": api_key}  # type: ignore[assignment]
        self._last_request_ts = 0.0
        self._delay = RATE_LIMIT_DELAY   # Wird bei 429 auf 13s erhöht

    # ── Interner HTTP-Client ───────────────────────────────────────────────────

    def _get(self, url: str, params: Optional[dict] = None) -> dict:
        """
        Rate-limitierter GET-Request mit automatischem Retry bei 429.
        Erhöht den Delay dauerhaft wenn Free-Plan-Limits erreicht werden.
        """
        for attempt in range(MAX_RETRIES):
            elapsed = time.monotonic() - self._last_request_ts
            if elapsed < self._delay:
                time.sleep(self._delay - elapsed)

            resp = self.session.get(url, params=params or {}, timeout=30)
            self._last_request_ts = time.monotonic()

            if resp.status_code == 429:
                # Retry-After Header lesen falls vorhanden
                retry_after = float(resp.headers.get("Retry-After", RATE_LIMIT_RETRY))
                # Delay permanent erhöhen (Free-Plan erkannt)
                self._delay = max(self._delay, RATE_LIMIT_RETRY)
                wait = max(retry_after, RATE_LIMIT_RETRY)
                if attempt < MAX_RETRIES - 1:
                    print(f"\n  [polygon] 429 Rate-Limit — warte {wait:.0f}s "
                          f"(Versuch {attempt+1}/{MAX_RETRIES}) …", flush=True)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()

            resp.raise_for_status()
            return resp.json()

        raise RuntimeError(f"Polygon API: {MAX_RETRIES} Versuche fehlgeschlagen für {url}")

    def _paginate(self, url: str, params: dict) -> list[dict]:
        """
        Holt alle Seiten einer paginierten Polygon-Antwort.
        Polygon gibt 'next_url' zurück wenn mehr Daten existieren.
        """
        results = []
        next_url: Optional[str] = url
        first = True
        while next_url:
            data = self._get(next_url, params if first else None)
            first = False
            batch = data.get("results", [])
            if not batch:
                break
            results.extend(batch)
            next_url = data.get("next_url")
        return results

    # ── Cache-Pfade ────────────────────────────────────────────────────────────

    def _bars_cache_path(self, ticker: str, timespan: str, from_: str, to_: str) -> Path:
        safe = ticker.replace(":", "_").replace("/", "_")
        return CACHE_DIR / safe / f"{timespan}_{from_}_{to_}.parquet"

    def _yfinance_cache_path(self, ticker: str, from_: str, to_: str) -> Path:
        safe = ticker.replace(":", "_").replace("/", "_")
        return CACHE_DIR / safe / f"yf_day_{from_}_{to_}.parquet"

    def _fetch_yfinance(self, ticker: str, from_date: str, to_date: str, cache: Path) -> pd.DataFrame:
        """Holt Tages-OHLCV von yfinance und normalisiert auf Polygon-Format."""
        empty_cols = ["open", "high", "low", "close", "volume", "vwap"]
        if not _YF_OK:
            return pd.DataFrame(columns=empty_cols)
        try:
            raw = yf.download(
                ticker,
                start=from_date,
                end=(datetime.strptime(to_date, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d"),
                progress=False,
                auto_adjust=True,
            )
            if raw is None or raw.empty:
                df = pd.DataFrame(columns=empty_cols)
            else:
                # yfinance 0.2+ may return MultiIndex columns
                if isinstance(raw.columns, pd.MultiIndex):
                    raw.columns = raw.columns.get_level_values(0)
                raw.columns = [c.lower() for c in raw.columns]
                # Ensure UTC index
                if raw.index.tzinfo is None:
                    raw.index = pd.DatetimeIndex(raw.index).tz_localize("UTC")
                else:
                    raw.index = raw.index.tz_convert("UTC")
                raw.index.name = "timestamp"
                # VWAP proxy: (high + low + close) / 3
                if "vwap" not in raw.columns:
                    raw["vwap"] = (raw["high"] + raw["low"] + raw["close"]) / 3
                keep = [c for c in empty_cols if c in raw.columns]
                df = raw[keep].sort_index()
                # Filter to exact requested range
                from_ts = pd.Timestamp(from_date, tz="UTC")
                to_ts   = pd.Timestamp(to_date,   tz="UTC") + pd.Timedelta(days=1)
                df = df[(df.index >= from_ts) & (df.index < to_ts)]
        except Exception as exc:
            print(f"  [yfinance] WARN {ticker}: {exc}")
            df = pd.DataFrame(columns=empty_cols)

        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache)
        return df

    def _details_cache_path(self, ticker: str) -> Path:
        safe = ticker.replace(":", "_").replace("/", "_")
        return CACHE_DIR / "details" / f"{safe}.json"

    # ── OHLCV Bars ─────────────────────────────────────────────────────────────

    def get_bars(
        self,
        ticker:        str,
        timespan:      str,          # 'day' | 'minute' | 'hour'
        from_date:     str,          # 'YYYY-MM-DD'
        to_date:       str,          # 'YYYY-MM-DD'
        multiplier:    int  = 1,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Holt OHLCV-Bars von Polygon.io mit lokalem Parquet-Cache.

        Args:
            ticker:     Polygon-Symbol (z.B. 'AAPL', 'I:VIX')
            timespan:   'day' oder 'minute'
            from_date:  Start 'YYYY-MM-DD'
            to_date:    Ende  'YYYY-MM-DD'
            multiplier: Bar-Größe (1 = 1-Minute, 5 = 5-Minuten, etc.)
            force_refresh: Cache ignorieren

        Returns:
            DataFrame mit Spalten: open, high, low, close, volume, vwap
            Index: datetime (UTC)
        """
        label = f"{multiplier}{timespan}"
        cache = self._bars_cache_path(ticker, label, from_date, to_date)

        if cache.exists() and not force_refresh:
            return pd.read_parquet(cache)

        safe_ticker = ticker.replace("/", "_")
        url = (
            f"{BASE_URL}/v2/aggs/ticker/{safe_ticker}/range"
            f"/{multiplier}/{timespan}/{from_date}/{to_date}"
        )
        params = {"adjusted": "true", "sort": "asc", "limit": 50_000}

        empty_cols = ["open", "high", "low", "close", "volume", "vwap"]
        raw = self._paginate(url, params)

        if not raw:
            df = pd.DataFrame(columns=empty_cols)
        else:
            df = pd.DataFrame(raw)
            df["timestamp"] = pd.to_datetime(df["t"], unit="ms", utc=True)
            df = df.rename(columns={
                "o": "open", "h": "high", "l": "low",
                "c": "close", "v": "volume", "vw": "vwap",
            })
            keep = [c for c in empty_cols if c in df.columns]
            df = df.set_index("timestamp").sort_index()[keep]

        # Immer cachen — auch leere DataFrames (delistete Ticker)
        # Verhindert erneute API-Calls bei jedem Engine-Start
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache)
        return df

    def get_daily_bars(self, ticker: str, from_date: str, to_date: str) -> pd.DataFrame:
        """
        Tages-OHLCV mit yfinance-Fallback fuer Zeitraeume > 2 Jahre.
        Strategie:
          1. yfinance-Cache pruefen (existiert -> direkt laden)
          2. Wenn Start-Datum > 2 Jahre zurueck -> yfinance direkt (Polygon Free-Plan Limit)
          3. Sonst: Polygon zuerst, bei leerem Ergebnis yfinance als Fallback
        """
        yf_cache = self._yfinance_cache_path(ticker, from_date, to_date)
        if yf_cache.exists():
            df = pd.read_parquet(yf_cache)
            if not df.empty:
                return df

        start_dt = datetime.strptime(from_date, "%Y-%m-%d")
        cutoff   = datetime.now() - timedelta(days=730)

        if start_dt < cutoff:
            # Zeitraum zu alt fuer Polygon Free-Plan -> direkt yfinance
            if self.verbose if hasattr(self, "verbose") else False:
                print(f"  [data] {ticker}: Start {from_date} > 2 Jahre -> yfinance")
            return self._fetch_yfinance(ticker, from_date, to_date, yf_cache)

        # Versuche Polygon zuerst
        df = self.get_bars(ticker, "day", from_date, to_date)
        if not df.empty:
            return df

        # Polygon-Fallback: yfinance
        print(f"  [data] {ticker}: Polygon leer -> yfinance Fallback")
        return self._fetch_yfinance(ticker, from_date, to_date, yf_cache)

    def get_minute_bars(
        self, ticker: str, from_date: str, to_date: str, multiplier: int = 1
    ) -> pd.DataFrame:
        """
        Minuten-Bars in 90-Tage-Chunks (Polygon-Limit: ~50k Bars/Request).
        Assembled DataFrame über gesamten Zeitraum.
        """
        from_dt = datetime.strptime(from_date, "%Y-%m-%d")
        to_dt   = datetime.strptime(to_date,   "%Y-%m-%d")
        chunks: list[pd.DataFrame] = []

        chunk_start = from_dt
        while chunk_start <= to_dt:
            chunk_end = min(chunk_start + timedelta(days=89), to_dt)
            cs = chunk_start.strftime("%Y-%m-%d")
            ce = chunk_end.strftime("%Y-%m-%d")
            try:
                chunk = self.get_bars(ticker, "minute", cs, ce, multiplier)
                if not chunk.empty:
                    chunks.append(chunk)
            except Exception as exc:
                print(f"  [polygon] WARN {ticker} minute {cs}–{ce}: {exc}")
            chunk_start = chunk_end + timedelta(days=1)

        if not chunks:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "vwap"])
        return pd.concat(chunks).sort_index().drop_duplicates()

    # ── News ───────────────────────────────────────────────────────────────────

    def get_news(
        self,
        ticker:         str,
        published_gte:  str,   # 'YYYY-MM-DD'
        published_lte:  str,   # 'YYYY-MM-DD'
        limit:          int = 10,
    ) -> list[dict]:
        """
        Historische News für einen Ticker bis zu einem bestimmten Datum.
        Kein lokales Caching (News sind klein, Polygon hat eigene Pagination).
        """
        url    = f"{BASE_URL}/v2/reference/news"
        params = {
            "ticker":              ticker,
            "published_utc.gte":   f"{published_gte}T00:00:00Z",
            "published_utc.lte":   f"{published_lte}T23:59:59Z",
            "order":               "desc",
            "limit":               limit,
        }
        try:
            data = self._get(url, params)
            return data.get("results", [])
        except Exception:
            return []

    def get_news_sentiment_score(
        self,
        ticker:       str,
        as_of_date:   str,   # 'YYYY-MM-DD'
        lookback_days: int = 7,
    ) -> float:
        """
        Einfacher News-Sentiment-Score für backtesting Säule C.
        Analysiert Schlagwörter aus den letzten `lookback_days` Tagen.
        Gibt 0–100 zurück (50 = neutral).
        """
        from_dt = datetime.strptime(as_of_date, "%Y-%m-%d") - timedelta(days=lookback_days)
        news = self.get_news(
            ticker,
            from_dt.strftime("%Y-%m-%d"),
            as_of_date,
            limit=15,
        )
        if not news:
            return 50.0

        bullish_kw = {
            "beat", "beats", "surge", "surges", "jump", "jumps", "rise", "rises",
            "record", "profit", "upgrade", "strong", "growth", "positive", "buy",
            "exceed", "exceeds", "outperform", "rally", "rallies", "gain", "gains",
            "approval", "approved", "breakthrough", "launch",
        }
        bearish_kw = {
            "miss", "misses", "fall", "falls", "drop", "drops", "decline",
            "downgrade", "loss", "losses", "weak", "negative", "sell", "short",
            "disappoint", "disappoints", "cut", "cuts", "below", "warning",
            "investigation", "lawsuit", "recall", "bankruptcy", "fraud",
        }

        bull_count = 0
        bear_count = 0
        for article in news:
            title = (article.get("title", "") + " " + article.get("description", "")).lower()
            words = set(title.split())
            bull_count += len(words & bullish_kw)
            bear_count += len(words & bearish_kw)

        total = bull_count + bear_count
        if total == 0:
            return 50.0

        # Score: 50 neutral, höher = bullisher
        raw = bull_count / total        # 0.0 – 1.0
        score = 20.0 + raw * 60.0      # 20 (rein bärish) – 80 (rein bullish)
        return round(score, 1)

    # ── Ticker Details (Market Cap etc.) ───────────────────────────────────────

    def get_ticker_details(self, ticker: str) -> dict:
        """
        Ticker-Metadaten: Name, Market Cap, Sektor, SIC-Code.
        Gecacht als JSON-Datei (Market Cap ändert sich täglich, aber für
        Kategorisierung reicht eine Momentaufnahme).
        """
        cache = self._details_cache_path(ticker)
        if cache.exists():
            try:
                return json.loads(cache.read_text(encoding="utf-8"))
            except Exception:
                pass

        url = f"{BASE_URL}/v3/reference/tickers/{ticker}"
        try:
            data   = self._get(url)
            result = data.get("results", {})
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            return result
        except Exception:
            return {}

    def get_market_cap(self, ticker: str) -> Optional[float]:
        """Market Cap aus Ticker-Details. None wenn nicht verfügbar."""
        details = self.get_ticker_details(ticker)
        mc = details.get("market_cap")
        return float(mc) if mc else None

    # ── Batch-Prefetch ─────────────────────────────────────────────────────────

    def prefetch_tickers(
        self,
        tickers:          list[str],
        from_date:        str,
        to_date:          str,
        include_minutes:  bool = False,
        verbose:          bool = True,
    ) -> dict[str, bool]:
        """
        Lädt und cached Tages-Bars (+ optional Minuten-Bars) für alle Ticker.
        Gibt {ticker: success} zurück.
        Beim zweiten Aufruf sofort fertig (alles schon gecacht).
        """
        results: dict[str, bool] = {}
        total = len(tickers)

        for i, ticker in enumerate(tickers, 1):
            if verbose:
                print(f"  [{i:>3}/{total}] Prefetch {ticker:<12} daily …", end="", flush=True)
            try:
                df = self.get_daily_bars(ticker, from_date, to_date)
                ok = not df.empty
                if verbose:
                    bars = len(df) if ok else 0
                    print(f" {bars} Bars {'OK' if ok else 'X'}")
            except Exception as exc:
                ok = False
                if verbose:
                    print(f" FEHLER: {exc}")

            results[ticker] = ok

            if include_minutes and ok:
                if verbose:
                    print(f"         {ticker:<12} minute-bars …", end="", flush=True)
                try:
                    mdf = self.get_minute_bars(ticker, from_date, to_date)
                    if verbose:
                        print(f" {len(mdf)} Bars OK")
                except Exception as exc:
                    if verbose:
                        print(f" FEHLER: {exc}")

        return results

    # ── Hilfsfunktionen ────────────────────────────────────────────────────────

    def trading_days_in_range(self, from_date: str, to_date: str) -> list[str]:
        """
        Liste aller US-Handelstage zwischen from_date und to_date.
        Nutzt SPY als Proxy (Handelstage = Tage wo SPY Daten hat).
        """
        df = self.get_daily_bars("SPY", from_date, to_date)
        if df.empty:
            return []
        return [d.strftime("%Y-%m-%d") for d in df.index.normalize().unique()]

    def get_last_close(self, ticker: str, as_of_date: str) -> Optional[float]:
        """Schlusskurs des letzten Handelstages vor oder an as_of_date."""
        # Puffer: 7 Tage zurückgehen um Wochenenden/Feiertage zu überbrücken
        from_dt = (datetime.strptime(as_of_date, "%Y-%m-%d") - timedelta(days=7))
        df = self.get_daily_bars(ticker, from_dt.strftime("%Y-%m-%d"), as_of_date)
        if df.empty:
            return None
        return float(df["close"].iloc[-1])
