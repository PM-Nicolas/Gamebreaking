#!/usr/bin/env python3
"""
market_data.py — Kostenloser Marktdaten-Provider via Yahoo Finance
==================================================================
Wird automatisch genutzt wenn PAPER_MODE = True (config.py).
Kein IBKR-Kontakt erforderlich.

Unterstützte Asset-Klassen:
  STK    → US-Aktien        (AAPL → AAPL)
  CRYPTO → Kryptowährungen  (BTC  → BTC-USD)
  FUT    → Futures          (GC   → GC=F)
  CASH   → Forex            (EURUSD → EURUSD=X)
  CMDTY  → Commodities      (wie FUT behandelt)

Caching:
  Preise:    15 Sek TTL   (akzeptabel für Paper-Trading-Simulation)
  MarketCap: 3600 Sek TTL (1 Stunde)
"""

import sys
import time
import threading

try:
    import yfinance as yf
    _YF_OK = True
except ImportError:
    _YF_OK = False
    print("[market_data] WARNUNG: yfinance nicht installiert → pip install yfinance")

try:
    from config import YF_FUTURES_MAP, YF_FOREX_MAP, EUR_USD_FALLBACK
except ImportError:
    YF_FUTURES_MAP  = {"GC": "GC=F", "CL": "CL=F", "ES": "ES=F", "NQ": "NQ=F"}
    YF_FOREX_MAP    = {"EURUSD": "EURUSD=X"}
    EUR_USD_FALLBACK = 1.08

# ── Caches ────────────────────────────────────────────────────────────────────
_price_cache:  dict[str, tuple[float, float]]        = {}  # key → (ts, price)
_mktcap_cache: dict[str, tuple[float, float | None]] = {}  # sym → (ts, cap)
_cache_lock    = threading.Lock()
_mktcap_lock   = threading.Lock()

PRICE_TTL  = 15.0    # Sekunden
MKTCAP_TTL = 3600.0  # Sekunden


# ── Symbol-Konvertierung ──────────────────────────────────────────────────────
_IND_MAP: dict[str, str] = {
    "VIX":  "^VIX",
    "GSPC": "^GSPC",
    "DJI":  "^DJI",
    "IXIC": "^IXIC",
    "RUT":  "^RUT",
    "TNX":  "^TNX",
}

def _yf_symbol(symbol: str, sec_type: str) -> str:
    """Konvertiert IBKR-Symbol → Yahoo Finance Ticker."""
    st = sec_type.upper()
    if st == "CRYPTO":
        return f"{symbol.upper()}-USD"
    if st in ("FUT", "CONTFUT", "CMDTY"):
        return YF_FUTURES_MAP.get(symbol.upper(), f"{symbol.upper()}=F")
    if st == "CASH":
        return YF_FOREX_MAP.get(symbol.upper(), f"{symbol.upper()}=X")
    if st == "IND":
        return _IND_MAP.get(symbol.upper(), f"^{symbol.upper()}")
    return symbol.upper()   # STK / OPT


# ── Preis-Abruf ───────────────────────────────────────────────────────────────
def get_price(symbol: str, sec_type: str = "STK") -> float | None:
    """
    Aktueller Preis via Yahoo Finance, gecacht 15 Sek.
    Nutzt fast_info für minimale Latenz.
    """
    if not _YF_OK:
        return None

    key = f"{symbol.upper()}:{sec_type.upper()}"
    now = time.time()

    with _cache_lock:
        entry = _price_cache.get(key)
        if entry and (now - entry[0]) < PRICE_TTL:
            return entry[1]

    try:
        yf_sym = _yf_symbol(symbol, sec_type)
        tk     = yf.Ticker(yf_sym)
        fi     = tk.fast_info

        price: float | None = None
        for attr in ("last_price", "previous_close", "regular_market_price"):
            val = getattr(fi, attr, None)
            if val and float(val) > 0:
                price = float(val)
                break

        if price and price > 0:
            with _cache_lock:
                _price_cache[key] = (time.time(), price)
            return price
    except Exception:
        pass
    return None


def get_price_batch(symbols: list[tuple[str, str]]) -> dict[str, float]:
    """
    Holt Preise für mehrere Symbole parallel (Thread-Pool).
    symbols: [(symbol, sec_type), ...]
    Gibt {symbol: price} zurück.
    """
    results: dict[str, float] = {}
    threads: list[threading.Thread] = []
    lock = threading.Lock()

    def _fetch(sym: str, stype: str) -> None:
        p = get_price(sym, stype)
        if p:
            with lock:
                results[sym] = p

    for sym, stype in symbols:
        t = threading.Thread(target=_fetch, args=(sym, stype), daemon=True)
        t.start()
        threads.append(t)

    for t in threads:
        t.join(timeout=10.0)

    return results


# ── Market Cap ────────────────────────────────────────────────────────────────
def get_market_cap(symbol: str) -> float | None:
    """
    Market Cap via Yahoo Finance, gecacht 1 Stunde.
    Gibt Wert in USD zurück oder None wenn nicht verfügbar.
    """
    if not _YF_OK:
        return None

    now = time.time()
    with _mktcap_lock:
        entry = _mktcap_cache.get(symbol.upper())
        if entry and (now - entry[0]) < MKTCAP_TTL:
            return entry[1]

    cap: float | None = None
    try:
        tk   = yf.Ticker(symbol.upper())
        info = tk.info
        raw  = info.get("marketCap") or info.get("market_cap")
        if raw:
            cap = float(raw)
    except Exception:
        pass

    with _mktcap_lock:
        _mktcap_cache[symbol.upper()] = (time.time(), cap)
    return cap


# ── EUR/USD ───────────────────────────────────────────────────────────────────
def get_eur_usd() -> float:
    """Aktueller EUR/USD-Kurs via Yahoo Finance. Fallback: 1.08."""
    p = get_price("EURUSD", "CASH")
    return p if (p and p > 0) else EUR_USD_FALLBACK


# ── Historische OHLCV-Daten ───────────────────────────────────────────────────
def get_historical(
    symbol:   str,
    sec_type: str  = "STK",
    period:   str  = "30d",
    interval: str  = "1d",
):
    """
    OHLCV-Daten via yfinance als pandas DataFrame.
    Spalten: Open, High, Low, Close, Volume  (flaches Index).
    Gibt None bei Fehler oder leeren Daten zurück.
    """
    if not _YF_OK:
        return None
    try:
        yf_sym = _yf_symbol(symbol, sec_type)
        df = yf.download(
            yf_sym, period=period, interval=interval,
            progress=False, auto_adjust=True,
        )
        if df is None or df.empty:
            return None
        # yfinance gibt bei manchen Versionen MultiIndex-Spalten zurück
        # z.B. ('Close', 'AAPL') → flatten auf 'Close'
        if isinstance(df.columns, __import__('pandas').MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df
    except Exception:
        pass
    return None
