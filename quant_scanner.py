#!/usr/bin/env python3
from __future__ import annotations
"""
quant_scanner.py  -  Quantitativer Markt-Trigger für Gamebreaking
===================================================================
Überwacht alle Watchlist-Ticker alle 30 Sekunden auf:

  Trigger 1 (VOLUME_EXPLOSION):  Aktuelles Volumen > 300% des 20-Perioden-Ø
  Trigger 2 (VOLATILITY_SPIKE):  Preisbewegung > 1.5% innerhalb von 5 Minuten

Bei Trigger:
  → quant_triggers.json  (wird von analyst_stocks.py sofort verarbeitet)
  → quant_alerts.json    (wird im Dashboard als QUANT ALERTS angezeigt)
  → Sektor-Trend (≥2 Ticker gleicher Sektor) → sector_trigger.json für forecast_analyst.py

clientId=25  (MCP=1, dashboard=11, analyst=20, forecast=21, executor=30)
"""

import sys, os
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import asyncio, json, shutil, datetime, time as _time, statistics
from pathlib import Path

# ── Paper-Mode Config ─────────────────────────────────────────────────────────
try:
    from config import PAPER_MODE
except ImportError:
    PAPER_MODE = False

# ── Dependencies ───────────────────────────────────────────────────────────────
if not PAPER_MODE:
    try:
        from ib_insync import IB, Stock, Crypto, util
        util.patchAsyncio()
    except ImportError:
        print("[ERROR] pip install ib_insync")
        sys.exit(1)
else:
    IB = None  # type: ignore
    try:
        import market_data as _md
        from collections import namedtuple
        _BarData = namedtuple("_BarData", ["close", "volume"])
    except ImportError as e:
        print(f"[ERROR] market_data: {e}")
        sys.exit(1)

# ── Konfiguration ──────────────────────────────────────────────────────────────
IBKR_HOST             = "127.0.0.1"
IBKR_PORT             = 7497
CLIENT_ID             = 25              # Kein Konflikt mit anderen Prozessen
SCAN_INTERVAL_S       = 30             # Sekunden zwischen Scan-Zyklen
VOLUME_PERIODS        = 20             # Anzahl Perioden für Volumen-Baseline
VOLUME_SPIKE_FACTOR   = 3.0            # 300% = 3x Normalvolumen
VOLATILITY_THRESHOLD  = 0.015          # 1.5% Preisbewegung in 5 Minuten
SECTOR_TREND_MIN      = 2              # Mindest-Ticker für Sektor-Trend
COOLDOWN_SECONDS      = 300            # 5 Min Cooldown pro Ticker (kein Spam)
MAX_ALERTS            = 20             # Maximale Einträge in quant_alerts.json
MAX_PENDING_TRIGGERS  = 10             # Max unverarbeitete Trigger

QUANT_ALERTS_FILE    = Path("quant_alerts.json")
QUANT_TRIGGERS_FILE  = Path("quant_triggers.json")
SECTOR_TRIGGER_FILE  = Path("sector_trigger.json")
HOT_SYMBOLS_FILE     = Path("hot_symbols.json")    # Von scanner_engine.py geschrieben
HOT_INJECT_MAX       = 15                          # Max. Hot-Stocks pro Zyklus

# ── Cross-Asset Correlation: Global Leaders (Säule D) ─────────────────────────
GLOBAL_LEADERS        = ["SPY", "QQQ", "GLD"]   # Macro-Trend-Indikatoren
VIX_SYMBOL            = "VIX"                    # Volatility-Index (CBOE)
LEADER_BARS_NEEDED    = 12                        # 5-Min-Bars für Trend-Berechnung
LEADER_UPDATE_EVERY   = 4                         # Alle N Zyklen Market Context aktualisieren
VIX_HIGH_THRESH       = 25.0                      # VIX > 25 = RISK_OFF
VIX_LOW_THRESH        = 15.0                      # VIX < 15 = RISK_ON
MARKET_CTX_FILE       = Path("market_context.json")

# ── Dark-Pool Proxy: Whale Detection via Notional Volume ──────────────────────
WHALE_THRESHOLD_USD   = 1_000_000                 # 5-Min-Bar > $1M notional = Whale
MAX_WHALE_ALERTS      = 20
WHALE_ALERTS_FILE     = Path("whale_alerts.json")

# ── Adaptive Parameters: RL-Light Self-Optimizer ─────────────────────────────
BOT_PARAMS_FILE       = Path("bot_params.json")
TRADES_FILE           = Path("trades.xlsx")
DEFAULT_CONF_THRESH   = 0.70                      # Basis-Konfidenz
OPTIMIZE_WIN_RATE_MIN = 0.50                      # Unter 50% → Konfidenz anheben
OPTIMIZE_STEP         = 0.05                      # +5% pro Optimierungsschritt
OPTIMIZE_MAX_CONF     = 0.95                      # Deckel

# ── Watchlist (identisch mit analyst_stocks.py) ───────────────────────────────
WATCHLIST: dict[str, list[str]] = {
    "blue_chip":  ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA",
                   "JPM", "V", "UNH", "BRK", "XOM", "JNJ", "PG", "HD"],
    "mid_cap":    ["PLTR", "SOFI", "RIVN", "HOOD", "COIN", "RBLX", "DKNG",
                   "BYND", "OPEN", "UPST", "AFRM", "SNAP", "LYFT", "PINS"],
    "pennystock": ["CLOV", "MULN", "VERB", "ATER", "GNUS", "SNDL", "KOSS",
                   "BBIG", "PHUN", "VINC", "NKLA", "RIDE", "WKHS", "GOEV"],
    "crypto":     ["BTC", "ETH", "SOL", "BNB", "XRP", "DOGE",
                   "ADA", "AVAX", "LINK", "DOT"],
}
KNOWN_CRYPTO = set(WATCHLIST["crypto"])

ALL_TICKERS: list[tuple[str, str]] = [
    (sym, "CRYPTO" if sym in KNOWN_CRYPTO else "STK")
    for cat in WATCHLIST.values()
    for sym in cat
]

# ── Sektor-Zuordnung für Trend-Erkennung ──────────────────────────────────────
SECTOR_MAP: dict[str, str] = {
    "AAPL": "TECH", "MSFT": "TECH", "GOOGL": "TECH", "AMZN": "TECH",
    "META": "TECH", "NVDA": "TECH", "TSLA": "TECH", "PLTR": "TECH",
    "RBLX": "TECH", "SNAP": "TECH", "PINS": "TECH",
    "JPM":  "FINANCE", "V": "FINANCE", "UNH": "FINANCE",
    "COIN": "CRYPTO_STOCK", "HOOD": "CRYPTO_STOCK",
    "SOFI": "FINTECH", "AFRM": "FINTECH", "UPST": "FINTECH",
    "RIVN": "EV", "NKLA": "EV", "RIDE": "EV", "WKHS": "EV", "GOEV": "EV",
    "XOM":  "ENERGY", "BYND": "FOOD",
    "BTC":  "CRYPTO", "ETH": "CRYPTO", "SOL": "CRYPTO", "BNB": "CRYPTO",
    "XRP":  "CRYPTO", "DOGE": "CRYPTO", "ADA": "CRYPTO", "AVAX": "CRYPTO",
    "LINK": "CRYPTO", "DOT": "CRYPTO",
}

# ── Hot-Symbol Loader (von scanner_engine.py) ─────────────────────────────────
def _load_hot_tickers() -> list[tuple[str, str]]:
    """
    Liest hot_symbols.json und gibt die Top-Stocks als (symbol, sec_type)-Tupel zurück.
    Capped auf HOT_INJECT_MAX um den Scan-Zyklus nicht zu überlasten.
    """
    if not HOT_SYMBOLS_FILE.exists():
        return []
    try:
        data = json.loads(HOT_SYMBOLS_FILE.read_text(encoding="utf-8"))
        hot = data.get("hot_stocks", [])
        result = []
        for s in hot[:HOT_INJECT_MAX]:
            sym = s.get("symbol", "")
            if sym and len(sym) <= 5 and sym.isalpha():
                result.append((sym, s.get("sec_type", "STK")))
        return result
    except Exception:
        return []

# ── Cooldown-Tracking ──────────────────────────────────────────────────────────
_last_trigger: dict[str, float] = {}   # symbol → unix_ts

# ── Global Leader State (Cross-Asset Correlation) ─────────────────────────────
_leader_closes: dict[str, list[float]] = {}   # symbol → rolling closes
# Mutable state dict (vermeidet global-Rebinding Probleme)
_state: dict = {
    "scan_cycle":      0,
    "market_context":  {},   # Zuletzt berechneter Market Context
}


# ── Logging ────────────────────────────────────────────────────────────────────
def _ts() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]

def _log(tag: str, msg: str) -> None:
    print(f"[{_ts()}] [{tag:<18s}] {msg}")


# ── Atomic File I/O ────────────────────────────────────────────────────────────
def _atomic_write(path: Path, data: list | dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.move(str(tmp), str(path))

def _load_json(path: Path, default=None):
    if default is None:
        default = []
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default


# ── Alert / Trigger Schreibfunktionen ─────────────────────────────────────────
def write_quant_alert(alert: dict) -> None:
    """Schreibt einen QUANT ALERT in quant_alerts.json (Rolling Buffer, max 20)."""
    alerts = _load_json(QUANT_ALERTS_FILE)
    # Alten Eintrag für dasselbe Symbol ersetzen
    alerts = [a for a in alerts if a.get("symbol") != alert["symbol"]]
    alerts.insert(0, alert)
    alerts = alerts[:MAX_ALERTS]
    _atomic_write(QUANT_ALERTS_FILE, alerts)


def write_quant_trigger(trigger: dict) -> None:
    """
    Schreibt einen unverarbeiteten Trigger in quant_triggers.json.
    Wird von analyst_stocks.py aufgegriffen (processed=False → True nach Analyse).
    """
    triggers = _load_json(QUANT_TRIGGERS_FILE)
    # Nur unverarbeitete behalten + neuen anhängen
    pending = [t for t in triggers if not t.get("processed", False)]
    pending.append(trigger)
    pending = pending[-MAX_PENDING_TRIGGERS:]   # Rolling: max 10 ausstehende
    _atomic_write(QUANT_TRIGGERS_FILE, pending)


def write_sector_trigger(sector: str, symbols: list[str]) -> None:
    """Schreibt Sektor-Trend-Trigger für forecast_analyst.py."""
    data = {
        "timestamp":  datetime.datetime.now().isoformat(),
        "sector":     sector,
        "symbols":    symbols,
        "processed":  False,
        "note":       f"Quant-Scanner: {len(symbols)} Ticker in {sector} gleichzeitig ausgelöst",
    }
    _atomic_write(SECTOR_TRIGGER_FILE, data)
    _log("SECTOR-TREND", f"{sector}: {symbols} → {SECTOR_TRIGGER_FILE}")


# ── IBKR: Historische 5-Min-Bars ──────────────────────────────────────────────
def _build_contract(symbol: str, sec_type: str):
    if sec_type == "CRYPTO":
        return Crypto(symbol, "PAXOS", "USD")
    return Stock(symbol, "SMART", "USD")


def _get_bars_sync(ib: IB, symbol: str, sec_type: str) -> list:
    """
    Holt die letzten 21 abgeschlossenen 5-Min-Bars via reqHistoricalData.
    Gibt leere Liste zurück bei Fehler oder zu wenig Daten.
    """
    try:
        contract = _build_contract(symbol, sec_type)
        ib.qualifyContracts(contract)
        use_rth = sec_type != "CRYPTO"    # Krypto: 24h, Aktien: RTH
        bars = ib.reqHistoricalData(
            contract,
            endDateTime="",
            durationStr="1 D",
            barSizeSetting="5 mins",
            whatToShow="TRADES",
            useRTH=use_rth,
            keepUpToDate=False,
        )
        return list(bars) if bars else []
    except Exception as exc:
        _log("BAR-ERR", f"{symbol}: {exc}")
        return []


def _get_bars_paper(symbol: str, sec_type: str) -> list:
    """Paper: 5-Min-Bars via Yahoo Finance, kompatibel mit check_triggers()."""
    try:
        df = _md.get_historical(symbol, sec_type, period="5d", interval="5m")
        if df is None or df.empty or len(df) < 2:
            return []
        bars = []
        for _, row in df.iterrows():
            c = float(row.get("Close", 0) or 0)
            v = float(row.get("Volume", 0) or 0)
            if c > 0:
                bars.append(_BarData(close=c, volume=v))
        return bars
    except Exception as exc:
        _log("BAR-ERR", f"{symbol}: {exc}")
        return []


async def get_bars(ib, symbol: str, sec_type: str) -> list:
    if PAPER_MODE:
        return await asyncio.to_thread(_get_bars_paper, symbol, sec_type)
    return await asyncio.to_thread(_get_bars_sync, ib, symbol, sec_type)


# ── Trigger-Erkennung ──────────────────────────────────────────────────────────
def check_triggers(bars: list, symbol: str) -> dict | None:
    """
    Prüft Volume-Explosion und Volatility-Spike auf Basis der letzten Bars.
    Gibt Trigger-Dict zurück oder None wenn kein Trigger.
    """
    if len(bars) < VOLUME_PERIODS + 1:
        return None   # Zu wenig Daten

    recent = bars[-(VOLUME_PERIODS + 1):]   # Letzte 21 Bars
    volumes  = [b.volume for b in recent]
    closes   = [b.close  for b in recent]

    # Volumen-Baseline: erste 20 Bars (nur Bars mit volume > 0)
    baseline_vols = [v for v in volumes[:VOLUME_PERIODS] if v and v > 0]
    if not baseline_vols:
        return None

    avg_vol     = sum(baseline_vols) / len(baseline_vols)
    current_vol = volumes[-1] or 0
    vol_ratio   = current_vol / avg_vol if avg_vol > 0 else 0.0

    # Volatilität: Preisänderung zwischen vorletztem und letztem Close (≈5 Min)
    prev_close    = closes[-2]
    current_close = closes[-1]
    vol_pct = 0.0
    if prev_close and prev_close > 0 and current_close and current_close > 0:
        vol_pct = abs(current_close - prev_close) / prev_close

    trigger_vol   = vol_ratio   >= VOLUME_SPIKE_FACTOR
    trigger_price = vol_pct     >= VOLATILITY_THRESHOLD

    if not trigger_vol and not trigger_price:
        return None

    if trigger_vol and trigger_price:
        trigger_type = "BOTH"
    elif trigger_vol:
        trigger_type = "VOLUME_EXPLOSION"
    else:
        trigger_type = "VOLATILITY_SPIKE"

    return {
        "trigger_type":    trigger_type,
        "vol_ratio":       round(vol_ratio, 2),
        "vol_pct":         round(vol_pct * 100, 3),
        "current_price":   round(current_close, 4),
        "avg_volume":      round(avg_vol, 0),
        "current_volume":  current_vol,
    }


# ── Cooldown-Prüfung ──────────────────────────────────────────────────────────
def is_on_cooldown(symbol: str) -> bool:
    last = _last_trigger.get(symbol, 0)
    return (_time.time() - last) < COOLDOWN_SECONDS

def set_cooldown(symbol: str) -> None:
    _last_trigger[symbol] = _time.time()


# ── Cross-Asset Correlation: Global Leader Helpers ────────────────────────────
def _get_leader_bars_sync(ib: IB, symbol: str) -> list[float]:
    """Holt die letzten LEADER_BARS_NEEDED 5-Min-Close-Preise für SPY/QQQ/GLD/VIX."""
    try:
        from ib_insync import Index
        if symbol == VIX_SYMBOL:
            contract = Index(symbol, "CBOE")
            what = "MIDPOINT"
        else:
            contract = Stock(symbol, "SMART", "USD")
            what = "TRADES"
        ib.qualifyContracts(contract)
        bars = ib.reqHistoricalData(
            contract,
            endDateTime="",
            durationStr="2 H",
            barSizeSetting="5 mins",
            whatToShow=what,
            useRTH=True,
            keepUpToDate=False,
        )
        closes = [b.close for b in (bars or []) if b.close and b.close > 0]
        return closes[-LEADER_BARS_NEEDED:] if closes else []
    except Exception as exc:
        _log("LEADER-ERR", f"{symbol}: {exc}")
        return []


def _pearson(xs: list[float], ys: list[float]) -> float:
    """Pearson-Korrelation zwischen zwei gleichlangen Listen (min 4 Punkte)."""
    n = min(len(xs), len(ys))
    if n < 4:
        return 0.0
    try:
        return statistics.correlation(xs[-n:], ys[-n:])
    except Exception:
        return 0.0


async def update_market_context(ib) -> dict:
    """
    Holt Bars für SPY, QQQ, GLD, VIX → berechnet Market Context Score (0–100).
    Schreibt Ergebnis in market_context.json.
    Säule D: Gewichtung 15% in der finalen Trade-Konfidenz.
    """
    all_symbols = GLOBAL_LEADERS + [VIX_SYMBOL]
    if PAPER_MODE:
        # Yahoo Finance 5-Min-Bars statt IBKR
        for sym in all_symbols:
            try:
                sec_type = "IND" if sym == VIX_SYMBOL else "STK"
                df = _md.get_historical(sym, sec_type, period="5d", interval="5m")
                if df is not None and not df.empty:
                    closes = [float(v) for v in df["Close"].dropna() if float(v) > 0]
                    if closes:
                        _leader_closes[sym] = closes[-LEADER_BARS_NEEDED:]
            except Exception as exc:
                _log("LEADER-ERR", f"{sym}: {exc}")
    else:
        results = await asyncio.gather(
            *[asyncio.to_thread(_get_leader_bars_sync, ib, sym) for sym in all_symbols],
            return_exceptions=True,
        )
        for sym, res in zip(all_symbols, results):
            if isinstance(res, list) and res:
                _leader_closes[sym] = res

    spy_c = _leader_closes.get("SPY", [])
    qqq_c = _leader_closes.get("QQQ", [])
    gld_c = _leader_closes.get("GLD", [])
    vix_c = _leader_closes.get(VIX_SYMBOL, [])

    def _trend(c: list[float]) -> str:
        if len(c) < 4:
            return "unknown"
        avg = sum(c[:-1]) / len(c[:-1])
        return "bullish" if c[-1] > avg else "bearish"

    spy_trend = _trend(spy_c)
    qqq_trend = _trend(qqq_c)
    gld_trend = _trend(gld_c)
    vix_now   = vix_c[-1] if vix_c else None

    # ── Market Score: Basis 50, dann additive Adjustments ────────────────────
    score = 50
    if spy_trend == "bullish":  score += 20
    elif spy_trend == "bearish": score -= 20
    if qqq_trend == "bullish":  score += 15
    elif qqq_trend == "bearish": score -= 15
    if gld_trend == "bullish":  score += 5
    if vix_now is not None:
        if vix_now < VIX_LOW_THRESH:   score += 10   # Sorglosigkeit → Risk-On
        elif vix_now > VIX_HIGH_THRESH: score -= 20  # Panik → Risk-Off
    score = max(0, min(100, score))

    regime = ("RISK_ON" if score >= 65 else "RISK_OFF" if score < 40 else "NEUTRAL")
    vix_regime = (
        "LOW"    if vix_now and vix_now < VIX_LOW_THRESH  else
        "HIGH"   if vix_now and vix_now > VIX_HIGH_THRESH else
        "MEDIUM"
    )

    ctx = {
        "timestamp":    datetime.datetime.now().isoformat(),
        "spy_trend":    spy_trend,
        "qqq_trend":    qqq_trend,
        "gld_trend":    gld_trend,
        "vix_level":    round(vix_now, 2) if vix_now else None,
        "vix_regime":   vix_regime,
        "market_score": score,
        "regime":       regime,
        "spy_price":    round(spy_c[-1], 2) if spy_c else None,
        "qqq_price":    round(qqq_c[-1], 2) if qqq_c else None,
    }
    _state["market_context"] = ctx
    _atomic_write(MARKET_CTX_FILE, ctx)
    _log("MARKET-CTX",
         f"SPY={spy_trend}  QQQ={qqq_trend}  "
         f"VIX={f'{vix_now:.1f}' if vix_now else 'N/A'}({vix_regime})  "
         f"→ {regime}  score={score}")
    return ctx


# ── Adaptive Parameters: RL-Light Self-Optimizer ─────────────────────────────
def _load_bot_params() -> dict:
    defaults = {
        "confidence_threshold": DEFAULT_CONF_THRESH,
        "optimization_count":   0,
        "last_win_rate":        None,
        "last_optimization":    None,
        "notes":               [],
    }
    if BOT_PARAMS_FILE.exists():
        try:
            defaults.update(json.loads(BOT_PARAMS_FILE.read_text(encoding="utf-8")))
        except Exception:
            pass
    return defaults


def self_optimize() -> None:
    """
    Liest trades.xlsx (oder trades.csv als Fallback) → berechnet Win-Rate.
    Win-Rate < 50%: Konfidenz-Schwelle automatisch um +5% anheben.
    Schreibt angepasste Parameter nach bot_params.json (gelesen von analyst_stocks.py).
    """
    params    = _load_bot_params()
    win_rate: float | None = None
    total_trades = 0

    # ── Excel-Primärquelle ────────────────────────────────────────────────────
    try:
        import openpyxl
        if TRADES_FILE.exists():
            wb = openpyxl.load_workbook(str(TRADES_FILE), read_only=True, data_only=True)
            ws = wb.active
            rows_iter = ws.iter_rows()
            headers = [str(c.value).lower().strip() if c.value else "" for c in next(rows_iter)]
            pnl_idx = next(
                (i for i, h in enumerate(headers) if any(k in h for k in ("pnl","profit","result","gain"))),
                None,
            )
            if pnl_idx is not None:
                pnls = []
                for row in rows_iter:
                    val = row[pnl_idx].value
                    if val is not None:
                        try: pnls.append(float(val))
                        except (TypeError, ValueError): pass
                if pnls:
                    total_trades = len(pnls)
                    win_rate = sum(1 for p in pnls if p > 0) / total_trades
            wb.close()
    except ImportError:
        pass
    except Exception as exc:
        _log("OPTIMIZE", f"trades.xlsx: {exc}")

    # ── CSV-Fallback ──────────────────────────────────────────────────────────
    if win_rate is None:
        csv_path = Path("trades.csv")
        if csv_path.exists():
            try:
                import csv
                with open(csv_path, encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    pnls = []
                    for row in reader:
                        for key in ("pnl", "profit", "result", "PnL", "Profit", "gain"):
                            if key in row:
                                try: pnls.append(float(row[key]))
                                except (ValueError, TypeError): pass
                                break
                if pnls:
                    total_trades = len(pnls)
                    win_rate = sum(1 for p in pnls if p > 0) / total_trades
            except Exception as exc:
                _log("OPTIMIZE", f"trades.csv: {exc}")

    if win_rate is None:
        _log("OPTIMIZE", "Keine Trades-Datei gefunden — überspringe.")
        return

    current_conf = float(params.get("confidence_threshold", DEFAULT_CONF_THRESH))
    note = (f"{datetime.date.today().isoformat()}: "
            f"Win-Rate={win_rate:.0%} ({total_trades} Trades)  "
            f"Konfidenz={current_conf:.0%}")

    if win_rate < OPTIMIZE_WIN_RATE_MIN:
        new_conf = min(current_conf + OPTIMIZE_STEP, OPTIMIZE_MAX_CONF)
        if new_conf > current_conf:
            note += f"  → ANGEPASST auf {new_conf:.0%}"
            _log("OPTIMIZE",
                 f"Win-Rate {win_rate:.0%} < 50%  →  Konfidenz "
                 f"{current_conf:.0%} → {new_conf:.0%} [+5%]")
            params["confidence_threshold"] = round(new_conf, 4)
            params["optimization_count"]   = int(params.get("optimization_count", 0)) + 1
            params["last_optimization"]    = datetime.datetime.now().isoformat()
    else:
        note += "  → OK"
        _log("OPTIMIZE", f"Win-Rate {win_rate:.0%} ≥ 50% — keine Anpassung.")

    params["last_win_rate"] = round(win_rate, 4)
    params["total_trades"]  = total_trades
    params["timestamp"]     = datetime.datetime.now().isoformat()
    notes = params.get("notes", [])
    if isinstance(notes, list):
        notes.append(note)
        params["notes"] = notes[-20:]
    _atomic_write(BOT_PARAMS_FILE, params)


# ── Dark-Pool Proxy: Whale Detection via Notional Volume ──────────────────────
def _check_whale_bar(bars: list, symbol: str, sec_type: str) -> dict | None:
    """
    Proxy für Dark-Pool / Institutional Activity:
    Wenn der letzte 5-Min-Bar einen Notional-Umsatz > $1M hat → Whale-Alert.
    """
    if not bars:
        return None
    last = bars[-1]
    try:
        price    = float(last.close or 0)
        volume   = float(last.volume or 0)
        if price <= 0 or volume <= 0:
            return None
        notional = price * volume
        if notional < WHALE_THRESHOLD_USD:
            return None
        return {
            "timestamp":    datetime.datetime.now().isoformat(),
            "symbol":       symbol,
            "sec_type":     sec_type,
            "price":        round(price, 4),
            "volume":       int(volume),
            "notional_usd": round(notional, 0),
            "alert":        "WHALE_BAR",
            "note":         f"5-Min-Bar: ${notional:,.0f} notional (institutional proxy)",
        }
    except Exception:
        return None


def write_whale_alert(alert: dict) -> None:
    """Schreibt Whale-Alert in whale_alerts.json + als Quant-Trigger."""
    whales = _load_json(WHALE_ALERTS_FILE)
    # Ältere Einträge des gleichen Symbols entfernen (Deduplizierung)
    cutoff = _time.time() - 300
    whales = [
        w for w in whales
        if not (
            w.get("symbol") == alert["symbol"] and
            datetime.datetime.fromisoformat(w.get("timestamp", "1970-01-01")).timestamp() >= cutoff
        )
    ]
    whales.insert(0, alert)
    _atomic_write(WHALE_ALERTS_FILE, whales[:MAX_WHALE_ALERTS])
    _log("WHALE", f"{alert['symbol']}  ${alert['notional_usd']:,.0f} notional/5min")

    # Als Quant-Trigger → analyst_stocks.py Express-Analyse
    write_quant_trigger({
        "timestamp":       alert["timestamp"],
        "symbol":          alert["symbol"],
        "sec_type":        alert["sec_type"],
        "trigger_type":    "WHALE_BAR",
        "vol_ratio":       0.0,
        "vol_pct":         0.0,
        "current_price":   alert["price"],
        "anomaly_context": (
            f"WHALE-ALERT: 5-Min-Bar mit ${alert['notional_usd']:,.0f} Notional "
            f"(Vol: {alert['volume']:,} @ ${alert['price']:.4f}). "
            f"Mögliche institutionelle Akkumulation/Distribution — sofort analysieren."
        ),
        "processed": False,
    })


# ── Sektor-Trend-Erkennung ────────────────────────────────────────────────────
def detect_sector_trend(triggered: list[str]) -> tuple[str | None, list[str]]:
    """
    Gibt (sector_name, [symbols]) zurück wenn ≥2 Ticker aus dem gleichen Sektor.
    """
    sector_counts: dict[str, list[str]] = {}
    for sym in triggered:
        sector = SECTOR_MAP.get(sym, "OTHER")
        sector_counts.setdefault(sector, []).append(sym)
    for sector, syms in sector_counts.items():
        if len(syms) >= SECTOR_TREND_MIN:
            return sector, syms
    return None, []


# ── Haupt-Scan-Zyklus ─────────────────────────────────────────────────────────
async def run_scan_cycle(ib: IB, scan_nr: int) -> None:
    _state["scan_cycle"] += 1

    # ── Market Context alle N Zyklen aktualisieren ────────────────────────────
    if _state["scan_cycle"] % LEADER_UPDATE_EVERY == 1:
        try:
            await update_market_context(ib)
        except Exception as exc:
            _log("MARKET-CTX", f"Fehler: {exc}")

    market_ctx = _state.get("market_context", {})
    triggered_symbols: list[str] = []

    # ── Hot-Symbol-Injection: frische Scanner-Ergebnisse einmischen ──────────
    hot_additions = _load_hot_tickers()
    existing_syms = {s for s, _ in ALL_TICKERS}
    new_hot = [(s, t) for s, t in hot_additions if s not in existing_syms]
    if new_hot:
        _log("HOT-INJECT", f"{len(new_hot)} neue Hot-Stocks: {[s for s,_ in new_hot[:5]]}…")
    cycle_tickers = ALL_TICKERS + new_hot

    for symbol, sec_type in cycle_tickers:
        bars = await get_bars(ib, symbol, sec_type)

        # ── Whale-Detection (unabhängig vom Cooldown) ─────────────────────────
        whale = _check_whale_bar(bars, symbol, sec_type)
        if whale:
            write_whale_alert(whale)
            # Quant-Alert für Dashboard
            write_quant_alert({
                "timestamp":    whale["timestamp"],
                "symbol":       symbol,
                "sec_type":     sec_type,
                "trigger_type": "WHALE_BAR",
                "vol_ratio":    0.0,
                "vol_pct":      0.0,
                "current_price": whale["price"],
                "avg_volume":   0,
                "current_volume": whale["volume"],
                "notional_usd": whale["notional_usd"],
                "status":       "PENDING_ANALYSIS",
                "label":        f"WHALE ${whale['notional_usd']/1e6:.1f}M notional",
            })

        if is_on_cooldown(symbol):
            continue

        result = check_triggers(bars, symbol)

        if not result:
            continue

        set_cooldown(symbol)
        triggered_symbols.append(symbol)

        trigger_type  = result["trigger_type"]
        vol_ratio     = result["vol_ratio"]
        vol_pct       = result["vol_pct"]
        current_price = result["current_price"]

        # Mensch-lesbares Label
        if trigger_type == "VOLUME_EXPLOSION":
            label = f"VOL {vol_ratio:.1f}x Ø"
        elif trigger_type == "VOLATILITY_SPIKE":
            label = f"MOVE {vol_pct:.2f}%/5min"
        else:
            label = f"VOL {vol_ratio:.1f}x + MOVE {vol_pct:.2f}%"

        _log(f"TRIGGER {trigger_type}", f"{symbol:<6s}  {label}  @ ${current_price:.4f}")

        now = datetime.datetime.now().isoformat()

        # ── quant_alerts.json (Dashboard) ─────────────────────────────────────
        alert = {
            "timestamp":     now,
            "symbol":        symbol,
            "sec_type":      sec_type,
            "trigger_type":  trigger_type,
            "vol_ratio":     vol_ratio,
            "vol_pct":       vol_pct,
            "current_price": current_price,
            "avg_volume":    result["avg_volume"],
            "current_volume": result["current_volume"],
            "status":        "PENDING_ANALYSIS",
            "label":         label,
        }
        write_quant_alert(alert)

        # ── quant_triggers.json (→ analyst_stocks.py Express-Analyse) ─────────
        regime_str = market_ctx.get("regime", "UNKNOWN")
        mkt_score  = market_ctx.get("market_score", 50)
        anomaly_context = (
            f"MARKET ANOMALY DETECTED: {symbol} zeigt massives Volumen/Volatilität. "
            f"Finde den Grund und bewerte die Trade-Chance.\n"
            f"Trigger: {trigger_type} | {label} | Preis: ${current_price:.4f}\n"
            f"Makro-Kontext (Säule D): Regime={regime_str} "
            f"SPY={market_ctx.get('spy_trend','?')} "
            f"QQQ={market_ctx.get('qqq_trend','?')} "
            f"VIX={market_ctx.get('vix_level','?')}({market_ctx.get('vix_regime','?')}) "
            f"Market-Score={mkt_score}/100"
        )
        trigger = {
            "timestamp":       now,
            "symbol":          symbol,
            "sec_type":        sec_type,
            "trigger_type":    trigger_type,
            "vol_ratio":       vol_ratio,
            "vol_pct":         vol_pct,
            "current_price":   current_price,
            "anomaly_context": anomaly_context,
            "market_context":  market_ctx,
            "processed":       False,
        }
        write_quant_trigger(trigger)

        if not PAPER_MODE:
            await asyncio.sleep(0.5)   # IBKR Rate-Limit zwischen Tickers

    # ── Sektor-Trend-Erkennung ─────────────────────────────────────────────────
    if len(triggered_symbols) >= SECTOR_TREND_MIN:
        sector, sector_syms = detect_sector_trend(triggered_symbols)
        if sector:
            write_sector_trigger(sector, sector_syms)

    if triggered_symbols:
        _log(f"SCAN #{scan_nr}", f"{len(triggered_symbols)} Trigger: {triggered_symbols}")
    else:
        _log(f"SCAN #{scan_nr}", f"Keine Trigger ({len(ALL_TICKERS)} Ticker geprüft)")


# ── Hauptschleife ──────────────────────────────────────────────────────────────
async def main() -> None:
    print("=" * 68)
    print("  GAMEBREAKING  –  Quant-Scanner")
    print(f"  Trigger 1:  Volumen > {VOLUME_SPIKE_FACTOR:.0f}x Ø ({VOLUME_PERIODS} Perioden 5-Min-Bars)")
    print(f"  Trigger 2:  Preisbewegung > {VOLATILITY_THRESHOLD*100:.1f}% in 5 Minuten")
    print(f"  Sektor-Trend:  ≥{SECTOR_TREND_MIN} Ticker gleicher Sektor")
    mode_str = "PAPER (Yahoo Finance)" if PAPER_MODE else f"LIVE (IBKR {IBKR_HOST}:{IBKR_PORT})"
    print(f"  Modus:          {mode_str}")
    print(f"  Scan-Intervall: {SCAN_INTERVAL_S}s  |  Cooldown: {COOLDOWN_SECONDS}s")
    print(f"  Output:  {QUANT_ALERTS_FILE}  |  {QUANT_TRIGGERS_FILE}")
    print("=" * 68)

    # ── Adaptive Parameter: beim Start einmalig optimieren ───────────────────
    _log("OPTIMIZE", "Starte Self-Optimizer (trades.xlsx / trades.csv) …")
    try:
        self_optimize()
    except Exception as exc:
        _log("OPTIMIZE", f"Fehler: {exc}")

    ib = None
    if not PAPER_MODE:
        _log("IBKR", f"Verbinde {IBKR_HOST}:{IBKR_PORT} clientId={CLIENT_ID} ...")
        try:
            ib = IB()
            await ib.connectAsync(IBKR_HOST, IBKR_PORT, clientId=CLIENT_ID, readonly=True)
            account = ib.managedAccounts()[0] if ib.managedAccounts() else "?"
            _log("IBKR", f"OK  Account={account}")
        except Exception as exc:
            _log("IBKR", f"Verbindung fehlgeschlagen: {exc}")
            sys.exit(1)
    else:
        _log("PAPER", "Kein IBKR – Yahoo Finance für Bars & Market Context")

    scan_nr = 0
    while True:
        scan_nr += 1
        try:
            await run_scan_cycle(ib, scan_nr)
        except Exception as exc:
            _log("ERROR", f"Scan #{scan_nr}: {exc}")

        next_at = (
            datetime.datetime.now() + datetime.timedelta(seconds=SCAN_INTERVAL_S)
        ).strftime("%H:%M:%S")
        _log("SLEEP", f"Nächster Scan ~{next_at}")
        await asyncio.sleep(SCAN_INTERVAL_S)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[EXIT] quant_scanner.py beendet.")
