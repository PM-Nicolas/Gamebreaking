#!/usr/bin/env python3
from __future__ import annotations   # Alle Annotationen lazy → kein NameError bei optionalen Imports
"""
analyst_stocks.py  -  IBKR Intelligence & Hot-Reload Signal Engine
=============================================================
Zwei Betriebsmodi:

  HOT-RELOAD  (14:30 - 21:00 CET, Markt offen)
    -> Endlosschleife: scannt alle Watchlist-Ticker in rotierenden Batches
    -> Sofortiger targets.json-Schreibvorgang wenn Opus 'Gamechanger' erkennt
    -> opportunity_score 1-100 bestimmt Prioritaet im executor.py

  NACHT / WOCHENENDE
    -> Vollstaendiger Scan alle 5 Min
    -> Ergebnis in signals.json + watchlist.json

Architektur:
  Exa AI (Neural Search) -> Keyword-Filter -> Opus 4.6 (Extended Thinking)
  -> targets.json (Gamechanger, Score >= 80) | signals.json (normal)

Pakete: pip install ib_insync anthropic exa-py
"""

import sys, os
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import asyncio, json, re, uuid, datetime, shutil, time as _time
from pathlib import Path

# ── Paper-Mode Config ─────────────────────────────────────────────────────────
try:
    from config import PAPER_MODE
except ImportError:
    PAPER_MODE = False

# ── Trading Rules (Self-Learning Knowledge Base) ──────────────────────────────
RULES_FILE = Path("trading_rules_learned.md")

def _load_learned_rules() -> str:
    """Lädt die KI-generierten Handelsregeln aus vergangenen Trade-Reviews."""
    if not RULES_FILE.exists():
        return ""
    try:
        content = RULES_FILE.read_text(encoding="utf-8").strip()
        if not content or content.startswith("# Noch keine"):
            return ""
        # Nur die letzten ~3000 Zeichen (neueste Regeln priorisiert)
        return content[-3000:] if len(content) > 3000 else content
    except Exception:
        return ""

# ── Dependencies ──────────────────────────────────────────────────────────────
_missing: list[str] = []

if not PAPER_MODE:
    # Live-Modus: IBKR + Claude + Exa benötigt
    try:
        from ib_insync import IB, Stock, Crypto, Forex, util
        util.patchAsyncio()
    except ImportError:
        _missing.append("ib_insync")
    try:
        import anthropic
    except ImportError:
        _missing.append("anthropic")
    try:
        from exa_py import Exa
    except ImportError:
        _missing.append("exa-py")
else:
    # Paper-Modus: Yahoo Finance + lokale Signale
    IB = None  # type: ignore
    Exa = None  # type: ignore
    anthropic = None  # type: ignore
    try:
        import market_data as _md
        import local_signals as _ls
    except ImportError as e:
        _missing.append(f"market_data/local_signals ({e})")
    try:
        import yfinance  # noqa: F401
    except ImportError:
        _missing.append("yfinance")

if _missing:
    print(f"[ERROR] pip install {' '.join(_missing)}")
    if PAPER_MODE:
        print("  -> pip install yfinance")
    sys.exit(1)

# ── Konfiguration ─────────────────────────────────────────────────────────────
IBKR_HOST           = "127.0.0.1"
IBKR_PORT           = 7497
CLIENT_ID           = 20
AUTOPILOT_LIMIT_EUR = 150.0
CONFIDENCE_THRESH   = 0.50
GAMECHANGER_SCORE   = 60          # opportunity_score >= 60 -> targets.json (Quant-Modus: aggressiver)
EXTREME_WARN_USD    = 10_000_000
PENNYSTOCK_USD      = 300_000_000
PENNYSTOCK_MIN_QTY  = 50
THINKING_BUDGET     = 8_000
EUR_USD_FALLBACK    = 1.08
BATCH_SIZE          = 8           # Symbole pro Opus-Batch (parallel)
HOT_BATCH_PAUSE     = 3           # Sekunden zwischen Hot-Reload-Batches (Max-Speed)
NIGHT_SCAN_INTERVAL = 300         # 5 Min zwischen Nacht-Scans
EXA_API_KEY         = "2ae8acc3-10a5-4207-97d4-fe549ddc5ae4"
OPUS_MODEL          = "claude-opus-4-6"
SIGNALS_FILE        = Path("signals.json")
TARGETS_FILE        = Path("targets.json")
WATCHLIST_FILE      = Path("watchlist.json")
QUANT_TRIGGERS_FILE = Path("quant_triggers.json")   # Vom quant_scanner.py geschrieben
QUANT_ALERTS_FILE   = Path("quant_alerts.json")
MARKET_CTX_FILE     = Path("market_context.json")   # Vom quant_scanner.py geschrieben
BOT_PARAMS_FILE     = Path("bot_params.json")        # Adaptive Parameter (Self-Optimizer)
NEWS_VELOCITY_FILE  = Path("news_velocity.json")     # News-Speed Radar

# ── News-Velocity Radar ───────────────────────────────────────────────────────
NEWS_VEL_WINDOW     = 60    # Sekunden
NEWS_VEL_THRESHOLD  = 5     # 5+ Artikel in 60s → Extreme Event
_news_velocity: dict[str, list[tuple[float, int]]] = {}  # sym → [(ts, count), ...]

# ── Multi-Faktor Modell (Hedge-Fund 3-Säulen-Gewichtung) ──────────────────────
MF_WEIGHT_QUANT     = 0.40   # Säule A: Quant-Signal  (Volumen-Ausbruch + Momentum)
MF_WEIGHT_TECH      = 0.30   # Säule B: Technisches Setup (EMA, RSI, Mean Reversion)
MF_WEIGHT_NEWS      = 0.30   # Säule C: News & Sentiment  (Katalysator)
MF_NEWS_VETO_SCORE  = 20     # news_pillar_score <= 20 → Hard-Veto (extrem negativ)
MF_NEUTRAL_NEWS_MAX = 40     # news_pillar_score <= 40 gilt als neutral / leer
MF_AB_COMBO_THRESH  = 0.70   # A+B (gewichtet) >= 70 % → Trade auch ohne News
MF_CONFLUENZ_THRESH = 60     # Quant UND News >= 60 → Konfluenz-Detection
MF_CONFLUENZ_BOOST  = 1.20   # Konserviert als Referenz (nicht mehr primär für Sizing)

# ── Universal Conviction Scaling ──────────────────────────────────────────────
# Positionsgröße wird ausschließlich durch den Multi-Faktor-Score bestimmt.
# Asset-Klasse ist für die Größe irrelevant — gleiche Behandlung für STK/CASH/FUT/CRYPTO.
CONVICTION_THRESH_2X  = 0.90   # >90% Konfidenz  → Hedgefonds-Conviction (2.0×)
CONVICTION_THRESH_15X = 0.80   # >80% Konfidenz  → Strong Trade           (1.5×)
CONVICTION_THRESH_1X  = 0.70   # ≥70% Konfidenz  → Normaler Trade         (1.0×)
CONVICTION_MULT_2X    = 2.0
CONVICTION_MULT_15X   = 1.5
CONVICTION_MULT_1X    = 1.0
SECTOR_CAP_PCT        = 0.20   # Hartes Sektor-Limit: 20% des Kapitals pro Asset-Klasse

# ── Asset-Klassen-Kalibrierung (für dynamische Multi-Faktor-Gewichtung) ───────
ASSET_TYPES: dict[str, str] = {
    "STK":    "US-Aktie",
    "CRYPTO": "Kryptowährung",
    "CASH":   "Forex-Pair",
    "FUT":    "Futures/Commodity",
    "CMDTY":  "Commodity",
}

ASSET_CLASS_PROFILES: dict[str, dict] = {
    "STK": {
        "name":            "US-Aktie",
        "vol_norm":        "1–3% Tagesschwankung = normal",
        "move_signal":     "3–5% Move = signifikant | 10%+ = Gamechanger",
        "move_noise":      "< 1% = Rauschen",
        "vol_spike":       "3× Ø-Volumen = echter Ausbruch",
        "catalyst_weight": "HOCH — Earnings/News/Catalyst dominieren Einzelaktien",
        "quant_weight":    "MITTEL — Volumen-Ausbrüche zuverlässig",
        "key_risk":        "Earnings-Surprise, Delisting, Liquiditätslücken",
    },
    "CRYPTO": {
        "name":            "Kryptowährung",
        "vol_norm":        "3–10% Tagesschwankung = normal",
        "move_signal":     "5–10% Move = signifikant | 20%+ = Gamechanger",
        "move_noise":      "< 3% = Rauschen",
        "vol_spike":       "4× Ø-Volumen = echter Ausbruch",
        "catalyst_weight": "MITTEL — Sentiment und Marktzyklen dominieren",
        "quant_weight":    "HOCH — Momentum-Signale sehr stark",
        "key_risk":        "Exchange-Liquidität, Regulierung, Manipulation",
    },
    "CASH": {
        "name":            "Forex-Pair",
        "vol_norm":        "0.1–0.5% Tagesschwankung = normal",
        "move_signal":     "0.3% Move = signifikant | 1%+ = SENSATION (Multi-Sigma-Event)",
        "move_noise":      "< 0.05% = Rauschen",
        "vol_spike":       "2× Ø-Volumen = echter Ausbruch",
        "catalyst_weight": "SEHR HOCH — Zentralbank, Macro-Daten, Geopolitik dominieren",
        "quant_weight":    "NIEDRIG — Technische Signale weniger zuverlässig als bei Aktien",
        "key_risk":        "Carry-Unwind, Interventionen, Liquiditätslücken",
    },
    "FUT": {
        "name":            "Futures / Commodity",
        "vol_norm":        "0.5–2% Tagesschwankung = normal (Gold: 0.5%, Öl: 2%)",
        "move_signal":     "Gold: 1%+ = signifikant | Öl: 2%+ = signifikant | 3%+ = Gamechanger",
        "move_noise":      "< 0.3% = Rauschen",
        "vol_spike":       "2.5× Ø-Volumen = echter Ausbruch",
        "catalyst_weight": "SEHR HOCH — Geopolitik, Supply-Reports, OPEC dominieren",
        "quant_weight":    "MITTEL — Saisonalität und COT-Daten relevant",
        "key_risk":        "Roll-Kosten, Kontraktablauf, Force-Majeure-Events",
    },
}

# ── Watchlist: alle zu beobachtenden Ticker ───────────────────────────────────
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

# ── Momentum-Tracking (Preis-Bewegung > 2% in 30 Min) ────────────────────────
MOMENTUM_THRESH_PCT  = 0.02   # 2% Mindestbewegung
MOMENTUM_WINDOW_MIN  = 30     # Beobachtungsfenster in Minuten
_price_snapshots: dict[str, list[tuple[float, float]]] = {}  # sym -> [(price, unix_ts)]

def _record_price_momentum(symbol: str, price: float) -> bool:
    """
    Speichert Preis-Snapshot. Gibt True zurück wenn Bewegung > 2% in 30 Min.
    """
    now = _time.time()
    hist = _price_snapshots.setdefault(symbol, [])
    hist.append((price, now))
    # Behalte maximal 90 Minuten Daten
    _price_snapshots[symbol] = [(p, t) for p, t in hist if now - t <= 5400]
    # Referenzpreise aus dem 25-35-Minuten-Fenster (Mitte ~30 Min)
    refs = [(p, t) for p, t in hist if 25 * 60 <= now - t <= 35 * 60]
    if not refs:
        return False
    ref = refs[0][0]
    return ref > 0 and abs(price - ref) / ref >= MOMENTUM_THRESH_PCT

# Flache Liste: [(symbol, sec_type), ...]
ALL_TICKERS: list[tuple[str, str]] = [
    (sym, "CRYPTO" if sym in KNOWN_CRYPTO else "STK")
    for cat in WATCHLIST.values()
    for sym in cat
]

# Keyword-Filter: nur bei diesen Triggern laeuft Opus (Speed-Optimierung)
GAMECHANGER_KEYWORDS = {
    "fda", "approval", "earnings", "beat", "merger", "acquisition", "buyout",
    "bankruptcy", "sec", "investigation", "short squeeze", "catalyst",
    "breakout", "record", "guidance", "upgrade", "downgrade", "short seller",
    "halt", "circuit breaker", "lawsuit", "settlement", "ipo", "spin-off",
    "partnership", "contract", "deal", "revenue", "profit", "loss",
    "surprise", "unexpected", "major", "massive", "surge", "crash", "soar",
}

# Social-Media Domains fuer Hype-Spike-Erkennung
SOCIAL_DOMAINS = [
    "reddit.com", "x.com", "twitter.com",
    "stocktwits.com", "seekingalpha.com",
]
# Schluesselwoerter die auf viralen Hype hindeuten (vor offiziellen News)
HYPE_KEYWORDS = {
    "yolo", "moon", "squeeze", "short squeeze", "gamma squeeze",
    "to the moon", "apes", "wallstreetbets", "wsb", "buy the dip",
    "trending", "viral", "exploding", "ripping", "massive calls",
    "huge volume", "unusual options", "dark pool", "reddit", "meme",
}

TICKER_NOISE = {
    "THE", "AND", "FOR", "NOT", "ARE", "YOU", "BUT", "ALL", "CAN", "NEW",
    "HOW", "ITS", "HAS", "WAS", "HIS", "HER", "OUR", "OUT", "WHO", "NOW",
    "AI", "US", "CEO", "IPO", "SEC", "ETF", "GDP", "USD", "EUR", "API",
    "BREAKING", "NEWS", "STOCK", "MARKET", "TRADE", "HIGH", "LOW", "TOP",
    "BIG", "DAY", "WITH", "FROM", "INTO", "THIS", "THAT", "WILL", "HAVE",
}


# ── Millisekunden-Log ────────────────────────────────────────────────────────
def ms_log(symbol: str, score: int, action: str, detail: str = "") -> None:
    ts = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(
        f"[{ts}] [{symbol:<6s}] [S:{score:3d}] {action}"
        + (f"  {detail}" if detail else "")
    )


# ── Marktzeiten (Lokalzeit Berlin/Heidelberg) ─────────────────────────────────
def _now_cet() -> datetime.datetime:
    """Lokale PC-Zeit (Berlin/Heidelberg). Korrekt für CET und CEST."""
    return datetime.datetime.now()

def is_market_hours_de() -> bool:
    """14:30-21:00 Lokalzeit MEZ/MESZ = 09:30-16:00 ET (NYSE)."""
    now = _now_cet()
    if now.weekday() >= 5:
        return False
    open_t  = now.replace(hour=14, minute=30, second=0, microsecond=0)
    close_t = now.replace(hour=21, minute=0,  second=0, microsecond=0)
    return open_t <= now <= close_t

def _hot_symbols_recent() -> bool:
    """True wenn hot_symbols.json existiert und < 2h alt ist (Bypass-Fallback)."""
    p = Path("hot_symbols.json")
    if not p.exists():
        return False
    age = _time.time() - p.stat().st_mtime
    return age < 7200  # 2 Stunden

def is_weekend() -> bool:
    return _now_cet().weekday() >= 5

def market_close_today() -> str:
    """ISO-Timestamp fuer Marktschluss heute (21:00 Lokalzeit)."""
    now = _now_cet()
    close = now.replace(hour=21, minute=0, second=0, microsecond=0)
    if close < now:  # nach Schluss -> naechsten Tag
        close += datetime.timedelta(days=1)
    return close.isoformat()


# ── Atomic File I/O ───────────────────────────────────────────────────────────
def _atomic_write(path: Path, data: list | dict) -> None:
    """Schreibt JSON atomar (temp -> rename) um Race Conditions zu vermeiden."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.move(str(tmp), str(path))

def _load_json(path: Path) -> list:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []

def upsert_signal(sig: dict) -> None:
    signals = _load_json(SIGNALS_FILE)
    for i, s in enumerate(signals):
        if s.get("symbol") == sig["symbol"] and s.get("action") == sig["action"]:
            signals[i] = sig
            _atomic_write(SIGNALS_FILE, signals)
            return
    signals.append(sig)
    _atomic_write(SIGNALS_FILE, signals)

def write_target(target: dict) -> None:
    """
    Schreibt/aktualisiert einen Gamechanger-Eintrag in targets.json.
    Geschieht sofort nach Opus-Entscheid (< 2 Sek Latenz zum Schreibvorgang).
    """
    target = {**target, "status": "ACTIVE"}   # Executor erwartet "ACTIVE"
    targets = _load_json(TARGETS_FILE)
    for i, t in enumerate(targets):
        if t.get("symbol") == target["symbol"] and t.get("status") == "ACTIVE":
            targets[i] = target   # Preis-Target in Echtzeit ueberschreiben
            _atomic_write(TARGETS_FILE, targets)
            print(f"  [TARGET UPDATE] {target['symbol']} score={target['opportunity_score']} "
                  f"target={target['target_price']:.4f}")
            return
    targets.append(target)
    _atomic_write(TARGETS_FILE, targets)
    print(f"  [TARGET NEW]   {target['symbol']} score={target['opportunity_score']} "
          f"target={target['target_price']:.4f}")

def save_watchlist(entries: list[dict]) -> None:
    data = {
        "created": datetime.datetime.now().isoformat(),
        "mode":    "WEEKEND",
        "note":    "Automatisch generiert von analyst.py",
        "monday_watchlist": entries,
    }
    _atomic_write(WATCHLIST_FILE, data)
    print(f"  [WATCHLIST] {len(entries)} Eintraege -> {WATCHLIST_FILE}")


# ── IBKR / Yahoo Finance Helpers ─────────────────────────────────────────────
def _get_eur_usd_sync(ib) -> float:
    if PAPER_MODE:
        return _md.get_eur_usd()
    try:
        forex = Forex("EURUSD")
        ib.qualifyContracts(forex)
        t = ib.reqMktData(forex, snapshot=False)
        ib.sleep(1.5)
        rate = t.last or t.close
        ib.cancelMktData(forex)
        return float(rate) if rate and rate > 0 else EUR_USD_FALLBACK
    except Exception:
        return EUR_USD_FALLBACK

def _get_price_sync(ib, symbol: str, sec_type: str) -> float | None:
    if PAPER_MODE:
        return _md.get_price(symbol, sec_type)
    try:
        c = Crypto(symbol, "PAXOS", "USD") if sec_type == "CRYPTO" \
            else Stock(symbol, "SMART", "USD")
        ib.qualifyContracts(c)
        t = ib.reqMktData(c, snapshot=False)
        ib.sleep(1.5)
        price = t.last or t.close
        ib.cancelMktData(c)
        return float(price) if price and price > 0 else None
    except Exception:
        return None


# ── Exa Search (nur Live-Modus) / Paper-Stubs ────────────────────────────────
def _exa_ticker_news_sync(exa, symbol: str, deep: bool = False) -> str:
    if PAPER_MODE:
        return ""   # Kein Exa im Paper-Modus – Signale basieren auf Preisdaten
    try:
        n   = 5 if deep else 3
        res = exa.search_and_contents(
            f"{symbol} stock price catalyst news today earnings SEC filing",
            num_results=n,
            use_autoprompt=True,
            text={"max_characters": 600 if deep else 300},
        )
        if not res.results:
            return ""
        return "\n".join(
            f"- {r.title}\n  {(r.text or '')[:500 if deep else 200]}"
            for r in res.results if r.title
        )
    except Exception as exc:
        return f"Exa error: {exc}"

def _has_gamechanger_keywords(text: str) -> bool:
    """Schneller Keyword-Filter vor dem teuren Opus-Call."""
    low = text.lower()
    return any(kw in low for kw in GAMECHANGER_KEYWORDS)

async def fetch_news(exa, symbol: str, deep: bool = False) -> str:
    if PAPER_MODE:
        return ""
    return await asyncio.to_thread(_exa_ticker_news_sync, exa, symbol, deep)

def _exa_social_sync(exa, symbol: str) -> dict:
    if PAPER_MODE:
        return {"mentions": "", "hype_score": 0, "viral": False, "sources": 0}
    try:
        res_social = exa.search_and_contents(
            f"{symbol} reddit wallstreetbets OR twitter viral squeeze trending hype today",
            num_results=5,
            use_autoprompt=True,
            include_domains=SOCIAL_DOMAINS,
            text={"max_characters": 400},
        )
        res_options = exa.search_and_contents(
            f"{symbol} unusual options activity dark pool calls puts today",
            num_results=3,
            use_autoprompt=True,
            text={"max_characters": 300},
        )

        all_results = (res_social.results or []) + (res_options.results or [])
        if not all_results:
            return {"mentions": "", "hype_score": 0, "viral": False}

        mentions_text = "\n".join(
            f"[{r.url or 'social'}] {r.title}: {(r.text or '')[:300]}"
            for r in all_results if r.title
        )

        combined_low = mentions_text.lower()
        hits = sum(1 for kw in HYPE_KEYWORDS if kw in combined_low)
        hype_score = min(hits * 12, 100)
        viral = hits >= 3 or len(all_results) >= 4

        return {
            "mentions":   mentions_text,
            "hype_score": hype_score,
            "viral":      viral,
            "sources":    len(all_results),
        }
    except Exception as exc:
        return {"mentions": f"Social error: {exc}", "hype_score": 0, "viral": False}

async def fetch_social_hype(exa, symbol: str) -> dict:
    if PAPER_MODE:
        return {"mentions": "", "hype_score": 0, "viral": False, "sources": 0}
    return await asyncio.to_thread(_exa_social_sync, exa, symbol)

def _exa_trending_sync(exa, query: str) -> list[dict]:
    if PAPER_MODE:
        return []
    try:
        res = exa.search_and_contents(query, num_results=8, use_autoprompt=True,
                                      text={"max_characters": 500})
        return [{"title": r.title or "", "text": r.text or ""} for r in res.results if r.title]
    except Exception:
        return []


# ── Minimum Quantities ────────────────────────────────────────────────────────
def min_qty(symbol: str, sec_type: str, price_usd: float | None) -> int | float:
    if sec_type == "CRYPTO":
        return 0.0001 if symbol == "BTC" else 0.001
    if price_usd and price_usd < 5.0:
        return PENNYSTOCK_MIN_QTY
    return 1


# ── News-Velocity Radar ───────────────────────────────────────────────────────
def track_news_velocity(symbol: str, article_count: int) -> bool:
    """
    Erfasst Artikel-Count + Zeitstempel pro Ticker.
    Returns True wenn >= NEWS_VEL_THRESHOLD Artikel in NEWS_VEL_WINDOW Sekunden.
    """
    now    = _time.time()
    hist   = _news_velocity.setdefault(symbol, [])
    hist.append((now, article_count))
    # Nur Einträge innerhalb des Zeitfensters behalten
    _news_velocity[symbol] = [(t, c) for t, c in hist if now - t <= NEWS_VEL_WINDOW]
    total = sum(c for _, c in _news_velocity[symbol])
    return total >= NEWS_VEL_THRESHOLD


def _write_news_velocity_event(symbol: str, article_count: int, total: int) -> None:
    """Schreibt Extreme-Event Flag nach news_velocity.json."""
    entry = {
        "timestamp":     datetime.datetime.now().isoformat(),
        "symbol":        symbol,
        "article_count": article_count,
        "total_60s":     total,
        "window_s":      NEWS_VEL_WINDOW,
        "extreme_event": True,
        "bypass_approval": True,
    }
    try:
        existing = json.loads(NEWS_VELOCITY_FILE.read_text(encoding="utf-8")) \
            if NEWS_VELOCITY_FILE.exists() else []
        existing = [e for e in existing if e.get("symbol") != symbol]
        existing.insert(0, entry)
        _atomic_write(NEWS_VELOCITY_FILE, existing[:50])
    except Exception:
        pass


# ── Adaptive Confidence Threshold (liest bot_params.json) ────────────────────
def get_effective_conf_thresh() -> float:
    """Gibt den aktuell gültigen Konfidenz-Schwellwert zurück.
    Wird vom Self-Optimizer in quant_scanner.py dynamisch angepasst."""
    try:
        if BOT_PARAMS_FILE.exists():
            params = json.loads(BOT_PARAMS_FILE.read_text(encoding="utf-8"))
            return float(params.get("confidence_threshold", CONFIDENCE_THRESH))
    except Exception:
        pass
    return CONFIDENCE_THRESH


# ── Market Context (Säule D) laden ────────────────────────────────────────────
def _load_market_context() -> dict:
    """Liest den aktuellen Market Context aus market_context.json."""
    try:
        if MARKET_CTX_FILE.exists():
            return json.loads(MARKET_CTX_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {"market_score": 50, "regime": "UNKNOWN"}


# ── Multi-Faktor Konfidenz-Rechner ────────────────────────────────────────────
def compute_multi_factor_confidence(
    quant_score:  float,          # 0–100, Säule A: Quant (Volumen + Momentum)
    tech_score:   float,          # 0–100, Säule B: Technisch (EMA, RSI, MeanRev)
    news_score:   float,          # 0–100, Säule C: News & Sentiment
    news_veto:    bool,           # True wenn News extrem negativ (Hard-Veto)
    market_score: float = 50.0,   # 0–100, Säule D: Market Context (15%)
) -> tuple[float, bool, str]:
    """
    Berechnet finale Trade-Konfidenz aus 4 Säulen (A/B/C + Säule D Market Context).
    Returns: (confidence 0.0–1.0, confluenz_boost bool, reason str)

    Gewichtungsmodell:
      A×40% + B×30% + C×30% = Basis (100%)
      Säule D (Market Context, 15%) wird als additiver Blend eingearbeitet:
        final = basis × 0.85 + market_factor × 0.15
      → Market Context kann Konfidenz um bis zu ±15% verschieben.

    Sperr-Logik:
      - Säule C extrem negativ (news_veto + score<=20) → Hard-Veto
      - Säule C neutral/leer (score<=40)               → nur A+B entscheiden
      - Konfluenz (A≥60 UND C≥60)                      → +20% Qty Boost
    """
    a = min(max(quant_score,  0.0), 100.0) / 100.0
    b = min(max(tech_score,   0.0), 100.0) / 100.0
    c = min(max(news_score,   0.0), 100.0) / 100.0
    d = min(max(market_score, 0.0), 100.0) / 100.0   # Säule D

    # ── News-Veto: extrem negatives Sentiment blockiert Trade ─────────────────
    if news_veto and news_score <= MF_NEWS_VETO_SCORE:
        return 0.0, False, f"NEWS_VETO (news_score={news_score:.0f}<=20)"

    # ── Konfluenz: Quant UND News zeigen beide bullisch ───────────────────────
    confluenz = (quant_score >= MF_CONFLUENZ_THRESH and
                 news_score  >= MF_CONFLUENZ_THRESH)

    # ── Neutrale / fehlende News → nur Säulen A + B entscheiden ──────────────
    if news_score <= MF_NEUTRAL_NEWS_MAX:
        ab_weight_sum = MF_WEIGHT_QUANT + MF_WEIGHT_TECH          # 0.70
        ab_score = (a * MF_WEIGHT_QUANT + b * MF_WEIGHT_TECH) / ab_weight_sum
        if ab_score < MF_AB_COMBO_THRESH:
            base_conf = ab_score * 0.85
            # Säule D blend: Market Context wirkt auch ohne News
            confidence = base_conf * 0.85 + d * 0.15
            return confidence, False, (
                f"AB_ONLY_BELOW_THRESH (A={quant_score:.0f} B={tech_score:.0f} "
                f"ab={ab_score:.0%} D={market_score:.0f})"
            )
        base_conf  = ab_score * 0.90
        confidence = base_conf * 0.85 + d * 0.15
        return confidence, False, (
            f"AB_ONLY_OK (A={quant_score:.0f} B={tech_score:.0f} "
            f"ab={ab_score:.0%} D={market_score:.0f}→{confidence:.0%})"
        )

    # ── Vollständige 4-Säulen-Gewichtung ─────────────────────────────────────
    base_conf  = a * MF_WEIGHT_QUANT + b * MF_WEIGHT_TECH + c * MF_WEIGHT_NEWS
    confidence = base_conf * 0.85 + d * 0.15
    reason = (
        f"4-PILLAR (A={quant_score:.0f}×34% B={tech_score:.0f}×26% "
        f"C={news_score:.0f}×25% D={market_score:.0f}×15%) → {confidence:.0%}"
    )
    return confidence, confluenz, reason


# ── Opus 4.6 Deep Analysis / Lokale Fallback-Analyse ─────────────────────────
async def opus_analyze(
    client,
    symbol:       str,
    sec_type:     str,
    news_text:    str,
    price_usd:    float | None,
    eur_usd:      float,
    weekend_mode: bool,
    social:       dict | None = None,
) -> dict | None:
    # Paper-Modus: lokale regelbasierte Analyse statt Claude API
    if PAPER_MODE:
        return await asyncio.to_thread(
            _ls.local_analyze, symbol, sec_type, price_usd, eur_usd, weekend_mode
        )

    asset      = ASSET_TYPES.get(sec_type, "Aktie")
    _profile   = ASSET_CLASS_PROFILES.get(sec_type, ASSET_CLASS_PROFILES["STK"])
    asset_calib = (
        f"\nASSET-KLASSE KALIBRIERUNG — {asset}:\n"
        f"  Normale Volatilität: {_profile['vol_norm']}\n"
        f"  Signifikante Bewegung: {_profile['move_signal']}\n"
        f"  Rauschen (ignorieren): {_profile['move_noise']}\n"
        f"  Volumen-Ausbruch: {_profile['vol_spike']}\n"
        f"  Katalysator-Gewicht: {_profile['catalyst_weight']}\n"
        f"  Quant-Signal-Gewicht: {_profile['quant_weight']}\n"
        f"  Wichtigste Risiken: {_profile['key_risk']}\n"
        f"WICHTIG: Kalibriere alle Scores (quant_pillar_score, tech_pillar_score etc.) "
        f"relativ zu den obigen Asset-Klassen-Normen. Ein 2%-Move bei Gold ist eine "
        f"Sensation (Score 85+), bei einer Small-Cap-Aktie ist es Rauschen (Score 20).\n"
    )
    price_str  = f"${price_usd:.4f}" if price_usd else "unbekannt"
    _min_qty   = min_qty(symbol, sec_type, price_usd)
    weekend_note = (
        "\nWOCHENEND-MODUS: Maerkte geschlossen. status='WATCHLIST' fuer alle."
    ) if weekend_mode else ""

    # Gelernte Handelsregeln aus vergangenen Reviews injizieren
    learned_rules = _load_learned_rules()
    rules_section = (
        f"\n\nGELERNTE HANDELSREGELN (aus KI-Review vergangener Trades — ZWINGEND beachten):\n"
        f"{learned_rules}\n"
        f"Prüfe dieses Signal gegen alle obigen Regeln. Bei Regelverstoß: "
        f"confidence senken und Regelverstoß in reasoning nennen.\n"
    ) if learned_rules else ""

    prompt = f"""Du bist ein Quant-Analyst eines institutionellen Hedgefonds. Deine Aufgabe ist eine \
Multi-Faktorielle Tiefenanalyse nach dem 3-Säulen-Modell.{weekend_note}{rules_section}{asset_calib}

KERNREGEL: Bewerte den Trade primär auf Basis der mathematischen Evidenz des Ausbruchs.
News sind ein Katalysator-Faktor, KEIN Ausschlusskriterium. Ein starker technischer
Ausbruch mit hohem Volumen ist ein valider Trade-Grund, auch wenn die News-Lage ruhig ist.
Nur extrem negative News (z. B. Insolvenz, SEC-Fraud, Totalschaden) dürfen als Veto wirken.

SYMBOL:              {symbol}
TYP:                 {asset}
PREIS:               {price_str} USD
EUR/USD:             {eur_usd:.4f}
IBKR-MINDESTMENGE:   {_min_qty}
AUTOPILOT-LIMIT:     {AUTOPILOT_LIMIT_EUR} EUR
CONFIDENCE-SCHWELLE: {CONFIDENCE_THRESH:.0%}

OFFIZIELLE NEWS & MARKTLAGE:
{news_text}

SOCIAL-MEDIA HYPE-RADAR (X/Twitter, Reddit, Stocktwits):
Hype-Score: {social.get('hype_score', 0) if social else 0}/100
Viral:      {social.get('viral', False) if social else False}
Quellen:    {social.get('sources', 0) if social else 0}
Inhalt:
{social.get('mentions', 'Keine Social-Daten verfuegbar.') if social else 'N/A'}

ANALYSE — 3-SÄULEN-MODELL:

SÄULE A — QUANT-SIGNAL (quant_pillar_score, 0-100, Gewicht 40%):
  Bewerte mathematisch: Stärke des Volumen-Ausbruchs (relativ zum Durchschnitt),
  Preis-Momentum (% Bewegung, Geschwindigkeit), Ausbruchs-Qualität.
  100 = extremer Volumen+Momentum-Ausbruch | 0 = keinerlei Bewegung

SÄULE B — TECHNISCHES SETUP (tech_pillar_score, 0-100, Gewicht 30%):
  Bewerte: Trendrichtung (EMA bullish/bearish), RSI (Überkauft/Überverkauft-Niveau),
  Mean Reversion (Abweichung vom historischen Durchschnitt), Breakout-Bestätigung.
  100 = perfektes bullishes Setup | 0 = bearishes Setup / überkauft / widerstand

SÄULE C — NEWS & SENTIMENT (news_pillar_score, 0-100, Gewicht 30%):
  Bewerte Qualität und Richtung der News + Social-Sentiment kombiniert.
  100 = starker positiver Katalysator | 50 = neutral/keine News | 0 = extrem negativ
  news_veto: true NUR bei existenziell negativen Events (Insolvenz, SEC-Fraud, Delisting).

GESAMTBEWERTUNG:
1. Ist dies ein GAMECHANGER? (FDA, Earnings Beat, Merger, Short-Squeeze, viral Hype etc.)
2. Sentiment: bullish / bearish / neutral (News + Social kombiniert)
3. Fundamentale Qualitaet: strong / moderate / weak / unknown
4. Opportunity Score 1-100 (rein nach Profit-Potenzial, Asset-Klasse egal):
   90-100 = Extreme Gamechanger | 70-89 = Starkes Signal | 50-69 = Moderat | <50 = Watchlist
5. Preis-Target (realistisches Einstiegsziel in USD)
6. Positionsgroesse: qty * price / {eur_usd:.4f} EUR
7. Risiko: LOW / MEDIUM / HIGH

ENTSCHEIDUNGSLOGIK fuer 'status':
- opportunity_score >= {GAMECHANGER_SCORE} UND action != HOLD -> "GAMECHANGER"
- confidence >= {CONFIDENCE_THRESH} UND size <= {AUTOPILOT_LIMIT_EUR} EUR -> "EXECUTE"
- confidence >= {CONFIDENCE_THRESH} UND size >  {AUTOPILOT_LIMIT_EUR} EUR -> "PENDING_APPROVAL"
- sonst -> "WATCHLIST"

Antworte AUSSCHLIESSLICH mit validem JSON:
{{
  "symbol":                "{symbol}",
  "sec_type":              "{sec_type}",
  "action":                "BUY",
  "sentiment":             "bullish",
  "volume_spike_expected": true,
  "fundamental_quality":   "strong",
  "gamechanger":           false,
  "gamechanger_reason":    "",
  "opportunity_score":     0,
  "confidence":            0.0,
  "quant_pillar_score":    0,
  "tech_pillar_score":     0,
  "news_pillar_score":     50,
  "news_veto":             false,
  "reasoning":             "Max 2 Saetze Deutsch. Begruende welche Saeule dominiert.",
  "catalysts":             ["Katalysator"],
  "recommended_qty":       {_min_qty},
  "target_price":          0.0,
  "estimated_price_usd":   0.0,
  "position_size_eur":     0.0,
  "risk_level":            "MEDIUM",
  "status":                "WATCHLIST"
}}"""

    try:
        resp = await client.messages.create(
            model=OPUS_MODEL,
            max_tokens=16_000,
            thinking={"type": "enabled", "budget_tokens": THINKING_BUDGET},
            temperature=1,
            messages=[{"role": "user", "content": prompt}],
        )
        text = next((b.text.strip() for b in resp.content if b.type == "text"), "")
        if not text:
            return None
        m = re.search(r'\{.*\}', text, re.DOTALL)
        return json.loads(m.group()) if m else None
    except Exception as exc:
        print(f"  [OPUS] {symbol}: {type(exc).__name__}: {exc}")
        return None


# ── Signal Builder ────────────────────────────────────────────────────────────
def build_signal(
    raw:          dict,
    price_usd:    float | None,
    weekend:      bool,
    market_score: float = 50.0,      # Säule D: Market Context Score (0–100)
    extreme_event: bool = False,     # News-Velocity Extreme Event → Approval-Bypass
) -> dict:
    """
    Baut das finale Signal-Dict.
    Wendet das Multi-Faktor-4-Säulen-Modell an:
      - Säule A (40%): quant_pillar_score
      - Säule B (30%): tech_pillar_score
      - Säule C (25%): news_pillar_score
      - Säule D (15%): market_context_score
    News-Veto, AB-Only-Modus, Konfluenz-Boost und Extreme-Event-Override hier erzwungen.
    """
    action = raw.get("action", "HOLD")
    score  = int(raw.get("opportunity_score", 0))

    # ── 3-Säulen-Scores aus Opus-Response ────────────────────────────────────
    quant_score = float(raw.get("quant_pillar_score", 0))
    tech_score  = float(raw.get("tech_pillar_score",  0))
    news_score  = float(raw.get("news_pillar_score",  50))  # Default: neutral
    news_veto   = bool(raw.get("news_veto", False))

    # ── Multi-Faktor-Konfidenz berechnen (4 Säulen) ──────────────────────────
    mf_conf, confluenz, mf_reason = compute_multi_factor_confidence(
        quant_score, tech_score, news_score, news_veto, market_score
    )

    # Blende Multi-Faktor-Konfidenz mit Opus-Eigeneinschätzung (70/30-Mix)
    opus_conf = float(raw.get("confidence", 0.0))
    conf = round(mf_conf * 0.70 + opus_conf * 0.30, 4)

    # ── Universal Conviction Scaling ──────────────────────────────────────────
    # Positionsgröße wird einzig durch den Multi-Faktor-Score bestimmt.
    # Asset-Klasse (STK/CASH/FUT/CRYPTO) spielt keine Rolle mehr.
    if conf >= CONVICTION_THRESH_2X:
        conviction_mult = CONVICTION_MULT_2X
        conviction_tier = "CONVICTION_2X"      # Hedgefonds-Conviction (>90%)
    elif conf >= CONVICTION_THRESH_15X:
        conviction_mult = CONVICTION_MULT_15X
        conviction_tier = "CONVICTION_1.5X"    # Strong Trade (80–90%)
    else:
        conviction_mult = CONVICTION_MULT_1X
        conviction_tier = "CONVICTION_1X"      # Normal Trade (70–80%)

    if confluenz:
        mf_reason += f" | {conviction_tier} ({conviction_mult}×)"

    # Basis-Qty aus Opus × Conviction-Multiplier (asset-class-agnostisch)
    base_qty = raw.get("recommended_qty", 0)
    if conviction_mult > 1.0 and action == "BUY":
        qty = base_qty * conviction_mult if isinstance(base_qty, float) \
              else int(round(base_qty * conviction_mult))
    else:
        qty = base_qty

    # ── Positions-Größe (Conviction-skaliert) ─────────────────────────────────
    price    = float(raw.get("estimated_price_usd", price_usd or 0))
    size_raw = float(raw.get("position_size_eur", 0.0))
    size     = round(size_raw * conviction_mult, 2) \
               if (conviction_mult > 1.0 and action == "BUY" and size_raw > 0) \
               else size_raw

    # ── Effektiver Konfidenz-Schwellwert (kann vom Self-Optimizer angepasst sein)
    eff_thresh = get_effective_conf_thresh()

    # ── Status-Bestimmung ─────────────────────────────────────────────────────
    if action == "HOLD" or conf < eff_thresh:
        status = "WATCHLIST"
        print(f"  [SIGNAL-BLOCK] {raw.get('symbol')} S:{score} → WATCHLIST  "
              f"(action={action} conf={conf:.0%} < thresh={eff_thresh:.0%})")
    elif score >= GAMECHANGER_SCORE:
        status = "GAMECHANGER"
        print(f"  [SIGNAL-ROUTE] {raw.get('symbol')} S:{score} → GAMECHANGER  "
              f"(conf={conf:.0%} size={size:.0f}EUR → targets.json+ACTIVE)")
    elif size > AUTOPILOT_LIMIT_EUR:
        # ── News-Velocity Extreme Event: Approval-Bypass ──────────────────────
        # 5+ Artikel in 60s → sofortige Ausführung auch über Autopilot-Limit
        status = "EXECUTE" if extreme_event else "PENDING_APPROVAL"
        print(f"  [SIGNAL-ROUTE] {raw.get('symbol')} S:{score} → {status}  "
              f"(size={size:.0f}EUR > {AUTOPILOT_LIMIT_EUR}EUR extreme={extreme_event})")
    else:
        status = "EXECUTE"
        print(f"  [SIGNAL-ROUTE] {raw.get('symbol')} S:{score} → EXECUTE  "
              f"(conf={conf:.0%} size={size:.0f}EUR → targets.json+ACTIVE)")

    if weekend:
        if status in ("EXECUTE", "GAMECHANGER"):
            print(f"  [SIGNAL-BLOCK] {raw.get('symbol')} S:{score} → WATCHLIST (weekend)")
        status = "WATCHLIST" if status in ("EXECUTE", "GAMECHANGER") else status

    return {
        "id":                    str(uuid.uuid4()),
        "timestamp":             datetime.datetime.now().isoformat(),
        "symbol":                raw.get("symbol"),
        "sec_type":              raw.get("sec_type"),
        "exchange":              "PAXOS" if raw.get("sec_type") == "CRYPTO" else "SMART",
        "action":                action,
        "qty":                   qty,
        "target_price":          float(raw.get("target_price", price)),
        "limit_price":           price,
        "position_size_eur":     size,
        "opportunity_score":     score,
        "confidence":            conf,
        "confirmed":             False,
        "status":                status,
        "gamechanger":           bool(raw.get("gamechanger", False)),
        "gamechanger_reason":    raw.get("gamechanger_reason", ""),
        "sentiment":             raw.get("sentiment", "neutral"),
        "volume_spike_expected": raw.get("volume_spike_expected", False),
        "fundamental_quality":   raw.get("fundamental_quality", "unknown"),
        "risk_level":            raw.get("risk_level", "HIGH"),
        "reasoning":             raw.get("reasoning", ""),
        "catalysts":             raw.get("catalysts", []),
        "expires":               market_close_today(),
        # ── Multi-Faktor Audit-Trail ──────────────────────────────────────────
        "mf_quant_score":        quant_score,
        "mf_tech_score":         tech_score,
        "mf_news_score":         news_score,
        "mf_market_score":       market_score,
        "mf_news_veto":          news_veto,
        "mf_confluenz":          confluenz,
        "mf_reason":             mf_reason,
        "mf_confidence_raw":     mf_conf,
        "opus_confidence_raw":   opus_conf,
        "eff_conf_thresh":       eff_thresh,
        "extreme_event":         extreme_event,
        # ── Universal Conviction Scaling ──────────────────────────────────────
        "conviction_tier":       conviction_tier,
        "conviction_multiplier": conviction_mult,
        "note": (
            f"Opus 4.6 ExtThink | Exa | 4-Pillar MF | {conviction_tier}"
            + (" | EXTREME_EVENT" if extreme_event else "")
        ),
    }


# ── Quant-Trigger Monitoring ──────────────────────────────────────────────────
async def process_quant_triggers(
    exa:     Exa,
    client:  anthropic.AsyncAnthropic,
    ib:      "IB | None",
    eur_usd: float,
    weekend: bool,
    max_per_cycle: int = 3,
) -> int:
    """
    Liest unverarbeitete Einträge aus quant_triggers.json.
    Startet sofortige Express-Analyse mit MARKET ANOMALY Kontext.
    Gibt Anzahl verarbeiteter Trigger zurück.
    """
    if not QUANT_TRIGGERS_FILE.exists():
        return 0

    try:
        all_triggers = json.loads(QUANT_TRIGGERS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return 0

    pending = [t for t in all_triggers if not t.get("processed", False)]
    if not pending:
        return 0

    processed_count = 0
    for trigger in pending[:max_per_cycle]:
        symbol   = trigger.get("symbol", "")
        sec_type = trigger.get("sec_type", "STK")
        anomaly  = trigger.get("anomaly_context", "")

        if not symbol:
            continue

        ms_log(symbol, 0, "QUANT-TRIGGER", f"Express-Analyse: {trigger.get('trigger_type')}")

        # News holen und Anomalie-Kontext voranstellen
        news  = await fetch_news(exa, symbol, deep=True)
        news  = f"{anomaly}\n\n{news}" if news else anomaly

        # Preis aus Trigger übernehmen wenn verfügbar
        price = trigger.get("current_price")
        if price is None and ib:
            price = await asyncio.to_thread(_get_price_sync, ib, symbol, sec_type)

        # Social-Hype parallel holen
        social = await fetch_social_hype(exa, symbol)

        # Opus Express-Analyse (gleicher Prompt, aber MARKET ANOMALY im News-Text)
        raw = await opus_analyze(client, symbol, sec_type, news, price,
                                  eur_usd, weekend, social)

        if raw:
            sig = build_signal(raw, price, weekend)
            sig["news_context"]   = news[:1200]
            sig["social_context"] = {
                "hype_score":       social.get("hype_score", 0) if social else 0,
                "viral":            social.get("viral", False) if social else False,
                "sources":          social.get("sources", 0) if social else 0,
                "mentions_preview": (social.get("mentions", "") if social else "")[:400],
            }
            sig["quant_trigger"]  = trigger.get("trigger_type", "")
            sig["momentum_triggered"] = True

            st = sig["status"]
            ms_log(symbol, sig["opportunity_score"], f"QUANT-{st}",
                   f"conf={sig['confidence']:.0%} size={sig['position_size_eur']:.0f}EUR")

            if st == "GAMECHANGER":
                write_target(sig)
                upsert_signal({**sig, "status": "PENDING_APPROVAL"})
            elif st == "EXECUTE":
                write_target(sig)   # Bug-Fix: EXECUTE muss auch in targets.json (Executor liest nur targets.json)
                upsert_signal(sig)
            elif st == "PENDING_APPROVAL":
                upsert_signal(sig)

            # Alert-Status auf SIGNAL aktualisieren
            try:
                alerts = json.loads(QUANT_ALERTS_FILE.read_text(encoding="utf-8")) if QUANT_ALERTS_FILE.exists() else []
                for a in alerts:
                    if a.get("symbol") == symbol:
                        a["status"]        = f"SIGNAL_{st}"
                        a["signal_action"] = sig.get("action", "")
                        a["signal_score"]  = sig.get("opportunity_score", 0)
                        break
                tmp = QUANT_ALERTS_FILE.with_suffix(".tmp")
                tmp.write_text(json.dumps(alerts, indent=2, ensure_ascii=False), encoding="utf-8")
                shutil.move(str(tmp), str(QUANT_ALERTS_FILE))
            except Exception:
                pass

        # Trigger als verarbeitet markieren
        trigger["processed"] = True
        processed_count += 1

    # Verarbeitete Trigger zurückschreiben
    try:
        tmp = QUANT_TRIGGERS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(all_triggers, indent=2, ensure_ascii=False), encoding="utf-8")
        shutil.move(str(tmp), str(QUANT_TRIGGERS_FILE))
    except Exception:
        pass

    return processed_count


# ── Symbol-Pipeline ───────────────────────────────────────────────────────────
async def analyze_one(
    symbol: str,
    sec_type: str,
    exa: Exa,
    client: anthropic.AsyncAnthropic,
    ib: "IB | None",
    eur_usd: float,
    weekend: bool,
    deep: bool = True,
) -> dict | None:

    # 1. News + Social-Hype + Preis parallel holen
    news_task   = fetch_news(exa, symbol, deep=deep)
    social_task = fetch_social_hype(exa, symbol)
    price_task  = (asyncio.to_thread(_get_price_sync, ib, symbol, sec_type)
                   if ib else asyncio.sleep(0, result=None))

    news, social, price = await asyncio.gather(news_task, social_task, price_task)

    viral      = social.get("viral", False)
    hype_score = social.get("hype_score", 0)

    # ── News-Velocity Radar ───────────────────────────────────────────────────
    article_count  = len([l for l in (news or "").split("\n") if l.startswith("- ")])
    extreme_event  = track_news_velocity(symbol, article_count)
    vel_total      = sum(c for _, c in _news_velocity.get(symbol, []))
    if extreme_event:
        ms_log(symbol, 0, "EXTREME_EVENT",
               f"{vel_total} Artikel in {NEWS_VEL_WINDOW}s → Approval-Bypass aktiv")
        _write_news_velocity_event(symbol, article_count, vel_total)

    # ── Market Context (Säule D) laden ───────────────────────────────────────
    mctx         = _load_market_context()
    market_score = float(mctx.get("market_score", 50))
    regime       = mctx.get("regime", "UNKNOWN")

    # Momentum-Tracking: Preis-Bewegung > 2% in 30 Min → sofortige Analyse
    momentum_triggered = False
    if price:
        momentum_triggered = _record_price_momentum(symbol, price)
        if momentum_triggered:
            ms_log(symbol, 0, "MOMENTUM", f"TRIGGER >2% in 30min @ ${price:.4f}")

    # Keyword-Filter: Analyse nur aufrufen wenn relevanter Trigger vorliegt
    has_news_trigger   = bool(news) and _has_gamechanger_keywords(news)
    has_social_trigger = viral or hype_score >= 36

    if not PAPER_MODE:
        # Live-Modus: strenger Filter (spart API-Kosten)
        if not has_news_trigger and not has_social_trigger and not momentum_triggered and not extreme_event:
            return None  # kein Trigger – still bleiben
    else:
        # Paper-Modus: immer analysieren (keine API-Kosten)
        if not momentum_triggered and not extreme_event:
            # Im Paper-Modus nur analysieren wenn Momentum oder Extreme Event
            # (verhindert endlose No-Signal-Logs ohne Mehrwert)
            if not has_news_trigger and not has_social_trigger:
                pass  # trotzdem analysieren – lokale Signale sind kostenlos

    # Kontext-Anreicherungen für Opus-Prompt
    if momentum_triggered:
        news = f"[MOMENTUM ALERT: Preisbewegung >2% in 30 Min]\n\n{news}"
    if extreme_event:
        news = (f"[EXTREME_EVENT: {vel_total} News-Artikel in {NEWS_VEL_WINDOW}s — "
                f"maximale Markt-Aktivität erkannt]\n\n{news}")
    market_ctx_note = (
        f"\nMAKRO-KONTEXT (Säule D): Regime={regime} "
        f"SPY={mctx.get('spy_trend','?')} QQQ={mctx.get('qqq_trend','?')} "
        f"VIX={mctx.get('vix_level','?')}({mctx.get('vix_regime','?')}) "
        f"Market-Score={market_score:.0f}/100"
    )
    news = (news or "") + market_ctx_note

    # 2. Opus Deep Analysis (mit Social + Market-Kontext)
    raw = await opus_analyze(client, symbol, sec_type, news, price,
                              eur_usd, weekend, social)
    if not raw:
        ms_log(symbol, 0, "OPUS-FAIL", "kein JSON in Response")
        return None

    sig = build_signal(raw, price, weekend,
                       market_score=market_score,
                       extreme_event=extreme_event)

    # Trade-Memory
    sig["news_context"]   = news[:1200] if news else ""
    sig["social_context"] = {
        "hype_score":       social.get("hype_score", 0) if social else 0,
        "viral":            social.get("viral", False) if social else False,
        "sources":          social.get("sources", 0) if social else 0,
        "mentions_preview": (social.get("mentions", "") if social else "")[:400],
    }
    sig["momentum_triggered"] = momentum_triggered
    sig["market_regime"]      = regime

    score = sig["opportunity_score"]
    conf  = sig["confidence"]
    size  = sig["position_size_eur"]
    st    = sig["status"]

    action_str = {
        "GAMECHANGER":      "GAMECHANGER",
        "EXECUTE":          "EXECUTE    ",
        "PENDING_APPROVAL": "PENDING    ",
        "WATCHLIST":        "WATCHLIST  ",
    }.get(st, st)

    ms_log(symbol, score, action_str,
           f"conf={conf:.0%} size={size:.0f}EUR "
           f"hype={hype_score} viral={viral} action={sig['action']}")

    return sig


# ── Batch-Verarbeitung ────────────────────────────────────────────────────────
async def process_batch(
    batch:   list[tuple[str, str]],
    exa:     Exa,
    client:  anthropic.AsyncAnthropic,
    ib:      "IB | None",
    eur_usd: float,
    weekend: bool,
    deep:    bool = True,
) -> None:
    """Analysiert einen Batch parallel und schreibt Ergebnisse sofort."""
    tasks = [
        analyze_one(sym, stype, exa, client, ib, eur_usd, weekend, deep)
        for sym, stype in batch
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    for sig in results:
        if not isinstance(sig, dict):
            continue

        st = sig["status"]

        if st == "GAMECHANGER":
            # Sofortiger targets.json-Schreibvorgang (< 2 Sek nach Opus-Entscheid)
            write_target(sig)
            # Auch in signals.json fuer dashboard.py
            upsert_signal({**sig, "status": "PENDING_APPROVAL"})

        elif st == "EXECUTE":
            write_target(sig)   # Bug-Fix: EXECUTE muss auch in targets.json
            upsert_signal(sig)
        elif st == "PENDING_APPROVAL":
            upsert_signal(sig)


# ── HOT-RELOAD Schleife (Marktzeiten) ────────────────────────────────────────
async def hot_reload_loop(
    ib:      "IB | None",
    exa:     Exa,
    client:  anthropic.AsyncAnthropic,
    eur_usd: float,
) -> None:
    """
    Rotiert in BATCH_SIZE-Schritten durch ALL_TICKERS.
    Laeuft solange is_market_hours_de() == True.
    """
    tickers  = ALL_TICKERS.copy()
    idx      = 0
    cycle    = 0
    n        = len(tickers)

    print(f"\n[HOT-RELOAD] Start  |  {n} Ticker  |  Batch={BATCH_SIZE}  "
          f"|  Pause={HOT_BATCH_PAUSE}s  |  Bot-Zeit: {_now_cet().strftime('%H:%M:%S')}\n")

    while is_market_hours_de():
        # ── Quant-Trigger zuerst (höchste Priorität) ──────────────────────────
        qt_count = await process_quant_triggers(exa, client, ib, eur_usd, weekend=False)
        if qt_count:
            print(f"[QUANT] {qt_count} Express-Analysen abgeschlossen")

        batch    = tickers[idx : idx + BATCH_SIZE]
        idx      = (idx + BATCH_SIZE) % n
        if idx == 0:
            cycle += 1
            print(f"\n  -- Zyklus {cycle} abgeschlossen "
                  f"({datetime.datetime.now().strftime('%H:%M:%S')}) --\n")

        names = [b[0] for b in batch]
        await process_batch(batch, exa, client, ib, eur_usd, weekend=False, deep=True)
        print(f"[BATCH fertig] {names}")
        await asyncio.sleep(HOT_BATCH_PAUSE)

    print("[HOT-RELOAD] Markt geschlossen – wechsle in Nacht-Modus.")


# ── NACHT / WOCHENEND Scan ────────────────────────────────────────────────────
async def night_scan(
    ib:      "IB | None",
    exa:     Exa,
    client:  anthropic.AsyncAnthropic,
    eur_usd: float,
    weekend: bool,
) -> None:
    """Vollstaendiger Scan aller Tickers via globale Exa-Suche."""
    mode = "WEEKEND" if weekend else "NACHT"
    print(f"\n[{mode}-SCAN] {datetime.datetime.now().strftime('%H:%M:%S')}")

    # Globale Trending-Suche
    queries = [
        "trending stocks breaking news unusual volume today 2026",
        "penny stocks momentum catalyst price surge today",
        "crypto price surge breaking news today",
        "large cap earnings catalyst news today",
    ]
    all_results = await asyncio.gather(
        *[asyncio.to_thread(_exa_trending_sync, exa, q) for q in queries]
    )
    combined_text = " ".join(
        f"{r['title']} {r['text']}" for results in all_results for r in results
    )

    # Symbole aus Trending-Ergebnissen extrahieren
    dollar_syms = re.findall(r'\$([A-Z]{1,5})', combined_text)
    cap_syms    = [w for w in re.findall(r'\b([A-Z]{2,5})\b', combined_text)
                   if w not in TICKER_NOISE]
    MAX_CANDIDATES = 8
    trending = list(dict.fromkeys(dollar_syms + cap_syms))[:MAX_CANDIDATES]

    # Mit Watchlist kombinieren (Watchlist-Ticker behalten, trending ergaenzen)
    all_night = [
        (sym, "CRYPTO" if sym in KNOWN_CRYPTO else "STK")
        for sym in trending
        if sym not in {s for s, _ in ALL_TICKERS}
    ][:4]
    batch = ALL_TICKERS[:8] + all_night

    await process_batch(batch, exa, client, ib, eur_usd, weekend, deep=True)

    if weekend:
        # Watchlist aus allen aktuellen Signals zusammenstellen
        sigs = _load_json(SIGNALS_FILE)
        entries = sorted(
            [s for s in sigs if isinstance(s, dict)],
            key=lambda x: x.get("opportunity_score", 0),
            reverse=True,
        )[:20]
        if entries:
            save_watchlist(entries)


# ── Hauptschleife ─────────────────────────────────────────────────────────────
async def main() -> None:
    mode_str = "PAPER (Yahoo Finance + Lokale Signale)" if PAPER_MODE else "LIVE (IBKR + Opus 4.6 + Exa)"
    print("=" * 64)
    print("  Analyst  -  Hot-Reload Signal Engine")
    print(f"  Modus:         {mode_str}")
    if not PAPER_MODE:
        print(f"  Modell:        {OPUS_MODEL} (Extended Thinking {THINKING_BUDGET} Tokens)")
    print(f"  Watchlist:     {len(ALL_TICKERS)} Ticker "
          f"({', '.join(f'{k}: {len(v)}' for k, v in WATCHLIST.items())})")
    print(f"  Gamechanger:   opportunity_score >= {GAMECHANGER_SCORE}")
    print(f"  Autopilot:     <= {AUTOPILOT_LIMIT_EUR} EUR  |  >= {CONFIDENCE_THRESH:.0%}")
    print(f"  Markt (CET):   14:30 - 21:00")
    print("=" * 64)

    # ── Verbindung / Client-Setup ─────────────────────────────────────────────
    ib = None
    client     = None
    exa_client = None

    if PAPER_MODE:
        print("\n[PAPER] Kein IBKR / Kein Claude API — Yahoo Finance + lokale Signale")
        eur_usd = _md.get_eur_usd()
        print(f"[PAPER] EUR/USD = {eur_usd:.4f}")
    else:
        print(f"\n[IBKR] Verbinde {IBKR_HOST}:{IBKR_PORT} clientId={CLIENT_ID} ...")
        try:
            ib = IB()
            await ib.connectAsync(IBKR_HOST, IBKR_PORT, clientId=CLIENT_ID, readonly=True)
            print(f"[IBKR] OK  Account: {ib.managedAccounts()[0]}")
        except Exception as exc:
            print(f"[IBKR] Fehlgeschlagen: {exc}  (weiter ohne Live-Preise)")
            ib = None

        eur_usd = EUR_USD_FALLBACK
        if ib:
            eur_usd = await asyncio.to_thread(_get_eur_usd_sync, ib)
            print(f"[IBKR] EUR/USD = {eur_usd:.4f}")

        client     = anthropic.AsyncAnthropic()
        exa_client = Exa(api_key=EXA_API_KEY)

    scan_nr = 0

    while True:
        scan_nr += 1

        # EUR/USD im Paper-Modus periodisch aktualisieren
        if PAPER_MODE:
            eur_usd = _md.get_eur_usd()

        _market_open = is_market_hours_de()
        _bypass      = not _market_open and _hot_symbols_recent() and not is_weekend()
        if _market_open or _bypass:
            # ── HOT-RELOAD MODUS ──────────────────────────────────────────────
            _reason = "Markt offen 14:30-21:00" if _market_open else "BYPASS: hot_symbols.json vorhanden"
            print(f"\n[MODE] HOT-RELOAD  ({_reason})  [Bot-Zeit: {_now_cet().strftime('%H:%M:%S')}]")
            await hot_reload_loop(ib, exa_client, client, eur_usd)

            if ib and not PAPER_MODE:
                eur_usd = await asyncio.to_thread(_get_eur_usd_sync, ib)
        else:
            # ── NACHT / WOCHENEND MODUS ───────────────────────────────────────
            weekend = is_weekend()
            mode    = "WEEKEND" if weekend else "NACHT"
            print(f"\n[MODE] {mode}  (Scan #{scan_nr})")
            qt_count = await process_quant_triggers(exa_client, client, ib, eur_usd, weekend)
            if qt_count:
                print(f"[QUANT] {qt_count} Express-Analysen ({mode})")
            try:
                await night_scan(ib, exa_client, client, eur_usd, weekend)
            except Exception as exc:
                print(f"[ERROR] Nacht-Scan fehlgeschlagen: {exc}")

            next_at = (_now_cet() + datetime.timedelta(seconds=NIGHT_SCAN_INTERVAL)
                       ).strftime("%H:%M:%S")
            print(f"[SLEEP] Naechster Scan ~{next_at} CET")
            await asyncio.sleep(NIGHT_SCAN_INTERVAL)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[EXIT] analyst.py beendet.")
