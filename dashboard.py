#!/usr/bin/env python3
"""
IBKR Live Portfolio Dashboard  ·  Final Version
================================================
Gemäß CLAUDE.md-Spezifikation:
  · ib_insync      →  Live-Portfolio vom IBKR Gateway (Port 7497)
  · exa-py         →  Neural News Search für Sentiment
  · Sonnet 4.6     →  Sentiment-Analyse (Speed-optimiert, 30 s Refresh)
  · Neon-Gelb **   →  Pennystock-Alarm (Market Cap < 300 Mio. $)
  · 'q'-Taste      →  Panic-Switch: reqGlobalCancel() + sicherer Exit
  · rich.Live      →  Flüssiges Terminal-UI, kein Spam

Pakete: pip install ib_insync rich anthropic exa-py yfinance

PAPER_MODE (config.py):
  True  → Yahoo Finance + Paper-Portfolio (kein IBKR / keine API nötig)
  False → IBKR + Claude Sonnet 4.6 + Exa (Live-Modus)
"""

# ── Paper-Mode Config laden (vor allen anderen Imports) ───────────────────────
try:
    from config import PAPER_MODE, PENNYSTOCK_THRESHOLD as _CFG_PENNY
    _PENNY_THRESH = _CFG_PENNY
except ImportError:
    PAPER_MODE    = False
    _PENNY_THRESH = 300_000_000

import sys
import os

# UTF-8 erzwingen (Windows-Terminal ist oft CP1252)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import time
import msvcrt
import threading
import json
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

# ── Dependency Check ──────────────────────────────────────────────────────────
_missing: list[str] = []

if not PAPER_MODE:
    # Live-Modus: IBKR + Claude + Exa benötigt
    try:
        from ib_insync import IB, util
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
    # Paper-Modus: Yahoo Finance + Paper-Broker
    IB = None  # type: ignore
    try:
        import market_data as _md
        import paper_broker as _pb
    except ImportError as e:
        _missing.append(f"market_data/paper_broker ({e})")
    try:
        import yfinance  # noqa: F401
    except ImportError:
        _missing.append("yfinance")

try:
    from rich.console import Console, Group
    from rich.table import Table
    from rich.live import Live
    from rich.panel import Panel
    from rich import box
    from rich.style import Style
    from rich.text import Text
except ImportError:
    _missing.append("rich")

if _missing:
    print(f"[ERROR] Fehlende Pakete: {', '.join(_missing)}")
    if PAPER_MODE:
        print("  -> pip install rich yfinance")
    else:
        print(f"  -> pip install {' '.join(_missing)}")
    sys.exit(1)

# ── Konfiguration ─────────────────────────────────────────────────────────────
IBKR_HOST            = "127.0.0.1"
IBKR_PORT            = 7497            # Paper Trading  (Live: 7496)
CLIENT_ID            = 11              # MCP-Server belegt clientId=1; vorherige Session: 10
REFRESH_INTERVAL     = 30              # Sekunden zwischen Portfolio-Refreshes
SENTIMENT_TTL        = 300             # 5 Min Sentiment-Cache
MKTCAP_TTL           = 3_600          # 1 Std Market-Cap-Cache
MKT_DATA_WAIT        = 2.5            # Sekunden auf Preisdaten warten
PENNYSTOCK_THRESHOLD = _PENNY_THRESH  # 300 Mio. $ Market Cap (aus config.py)
ANTHROPIC_MODEL      = "claude-sonnet-4-6"
EXA_API_KEY          = "2ae8acc3-10a5-4207-97d4-fe549ddc5ae4"

console = Console(highlight=False)

# ── Globaler Quit-Event (Panic-Switch) ────────────────────────────────────────
_quit_event = threading.Event()

# ── Caches ────────────────────────────────────────────────────────────────────
# Sentiment:  symbol → (timestamp, text)
_sentiment_cache: dict[str, tuple[float, str]]         = {}
_sentiment_lock   = threading.Lock()

# Market Cap: symbol → (timestamp, cap_in_usd | None)
_mktcap_cache:   dict[str, tuple[float, float | None]] = {}
_mktcap_lock     = threading.Lock()


# ── Keyboard Watcher (Windows) ────────────────────────────────────────────────
def _keyboard_watcher() -> None:
    """Hintergrund-Thread: lauscht auf 'q' für den Panic-Switch."""
    while not _quit_event.is_set():
        try:
            if msvcrt.kbhit():
                ch = msvcrt.getch()
                if ch.lower() == b"q":
                    _quit_event.set()
        except Exception:
            pass
        time.sleep(0.05)


# ── IBKR-Verbindung (nur Live-Modus) ─────────────────────────────────────────
def connect_ibkr():
    if PAPER_MODE:
        return None   # kein IBKR im Paper-Modus
    ib = IB()
    # readonly=False: reqGlobalCancel() benötigt Schreibzugriff
    ib.connect(IBKR_HOST, IBKR_PORT, clientId=CLIENT_ID, readonly=False)
    return ib


def ensure_connected(ib):
    if PAPER_MODE:
        return None
    if not ib.isConnected():
        try:
            ib.disconnect()
        except Exception:
            pass
        ib = connect_ibkr()
    return ib


# ── Market Cap ────────────────────────────────────────────────────────────────
def _parse_mktcap_xml(xml_data: str) -> float | None:
    """Liest MKTCAP (in Millionen $) aus dem IBKR ReportRatios-XML."""
    try:
        root = ET.fromstring(xml_data)
        for el in root.iter("Ratio"):
            if el.get("FieldName") == "MKTCAP" and el.text:
                return float(el.text) * 1_000_000  # Mio. → $
    except Exception:
        pass
    return None


def _update_mktcap(ib, contract) -> None:
    """
    Paper-Modus: Yahoo Finance.
    Live-Modus:  IBKR reqFundamentalData (synchron im Haupt-Thread).
    """
    sym = contract.symbol if not isinstance(contract, str) else contract
    now = time.time()
    with _mktcap_lock:
        entry = _mktcap_cache.get(sym)
        if entry and (now - entry[0]) < MKTCAP_TTL:
            return

    cap = None
    if PAPER_MODE:
        try:
            cap = _md.get_market_cap(sym)
        except Exception:
            pass
    else:
        try:
            xml_data = ib.reqFundamentalData(contract, "ReportRatios")
            if xml_data:
                cap = _parse_mktcap_xml(xml_data)
        except Exception:
            pass

    with _mktcap_lock:
        _mktcap_cache[sym] = (time.time(), cap)


def get_cached_mktcap(symbol: str) -> float | None:
    with _mktcap_lock:
        entry = _mktcap_cache.get(symbol)
    if entry:
        return entry[1]
    # Paper-Modus: direkt abrufen wenn Cache leer (Hintergrund-Thread)
    if PAPER_MODE:
        threading.Thread(
            target=_update_mktcap, args=(None, symbol), daemon=True
        ).start()
    return None


def is_pennystock(symbol: str, sec_type: str) -> bool:
    if sec_type == "CRYPTO":
        return False
    cap = get_cached_mktcap(symbol)
    return cap is not None and cap < PENNYSTOCK_THRESHOLD


# ── Portfolio & Live-Preise ───────────────────────────────────────────────────
def fetch_portfolio(ib) -> list[dict]:
    """
    Paper-Modus: Positionen aus paper_broker + Yahoo-Finance-Preise.
    Live-Modus:  IBKR positions() + reqMktData() + Fundamentals.
    """
    if PAPER_MODE:
        rows = _pb.get_positions()
        # Market Cap im Hintergrund aktualisieren (für STK-Positionen)
        for row in rows:
            if row["sec_type"] == "STK":
                threading.Thread(
                    target=_update_mktcap,
                    args=(None, row["symbol"]),
                    daemon=True,
                ).start()
        return rows

    # ── Live-Modus (IBKR) ─────────────────────────────────────────────────────
    raw_positions = ib.positions()
    if not raw_positions:
        return []

    contracts = [pos.contract for pos in raw_positions]
    ib.qualifyContracts(*contracts)

    ticker_map: dict[int, tuple] = {}
    for pos in raw_positions:
        c = pos.contract
        ticker = ib.reqMktData(
            c,
            genericTickList="",
            snapshot=False,
            regulatorySnapshot=False,
        )
        ticker_map[c.conId] = (pos, ticker)

    ib.sleep(MKT_DATA_WAIT)

    for pos in raw_positions:
        if pos.contract.secType == "STK":
            _update_mktcap(ib, pos.contract)

    rows = []
    for con_id, (pos, ticker) in ticker_map.items():
        c   = pos.contract
        qty = pos.position
        avg = pos.avgCost

        def _ok(v) -> bool:
            return v is not None and v == v and v > 0

        if _ok(ticker.last):
            price, src = ticker.last, "Last"
        elif _ok(ticker.bid) and _ok(ticker.ask):
            price, src = (ticker.bid + ticker.ask) / 2, "Mid"
        elif _ok(ticker.close):
            price, src = ticker.close, "Close"
        else:
            price, src = avg or 0.0, "Cost"

        pnl_abs = (price - avg) * qty if avg else 0.0
        pnl_pct = (price - avg) / avg * 100 if avg else 0.0

        rows.append({
            "symbol":   c.symbol,
            "sec_type": c.secType,
            "exchange": c.exchange or c.primaryExch or "?",
            "con_id":   con_id,
            "currency": c.currency,
            "qty":      qty,
            "avg_cost": avg,
            "price":    price,
            "src":      src,
            "pnl_abs":  pnl_abs,
            "pnl_pct":  pnl_pct,
        })

        ib.cancelMktData(c)

    return sorted(rows, key=lambda r: abs(r["pnl_abs"]), reverse=True)


# ── AI Sentiment  (Paper: lokal | Live: Exa → Sonnet 4.6) ───────────────────
def _fetch_sentiment_bg(symbol: str, sec_type: str) -> None:
    """
    Hintergrund-Thread (keine IBKR-Calls).
    Paper-Modus: Lokale regelbasierte Kurzbeschreibung via local_signals.
    Live-Modus:  Exa Neural Search → Claude Sonnet 4.6 → 1-Satz-Deutsch.
    """
    now = time.time()
    with _sentiment_lock:
        cached = _sentiment_cache.get(symbol)
        if cached and (now - cached[0]) < SENTIMENT_TTL:
            return

    if PAPER_MODE:
        # Lokales Sentiment ohne API-Kosten
        try:
            from local_signals import local_analyze
            sig = local_analyze(symbol, sec_type)
            if sig:
                rsi = sig.get("_rsi", 50)
                vol = sig.get("_vol_ratio", 1.0)
                chg = sig.get("_price_change_pct", 0.0)
                snt = sig.get("sentiment", "neutral")
                text = (
                    f"[PAPER] RSI={rsi:.0f}  VolRatio={vol:.1f}×  "
                    f"Move={chg:+.1f}%  → {snt.upper()}"
                )
            else:
                text = "[PAPER] Keine lokalen Daten verfügbar."
        except Exception as exc:
            text = f"[PAPER] Fehler: {type(exc).__name__}"
    else:
        # Live-Modus: Exa + Claude
        try:
            asset = "crypto" if sec_type == "CRYPTO" else "stock"
            exa   = Exa(api_key=EXA_API_KEY)
            res   = exa.search_and_contents(
                f"{symbol} {asset} price movement news today",
                num_results=5,
                use_autoprompt=True,
                text={"max_characters": 300},
            )
            headlines = (
                "\n".join(f"- {r.title}" for r in res.results if r.title)
                if res.results
                else "No recent news found."
            )

            client = anthropic.Anthropic()
            resp   = client.messages.create(
                model=ANTHROPIC_MODEL,
                max_tokens=90,
                messages=[{
                    "role": "user",
                    "content": (
                        f"Erkläre in einem kurzen Satz auf Deutsch, warum sich "
                        f"{'die Krypto' if sec_type == 'CRYPTO' else 'die Aktie'} "
                        f"{symbol} gerade im Kurs so bewegt. "
                        f"Headlines:\n{headlines}"
                    ),
                }],
            )
            text = resp.content[0].text.strip()
        except Exception as exc:
            text = f"N/A ({type(exc).__name__})"

    with _sentiment_lock:
        _sentiment_cache[symbol] = (time.time(), text)


def get_cached_sentiment(symbol: str) -> str:
    with _sentiment_lock:
        entry = _sentiment_cache.get(symbol)
    return entry[1] if entry else "[dim]…[/dim]"


def trigger_sentiment_updates(rows: list[dict]) -> None:
    """Startet Hintergrund-Threads für abgelaufene oder fehlende Sentiments."""
    now = time.time()
    for row in rows:
        sym = row["symbol"]
        with _sentiment_lock:
            entry = _sentiment_cache.get(sym)
        if not entry or (now - entry[0]) >= SENTIMENT_TTL:
            threading.Thread(
                target=_fetch_sentiment_bg,
                args=(sym, row["sec_type"]),
                daemon=True,
            ).start()


# ── UI Helpers ────────────────────────────────────────────────────────────────
_PENNY_STYLE = Style.parse("bold bright_yellow on grey3")
_NULL_STYLE  = Style.null()


def _price_str(price: float, src: str) -> str:
    fmt = f"{price:,.4f}" if price < 10 else f"{price:,.2f}"
    if src == "Last":
        return f"[bold]{fmt}[/bold]"
    return f"[yellow]{fmt}[/yellow] [dim]{src}[/dim]"


def _mktcap_str(symbol: str, sec_type: str) -> str:
    if sec_type == "CRYPTO":
        return "[dim]N/A[/dim]"
    cap = get_cached_mktcap(symbol)
    if cap is None:
        return "[dim]…[/dim]"
    label = f"{cap / 1_000_000:.0f} Mio." if cap < 1e9 else f"{cap / 1e9:.2f} Mrd."
    return f"[bold bright_yellow]{label} **[/]" if cap < PENNYSTOCK_THRESHOLD else label


# ── Shared State Files ────────────────────────────────────────────────────────
QUANT_ALERTS_FILE   = Path("quant_alerts.json")
WHALE_ALERTS_FILE   = Path("whale_alerts.json")
MARKET_CTX_FILE     = Path("market_context.json")
BOT_PARAMS_FILE     = Path("bot_params.json")
NEWS_VELOCITY_FILE  = Path("news_velocity.json")

def _load_json_file(path: Path, default=None):
    if default is None:
        default = {}
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def load_quant_alerts() -> list[dict]:
    """Liest quant_alerts.json (geschrieben von quant_scanner.py)."""
    if not QUANT_ALERTS_FILE.exists():
        return []
    try:
        data = json.loads(QUANT_ALERTS_FILE.read_text(encoding="utf-8"))
        return [a for a in data if isinstance(a, dict)] if isinstance(data, list) else []
    except Exception:
        return []


def build_quant_alerts_panel() -> Panel:
    """
    QUANT ALERTS Panel: zeigt aktive Ticker die unter Beobachtung stehen.
    Trigger-Typ, Volumen-Ratio, Preisbewegung, aktueller Preis, AI-Signal.
    """
    alerts = load_quant_alerts()

    # Nur Alerts der letzten 10 Minuten anzeigen
    cutoff = time.time() - 600
    active = []
    for a in alerts:
        try:
            ts = datetime.fromisoformat(a.get("timestamp", "")).timestamp()
            if ts >= cutoff:
                active.append((a, ts))
        except Exception:
            pass
    active.sort(key=lambda x: x[1], reverse=True)

    if not active:
        return Panel(
            "[dim]Keine aktiven Quant-Alerts. "
            "quant_scanner.py läuft?[/dim]",
            title="[bold bright_yellow] QUANT ALERTS  –  Markt-Anomalie-Radar [/]",
            border_style="bright_yellow",
        )

    table = Table(
        box=box.SIMPLE_HEAD,
        show_header=True,
        header_style="bold black on bright_yellow",
        border_style="yellow",
        expand=True,
    )
    table.add_column("Symbol",         min_width=7,  no_wrap=True)
    table.add_column("Typ",            min_width=18, no_wrap=True)
    table.add_column("Vol-Ratio",      min_width=9,  justify="right")
    table.add_column("Move %/5min",    min_width=10, justify="right")
    table.add_column("Preis $",        min_width=10, justify="right")
    table.add_column("AI-Signal",      min_width=20, no_wrap=True)
    table.add_column("Zeit",           min_width=8,  no_wrap=True, style="dim")

    for alert, _ in active[:8]:
        sym         = alert.get("symbol", "?")
        ttype       = alert.get("trigger_type", "?")
        vol_ratio   = alert.get("vol_ratio", 0.0)
        vol_pct     = alert.get("vol_pct", 0.0)
        price       = alert.get("current_price", 0.0)
        status      = alert.get("status", "PENDING_ANALYSIS")
        sig_action  = alert.get("signal_action", "")
        sig_score   = alert.get("signal_score", 0)
        ts_str      = alert.get("timestamp", "")[:19][11:]  # HH:MM:SS

        # Trigger-Typ Farbe
        if ttype == "VOLUME_EXPLOSION":
            type_str = "[bold cyan]VOL EXPLOSION[/bold cyan]"
        elif ttype == "VOLATILITY_SPIKE":
            type_str = "[bold magenta]VOLATILITY SPIKE[/bold magenta]"
        else:
            type_str = "[bold red]VOL + VOLATILITY[/bold red]"

        # Vol-Ratio Farbe
        vol_color = "red" if vol_ratio >= 5 else "yellow" if vol_ratio >= 3 else "white"
        vol_str   = f"[{vol_color}]{vol_ratio:.1f}x[/{vol_color}]" if vol_ratio > 0 else "[dim]—[/dim]"

        # Preis-Move Farbe
        move_color = "red" if vol_pct >= 3 else "yellow" if vol_pct >= 1.5 else "white"
        move_str   = f"[{move_color}]{vol_pct:.2f}%[/{move_color}]" if vol_pct > 0 else "[dim]—[/dim]"

        # AI-Signal Status
        if status.startswith("SIGNAL_"):
            st_label = status.replace("SIGNAL_", "")
            color    = "green" if st_label == "GAMECHANGER" else "bright_green" if st_label == "EXECUTE" else "yellow"
            ai_str   = f"[{color}]{sig_action} [{st_label}] S:{sig_score}[/{color}]"
        else:
            ai_str   = "[dim]Analysiere…[/dim]"

        table.add_row(
            f"[bold bright_yellow]{sym}[/bold bright_yellow]",
            type_str,
            vol_str,
            move_str,
            f"${price:,.4f}" if price < 100 else f"${price:,.2f}",
            ai_str,
            ts_str,
        )

    return Panel(
        table,
        title="[bold bright_yellow] !! QUANT ALERTS  –  Markt-Anomalie-Radar !! [/]",
        subtitle=f"[dim]{len(active)} aktive Alerts (letzte 10 Min)  ·  quant_scanner.py[/dim]",
        border_style="bright_yellow",
    )


# ── Forecast Signals laden ────────────────────────────────────────────────────
FORECAST_SIGNALS = Path("forecast_signals.json")

def load_forecast_signals() -> list[dict]:
    """Liest forecast_signals.json (geschrieben von forecast_analyst.py)."""
    if not FORECAST_SIGNALS.exists():
        return []
    try:
        data = json.loads(FORECAST_SIGNALS.read_text(encoding="utf-8"))
        return [s for s in data if isinstance(s, dict)] if isinstance(data, list) else []
    except Exception:
        return []


def build_forecast_panel() -> Panel:
    """
    Kompaktes Panel für ForecastTrader Event Contracts.
    Zeigt: Event, Markt-Prob, AI-Prob, Edge, Richtung, Status.
    """
    signals = load_forecast_signals()

    # Nur aktive (nicht abgelaufene/bestätigte) Signals mit Edge anzeigen
    active = [
        s for s in signals
        if not s.get("confirmed", False)
        and abs(float(s.get("edge", 0))) >= 0.05
    ]
    # Sortieren: größter absoluter Edge zuerst
    active.sort(key=lambda s: abs(float(s.get("edge", 0))), reverse=True)

    if not active:
        return Panel(
            "[dim]Keine aktiven ForecastTrader Signals. "
            "forecast_analyst.py läuft?[/dim]",
            title="[bold magenta] ForecastTrader  –  Event Contracts [/]",
            border_style="magenta",
        )

    table = Table(
        box=box.SIMPLE_HEAD,
        show_header=True,
        header_style="bold white on dark_magenta",
        border_style="magenta",
        expand=True,
    )
    table.add_column("Event Contract",  min_width=35, no_wrap=False)
    table.add_column("Fälligkeit",      min_width=10, no_wrap=True, style="dim")
    table.add_column("Mkt-Prob",        justify="right", min_width=9)
    table.add_column("AI-Prob",         justify="right", min_width=9)
    table.add_column("Edge",            justify="right", min_width=8)
    table.add_column("Aktion",          min_width=6, justify="center")
    table.add_column("Qty",             min_width=5, justify="right")
    table.add_column("Konfidenz",       min_width=9, justify="right")
    table.add_column("Status",          min_width=18, no_wrap=True)
    table.add_column("Begründung",      min_width=30)

    for sig in active[:10]:   # max 10 Einträge für kompakte Darstellung
        edge      = float(sig.get("edge", 0))
        mkt       = float(sig.get("market_prob", 0))
        ai_p      = float(sig.get("ai_prob", 0))
        direction = sig.get("action", "?")
        status    = sig.get("status", "?")
        conf      = float(sig.get("confidence", 0))
        desc      = sig.get("description", "?")
        expiry    = sig.get("expiry", "?")[:10]
        qty       = sig.get("qty", 0)
        reasoning = sig.get("reasoning", "")[:60]

        edge_color  = "green" if edge > 0 else "red"
        dir_color   = "green" if direction == "BUY" else "red"
        status_map  = {
            "EXECUTE":          "[bold green]EXECUTE[/]",
            "PENDING_APPROVAL": "[bold yellow]APPROVAL[/]",
        }
        status_str = status_map.get(status, f"[dim]{status}[/dim]")

        table.add_row(
            f"[bold]{desc[:50]}[/bold]",
            expiry,
            f"{mkt:.3f} ({mkt*100:.0f}%)",
            f"[bold]{ai_p:.3f} ({ai_p*100:.0f}%)[/bold]",
            f"[{edge_color}]{edge:+.3f}[/{edge_color}]",
            f"[{dir_color}]{direction}[/{dir_color}]",
            str(qty),
            f"{conf:.0%}",
            status_str,
            f"[dim]{reasoning}[/dim]",
        )

    last_scan = signals[-1].get("timestamp", "?")[:19] if signals else "?"
    return Panel(
        table,
        title="[bold magenta] ForecastTrader  –  Event Contracts [/]",
        subtitle=f"[dim]{len(active)} aktive Signals  ·  Letzter Scan: {last_scan}[/dim]",
        border_style="magenta",
    )


# ── System-IQ Panel ──────────────────────────────────────────────────────────
def build_system_iq_panel() -> Panel:
    """
    Zeigt den Selbst-Optimierungs-Status des Bots:
    - Aktueller Konfidenz-Schwellwert (Standard vs. optimiert)
    - Win-Rate & Trade-Anzahl aus trades.xlsx
    - Makro-Kontext: SPY/QQQ-Trend, VIX-Level, Market-Regime
    - Aktive Extreme-Events (News-Velocity)
    - Whale-Alerts der letzten 10 Minuten
    """
    params  = _load_json_file(BOT_PARAMS_FILE)
    mctx    = _load_json_file(MARKET_CTX_FILE)
    vel_raw = _load_json_file(NEWS_VELOCITY_FILE, default=[])
    whale_raw = _load_json_file(WHALE_ALERTS_FILE, default=[])

    conf_thresh  = float(params.get("confidence_threshold", 0.70))
    default_conf = 0.70
    opt_count    = int(params.get("optimization_count", 0))
    win_rate     = params.get("last_win_rate")
    total_trades = params.get("total_trades", 0)
    last_opt     = params.get("last_optimization", "–")[:19]

    market_score = mctx.get("market_score", "?")
    regime       = mctx.get("regime", "–")
    spy_trend    = mctx.get("spy_trend", "–")
    qqq_trend    = mctx.get("qqq_trend", "–")
    vix_level    = mctx.get("vix_level", "–")
    vix_regime   = mctx.get("vix_regime", "–")
    spy_price    = mctx.get("spy_price", "–")
    qqq_price    = mctx.get("qqq_price", "–")
    mctx_ts      = mctx.get("timestamp", "–")[:19]

    # Farben
    regime_color = (
        "bold green"  if regime == "RISK_ON"  else
        "bold red"    if regime == "RISK_OFF" else
        "yellow"
    )
    conf_color = "bold red" if conf_thresh > default_conf else "green"
    spy_color  = "green" if spy_trend == "bullish" else "red" if spy_trend == "bearish" else "dim"
    qqq_color  = "green" if qqq_trend == "bullish" else "red" if qqq_trend == "bearish" else "dim"
    vix_color  = (
        "green" if vix_regime == "LOW" else
        "red"   if vix_regime == "HIGH" else "yellow"
    )
    wr_color   = "green" if win_rate and win_rate >= 0.50 else "red"

    # Extreme Events (letzte 60s)
    cutoff = time.time() - 120
    active_vel = []
    if isinstance(vel_raw, list):
        for v in vel_raw:
            try:
                ts = datetime.fromisoformat(v.get("timestamp","")).timestamp()
                if ts >= cutoff and v.get("extreme_event"):
                    active_vel.append(v)
            except Exception:
                pass

    # Whale Alerts (letzte 10 Min)
    whale_cutoff = time.time() - 600
    active_whales = []
    if isinstance(whale_raw, list):
        for w in whale_raw:
            try:
                ts = datetime.fromisoformat(w.get("timestamp","")).timestamp()
                if ts >= cutoff:
                    active_whales.append(w)
            except Exception:
                pass

    # ── Layout ───────────────────────────────────────────────────────────────
    lines: list[str] = []

    # Zeile 1: Konfidenz-Schwellwert
    thresh_note = (
        f"[{conf_color}]{conf_thresh:.0%}[/]"
        + (f"  [dim](+{(conf_thresh-default_conf)*100:.0f}% durch {opt_count}× Optimierung)[/dim]"
           if conf_thresh > default_conf else "  [dim](Standard)[/dim]")
    )
    lines.append(f"[bold]Konfidenz-Schwelle:[/]  {thresh_note}")

    # Zeile 2: Win-Rate
    wr_str = (f"[{wr_color}]{win_rate:.0%}[/]  [dim]({total_trades} Trades)[/dim]"
              if win_rate is not None else "[dim]Keine Daten[/dim]")
    lines.append(f"[bold]Win-Rate:[/]  {wr_str}   "
                 f"[dim]Letzte Optimierung: {last_opt}[/dim]")

    # Zeile 3: Market Context
    vix_str = (f"[{vix_color}]{vix_level}[/]  [dim]({vix_regime})[/dim]"
               if vix_level != "–" else "[dim]–[/dim]")
    lines.append(
        f"[bold]Market Context:[/]  "
        f"Regime=[{regime_color}]{regime}[/]  "
        f"Score={market_score}/100  │  "
        f"SPY=[{spy_color}]{spy_price}[/] {spy_trend}  "
        f"QQQ=[{qqq_color}]{qqq_price}[/] {qqq_trend}  "
        f"VIX={vix_str}  "
        f"[dim](Stand: {mctx_ts})[/dim]"
    )

    # Zeile 4: Extreme Events
    if active_vel:
        vel_syms = "  ".join(
            f"[bold red blink]{v['symbol']}[/] ({v.get('total_60s',0)} Art./60s)"
            for v in active_vel
        )
        lines.append(f"[bold red]!! EXTREME EVENTS:[/]  {vel_syms}")

    # Zeile 5: Whale Alerts
    if active_whales:
        whale_strs = "  ".join(
            f"[bold cyan]{w['symbol']}[/] ${w.get('notional_usd',0)/1e6:.1f}M"
            for w in active_whales[:4]
        )
        lines.append(f"[bold cyan]WHALE ALERTS:[/]  {whale_strs}")

    content = "\n".join(lines) if lines else "[dim]Warte auf Daten…[/dim]"

    notes_raw = params.get("notes", [])
    last_note  = notes_raw[-1] if isinstance(notes_raw, list) and notes_raw else "–"

    return Panel(
        content,
        title="[bold bright_cyan] SYSTEM-IQ  –  Self-Optimizer & Market Context [/]",
        subtitle=f"[dim]Letzter Log: {last_note[:90]}[/dim]",
        border_style="bright_cyan",
    )


# ── Dashboard bauen ───────────────────────────────────────────────────────────
def build_dashboard(rows: list[dict], countdown: int, last_update: str) -> Panel:
    if not rows:
        return Panel(
            f"[yellow]Keine offenen Positionen gefunden.[/]\n"
            f"[dim]Nächster Refresh in {countdown}s  ·  'q' = Panic-Stop[/dim]",
            title="[bold cyan] ** IBKR Live Portfolio Dashboard ** [/]",
            border_style="cyan",
        )

    table = Table(
        box=box.ROUNDED,
        show_header=True,
        header_style="bold white on dark_blue",
        border_style="blue",
        expand=True,
        show_lines=True,
    )
    table.add_column("Symbol",       no_wrap=True,    min_width=8)
    table.add_column("Typ",          no_wrap=True,    min_width=5,  style="dim")
    table.add_column("Exchange",     no_wrap=True,    min_width=6,  style="dim")
    table.add_column("Menge",        justify="right", min_width=10)
    table.add_column("Ø Kurs",       justify="right", min_width=10)
    table.add_column("Live-Kurs",    justify="right", min_width=12)
    table.add_column("P&L $",        justify="right", min_width=12)
    table.add_column("P&L %",        justify="right", min_width=8)
    table.add_column("Mkt Cap",      justify="right", min_width=11)
    table.add_column("AI-Sentiment", min_width=30)

    total_pnl = 0.0
    for row in rows:
        pnl   = row["pnl_abs"]
        pct   = row["pnl_pct"]
        total_pnl += pnl
        cur   = row["currency"]
        sym   = row["symbol"]
        stype = row["sec_type"]

        penny       = is_pennystock(sym, stype)
        row_style   = _PENNY_STYLE if penny else _NULL_STYLE
        pnl_color   = "green" if pnl >= 0 else "red"
        sign        = "+" if pnl >= 0 else ""
        is_crypto   = stype == "CRYPTO"

        sym_cell = f"[bold bright_yellow]** {sym}[/]" if penny else f"[bold yellow]{sym}[/]"
        qty_cell = f"{row['qty']:,.6f}" if is_crypto else f"{row['qty']:,.0f}"
        avg_cell = (
            f"{cur} {row['avg_cost']:,.4f}" if is_crypto
            else f"{cur} {row['avg_cost']:,.2f}"
        )

        table.add_row(
            sym_cell,
            stype,
            row["exchange"],
            qty_cell,
            avg_cell,
            _price_str(row["price"], row["src"]),
            f"[{pnl_color}]{sign}{cur} {pnl:,.2f}[/{pnl_color}]",
            f"[{pnl_color}]{sign}{pct:.2f}%[/{pnl_color}]",
            _mktcap_str(sym, stype),
            get_cached_sentiment(sym),
            style=row_style,
        )

    total_color = "green" if total_pnl >= 0 else "red"
    total_sign  = "+" if total_pnl >= 0 else ""
    subtitle = (
        f"[bold]Gesamt-P&L:[/] [{total_color}]{total_sign}{total_pnl:,.2f}[/{total_color}]"
        f"  │  [dim]Positionen: {len(rows)}"
        f"  ·  Stand: {last_update}"
        f"  ·  Refresh in: {countdown}s"
        f"  ·  [bold]'q'[/bold] = Panic-Stop[/dim]"
    )

    # Equity-Übersicht im Paper-Modus
    paper_equity_str = ""
    if PAPER_MODE:
        try:
            summary = _pb.get_summary()
            pnl_color = "green" if summary["total_pnl_usd"] >= 0 else "red"
            paper_equity_str = (
                f"  ·  [bold]Equity:[/] ${summary['equity_usd']:,.2f}"
                f"  Cash: ${summary['cash_usd']:,.2f}"
                f"  Total P&L: [{pnl_color}]${summary['total_pnl_usd']:+,.2f}[/{pnl_color}]"
                f"  Trades: {summary['total_trades']}"
            )
        except Exception:
            pass

    title_mode = "[bold yellow]PAPER[/] " if PAPER_MODE else "[bold green]IBKR LIVE[/] "
    return Panel(
        table,
        title=f"[bold cyan] ** {title_mode}Portfolio Dashboard ** [/]",
        subtitle=subtitle + paper_equity_str,
        border_style="cyan",
    )


# ── Panic-Switch Handler ──────────────────────────────────────────────────────
def execute_panic_stop(ib) -> None:
    """
    Paper-Modus: Schließt alle Paper-Positionen sofort via paper_broker.
    Live-Modus:  reqGlobalCancel() an IBKR Gateway.
    """
    console.print("\n[bold red blink]** PANIC-SWITCH AKTIVIERT **[/]")
    if PAPER_MODE:
        console.print("[yellow]PAPER-MODUS: Schließe alle Paper-Positionen…[/]")
        try:
            trades = _pb.panic_close_all()
            summary = _pb.get_summary()
            console.print(
                f"[green]OK {len(trades)} Positionen geschlossen.[/]  "
                f"Total P&L: [bold]${summary['total_pnl_usd']:+,.2f}[/]"
            )
        except Exception as exc:
            console.print(f"[red]Fehler beim Paper-Panic-Stop:[/] {exc}")
    else:
        console.print("[yellow]Sende reqGlobalCancel() an IBKR Gateway…[/]")
        try:
            if ib.isConnected():
                ib.reqGlobalCancel()
                console.print("[green]OK Alle ausstehenden Orders wurden storniert.[/]")
                ib.sleep(1)
                ib.disconnect()
                console.print("[green]OK Verbindung getrennt.[/]")
        except Exception as exc:
            console.print(f"[red]Fehler beim Panic-Stop:[/] {exc}")


# ── Hauptschleife ─────────────────────────────────────────────────────────────
def main() -> None:
    mode_label = "[bold yellow]PAPER-MODUS[/] (Yahoo Finance)" if PAPER_MODE \
                 else f"[bold green]LIVE-MODUS[/] (IBKR {IBKR_HOST}:{IBKR_PORT})"
    console.print(
        f"\n[bold cyan]Gamebreaking Dashboard[/]  {mode_label}\n"
        "[dim]Drücke [bold white]'q'[/] für Panic-Switch "
        "(schließt alle Positionen sofort).[/]\n"
    )

    ib = None
    if PAPER_MODE:
        summary = _pb.get_summary()
        console.print(
            f"[green]OK Paper-Portfolio geladen[/]  "
            f"Equity: [bold]${summary['equity_usd']:,.2f}[/]  "
            f"Cash: ${summary['cash_usd']:,.2f}  "
            f"P&L: [bold]${summary['total_pnl_usd']:+,.2f}[/]  "
            f"Positionen: {summary['open_positions']}\n"
        )
    else:
        console.print("[dim]Verbinde mit IBKR Gateway…[/dim]")
        try:
            ib = connect_ibkr()
        except Exception as exc:
            console.print(f"[bold red]Verbindungsfehler:[/] {exc}")
            console.print(
                f"[yellow]Läuft das IBKR Gateway auf {IBKR_HOST}:{IBKR_PORT}? "
                "Sind API-Verbindungen in TWS/Gateway erlaubt?[/]"
            )
            sys.exit(1)
        accounts = ib.managedAccounts()
        console.print(
            f"[green]OK Verbunden[/]  "
            f"Account: [bold]{accounts[0] if accounts else '?'}[/]  "
            f"clientId={CLIENT_ID}\n"
        )

    # Keyboard-Watcher in Hintergrund starten (kein IBKR-Zugriff)
    threading.Thread(target=_keyboard_watcher, daemon=True).start()

    rows: list[dict] = []
    last_update      = "–"
    # Panels einmal pro Datenzyklus gebaut (nicht jede Sekunde neu),
    # damit kein Disk-Read in der 1s-Countdown-Schleife stattfindet.
    _cached_forecast  = build_forecast_panel()
    _cached_quant     = build_quant_alerts_panel()
    _cached_system_iq = build_system_iq_panel()

    # screen=True → Alternate Screen Buffer (wie vim/htop): kein Stacking,
    # kein Flackern, sauberes In-Place-Rendering auch in Windows CMD.
    with Live(
        console=console,
        refresh_per_second=1,
        screen=True,
        auto_refresh=False,
    ) as live:
        while not _quit_event.is_set():

            # ── Portfolio & Sentiment aktualisieren ──────────────────────────
            try:
                ib           = ensure_connected(ib)
                rows         = fetch_portfolio(ib)
                last_update  = datetime.now().strftime("%H:%M:%S")
                trigger_sentiment_updates(rows)
                # Panels nur beim echten Datenzyklus neu bauen (Disk-Read)
                _cached_forecast  = build_forecast_panel()
                _cached_quant     = build_quant_alerts_panel()
                _cached_system_iq = build_system_iq_panel()
            except Exception as exc:
                live.update(
                    Group(
                        Panel(
                            f"[red]Datenabruf-Fehler:[/] {exc}\n"
                            f"[dim]Retry in {REFRESH_INTERVAL}s…[/dim]",
                            border_style="red",
                        ),
                        _cached_system_iq,
                        _cached_quant,
                        _cached_forecast,
                    )
                )
                live.refresh()
                for _ in range(REFRESH_INTERVAL * 10):
                    if _quit_event.is_set():
                        break
                    time.sleep(0.1)
                continue

            # ── Countdown-Schleife (1s-Takt, nur Portfolio-Subtitle ändert sich)
            for countdown in range(REFRESH_INTERVAL, 0, -1):
                if _quit_event.is_set():
                    break
                # Portfolio-Table: reines In-Memory-Rendering (kein I/O)
                # Forecast-Panel: gecacht, kein Disk-Read bis zum nächsten Zyklus
                live.update(
                    Group(
                        build_dashboard(rows, countdown, last_update),
                        _cached_system_iq,
                        _cached_quant,
                        _cached_forecast,
                    )
                )
                live.refresh()   # Exakt 1× pro Sekunde, keine Auto-Redraw-Schleife
                time.sleep(1)

    # ── Panic-Switch oder normales Ende ──────────────────────────────────────
    execute_panic_stop(ib)
    console.print("[dim]Dashboard beendet.[/dim]\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        _quit_event.set()
        console.print("\n[yellow]Ctrl+C erkannt — beende sauber…[/]")
