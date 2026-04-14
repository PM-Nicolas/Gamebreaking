#!/usr/bin/env python3
"""
scanner_engine.py  —  Dynamic Market Universe Scanner
======================================================
Scannt das gesamte handelbare IBKR-Universum jede 60 Sekunden:

  STK (US-Markt):   MOST_ACTIVE, TOP_PERC_GAIN (je Top 50)
  FX:               7 Major-Pairs (statisch + Momentum via IBKR)
  Commodities:      Gold, Silber, Öl, Gas (Futures + ETFs)

Outputs:
  hot_symbols.json     → quant_scanner.py (dynamische Watchlist-Erweiterung)
  quant_triggers.json  → analyst_stocks.py (FX/Commodity Direct-Triggers)

clientId=35  (MCP=1, dash=11, analyst=20, forecast=21, quant=25, exec=30)
"""

import sys, os
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import asyncio, json, shutil, datetime
from pathlib import Path

try:
    from ib_insync import IB, ScannerSubscription, Stock, Forex, ContFuture, util
    util.patchAsyncio()
except ImportError:
    print("[ERROR] pip install ib_insync")
    sys.exit(1)

# ── Konfiguration ──────────────────────────────────────────────────────────────
IBKR_HOST           = "127.0.0.1"
IBKR_PORT           = 7497
CLIENT_ID           = 35
SCAN_INTERVAL_S     = 60
HOT_MAX_PER_SCAN    = 50          # Top-N pro Scanner-Code
HOT_STK_INJECT_MAX  = 20          # Max. Hot-Stocks pro Zyklus an quant_scanner
MAX_PENDING_TRIGGERS = 30         # Max. Einträge in quant_triggers.json

HOT_SYMBOLS_FILE    = Path("hot_symbols.json")
QUANT_TRIGGERS_FILE = Path("quant_triggers.json")

# ── IBKR Scanner Codes (US-Aktien) ────────────────────────────────────────────
SCAN_CODES = [
    ("MOST_ACTIVE",   "Höchstes Volumen heute"),
    ("TOP_PERC_GAIN", "Top Gewinner heute (%)"),
]

# ── FX Major-Pairs (statisch, IDEALPRO) ───────────────────────────────────────
FX_PAIRS: list[dict] = [
    {"symbol": "EURUSD", "sec_type": "CASH", "exchange": "IDEALPRO",
     "base": "EUR", "currency": "USD", "name": "Euro / US-Dollar"},
    {"symbol": "GBPUSD", "sec_type": "CASH", "exchange": "IDEALPRO",
     "base": "GBP", "currency": "USD", "name": "British Pound / US-Dollar"},
    {"symbol": "USDJPY", "sec_type": "CASH", "exchange": "IDEALPRO",
     "base": "USD", "currency": "JPY", "name": "US-Dollar / Yen"},
    {"symbol": "AUDUSD", "sec_type": "CASH", "exchange": "IDEALPRO",
     "base": "AUD", "currency": "USD", "name": "Australischer Dollar / USD"},
    {"symbol": "USDCAD", "sec_type": "CASH", "exchange": "IDEALPRO",
     "base": "USD", "currency": "CAD", "name": "US-Dollar / Kanadischer Dollar"},
    {"symbol": "USDCHF", "sec_type": "CASH", "exchange": "IDEALPRO",
     "base": "USD", "currency": "CHF", "name": "US-Dollar / Schweizer Franken"},
    {"symbol": "NZDUSD", "sec_type": "CASH", "exchange": "IDEALPRO",
     "base": "NZD", "currency": "USD", "name": "Neuseeländischer Dollar / USD"},
]

# ── Commodities — Continuous Futures + ETFs ───────────────────────────────────
COMMODITIES: list[dict] = [
    {"symbol": "GC",  "sec_type": "FUT", "exchange": "COMEX", "currency": "USD",
     "name": "Gold (Futures)",        "multiplier": 100},
    {"symbol": "SI",  "sec_type": "FUT", "exchange": "COMEX", "currency": "USD",
     "name": "Silber (Futures)",       "multiplier": 5000},
    {"symbol": "CL",  "sec_type": "FUT", "exchange": "NYMEX", "currency": "USD",
     "name": "Rohöl WTI (Futures)",    "multiplier": 1000},
    {"symbol": "NG",  "sec_type": "FUT", "exchange": "NYMEX", "currency": "USD",
     "name": "Natural Gas (Futures)",  "multiplier": 10000},
    {"symbol": "GLD", "sec_type": "STK", "exchange": "SMART", "currency": "USD",
     "name": "Gold ETF (SPDR)"},
    {"symbol": "SLV", "sec_type": "STK", "exchange": "SMART", "currency": "USD",
     "name": "Silber ETF (iShares)"},
    {"symbol": "USO", "sec_type": "STK", "exchange": "SMART", "currency": "USD",
     "name": "Öl ETF (US Oil Fund)"},
]


# ── Logging ────────────────────────────────────────────────────────────────────
def _ts() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]

def _log(tag: str, msg: str) -> None:
    print(f"[{_ts()}] [{tag:<20s}] {msg}")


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


# ── IBKR Scanner Subscription ─────────────────────────────────────────────────
async def run_stock_scan(ib: IB, scan_code: str) -> list[dict]:
    """
    Führt einen IBKR-Scan durch (reqScannerDataAsync).
    Gibt Liste von Symbol-Dicts zurück.
    """
    try:
        sub = ScannerSubscription(
            numberOfRows=HOT_MAX_PER_SCAN,
            instrument="STK",
            locationCode="STK.US.MAJOR",
            scanCode=scan_code,
        )
        results = await ib.reqScannerDataAsync(sub)
        symbols = []
        for item in (results or []):
            try:
                cd = getattr(item, "contractDetails", None)
                if cd and hasattr(cd, "contract"):
                    c = cd.contract
                    exchange = (
                        getattr(c, "primaryExch", None)
                        or getattr(c, "exchange", None)
                        or "SMART"
                    )
                    symbols.append({
                        "symbol":    c.symbol,
                        "sec_type":  "STK",
                        "exchange":  exchange,
                        "currency":  c.currency or "USD",
                        "scan_code": scan_code,
                        "rank":      getattr(item, "rank", 999),
                    })
            except Exception as item_exc:
                _log(f"SCAN-ITEM-ERR {scan_code}", str(item_exc))
                continue
        _log(f"SCAN {scan_code}", f"{len(symbols)} Symbole")
        return symbols
    except Exception as exc:
        _log(f"SCAN-ERR {scan_code}", str(exc))
        return []


# ── hot_symbols.json schreiben ─────────────────────────────────────────────────
def write_hot_symbols(stock_results: list[list[dict]]) -> list[dict]:
    """
    Dedupliziert und priorisiert Stocks aus allen Scans.
    Schreibt hot_symbols.json (wird von quant_scanner.py gelesen).
    Gibt die deduplizierte STK-Liste zurück.
    """
    seen: dict[str, dict] = {}
    for scan_list in stock_results:
        for s in scan_list:
            sym = s["symbol"]
            if sym not in seen or s.get("rank", 999) < seen[sym].get("rank", 999):
                seen[sym] = s

    # Sortieren: niedrigster Rank = relevantester
    hot_stocks = sorted(seen.values(), key=lambda x: x.get("rank", 999))

    data = {
        "timestamp":    datetime.datetime.now().isoformat(),
        "hot_stocks":   hot_stocks[:HOT_STK_INJECT_MAX],
        "fx_pairs":     FX_PAIRS,
        "commodities":  COMMODITIES,
        "stats": {
            "total_stocks": len(hot_stocks),
            "injected_stocks": min(len(hot_stocks), HOT_STK_INJECT_MAX),
            "fx_count":     len(FX_PAIRS),
            "commodity_count": len(COMMODITIES),
        },
    }
    _atomic_write(HOT_SYMBOLS_FILE, data)
    _log("HOT-SYMBOLS",
         f"Erfolgreich {len(hot_stocks)} Symbole in hot_symbols.json geschrieben "
         f"(inject: {data['stats']['injected_stocks']}) "
         f"+ {len(FX_PAIRS)} FX + {len(COMMODITIES)} Commodities")
    return hot_stocks[:HOT_STK_INJECT_MAX]


# ── FX + Commodity Direct-Triggers ────────────────────────────────────────────
def inject_fx_commodity_triggers() -> None:
    """
    Schreibt FX-Pairs und Commodities als Direct-Trigger in quant_triggers.json,
    damit analyst_stocks.py sie sofort analysiert (ohne Bar-Check via quant_scanner).
    Nur wenn noch nicht als unverarbeiteter Trigger vorhanden.
    """
    existing = _load_json(QUANT_TRIGGERS_FILE, default=[])
    pending_syms = {t["symbol"] for t in existing if not t.get("processed", False)}

    now = datetime.datetime.now().isoformat()
    new_triggers = []

    for asset in FX_PAIRS + COMMODITIES:
        sym = asset["symbol"]
        if sym in pending_syms:
            continue   # Bereits ausstehend

        sec_type = asset["sec_type"]
        name     = asset.get("name", sym)
        asset_note = {
            "CASH": f"FX-Pair {name} — Macro/Zentralbank-sensitiv. 0.3%+ Move = signifikant.",
            "FUT":  f"Commodity Futures {name} — Geopolitik/Supply-sensitiv. 1%+ Move = signifikant.",
            "STK":  f"Commodity ETF {name} — Commodity-Proxy, normales Aktien-Screening.",
        }.get(sec_type, name)

        new_triggers.append({
            "timestamp":       now,
            "symbol":          sym,
            "sec_type":        sec_type,
            "exchange":        asset.get("exchange", "SMART"),
            "currency":        asset.get("currency", "USD"),
            "trigger_type":    "GLOBAL_SCAN",
            "vol_ratio":       0.0,
            "vol_pct":         0.0,
            "current_price":   None,
            "anomaly_context": (
                f"GLOBAL MARKET SCAN: {asset_note} "
                f"Prüfe aktuelle Bewegung, Momentum und Katalysatoren. "
                f"Bewerte nach Asset-Klassen-spezifischen Schwellenwerten."
            ),
            "asset_class_note": asset_note,
            "processed":       False,
        })

    if new_triggers:
        pending = [t for t in existing if not t.get("processed", False)]
        pending.extend(new_triggers)
        pending = pending[-MAX_PENDING_TRIGGERS:]
        _atomic_write(QUANT_TRIGGERS_FILE, pending)
        _log("FX+CMDTY", f"{len(new_triggers)} Direct-Triggers → {QUANT_TRIGGERS_FILE}")


# ── Hauptschleife ──────────────────────────────────────────────────────────────
async def main() -> None:
    print("=" * 68)
    print("  GAMEBREAKING  —  Dynamic Market Universe Scanner")
    print(f"  Scan-Intervall:  {SCAN_INTERVAL_S}s")
    print(f"  Stock-Scans:     {', '.join(c for c, _ in SCAN_CODES)}")
    print(f"  FX-Pairs:        {len(FX_PAIRS)}  |  Commodities: {len(COMMODITIES)}")
    print(f"  Output:          {HOT_SYMBOLS_FILE}  |  {QUANT_TRIGGERS_FILE}")
    print(f"  clientId:        {CLIENT_ID}")
    print("=" * 68)

    _log("IBKR", f"Verbinde {IBKR_HOST}:{IBKR_PORT} clientId={CLIENT_ID} ...")
    ib: IB | None = None
    try:
        ib = IB()
        await ib.connectAsync(IBKR_HOST, IBKR_PORT, clientId=CLIENT_ID, readonly=True)
        account = ib.managedAccounts()[0] if ib.managedAccounts() else "?"
        _log("IBKR", f"OK  Account={account}")
    except Exception as exc:
        _log("IBKR", f"Verbindung fehlgeschlagen: {exc}")
        sys.exit(1)

    cycle = 0
    while True:
        cycle += 1
        _log("CYCLE", f"#{cycle}  —  Scanne Markt-Universum …")

        # ── Parallele Stock-Scans ──────────────────────────────────────────────
        scan_tasks = [run_stock_scan(ib, code) for code, _ in SCAN_CODES]
        scan_results = await asyncio.gather(*scan_tasks, return_exceptions=True)
        clean_results = [r if isinstance(r, list) else [] for r in scan_results]

        # ── hot_symbols.json schreiben ─────────────────────────────────────────
        try:
            write_hot_symbols(clean_results)
        except Exception as exc:
            _log("HOT-ERR", str(exc))

        # ── FX + Commodity Triggers injizieren ────────────────────────────────
        try:
            inject_fx_commodity_triggers()
        except Exception as exc:
            _log("FX-ERR", str(exc))

        next_at = (
            datetime.datetime.now() + datetime.timedelta(seconds=SCAN_INTERVAL_S)
        ).strftime("%H:%M:%S")
        _log("SLEEP", f"Nächster Scan ~{next_at}")
        await asyncio.sleep(SCAN_INTERVAL_S)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[EXIT] scanner_engine.py beendet.")
