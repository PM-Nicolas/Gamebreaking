#!/usr/bin/env python3
"""
forecast_analyst.py  -  IBKR ForecastTrader Event Contract Analyst
====================================================================
Scannt IBKR ForecastEx Event Contracts auf wirtschaftliche Ereignisse.

Logik:
  1. Entdecke aktive Contracts via reqContractDetails()
  2. Lese aktuellen Marktpreis (Bid/Ask-Mitte = Markt-Wahrscheinlichkeit 0.0–1.0)
  3. Claude Sonnet 4.6 schätzt "wahre" Wahrscheinlichkeit via Exa-News
  4. Edge = ai_prob - market_prob
     Wenn |Edge| > 10% → Signal in forecast_signals.json

ForecastEx Contracts: secType='FORESCAST', exchange='ForecastEx'
  Preis: 0.00 (0% Wahrscheinlichkeit) bis 1.00 (100%)

Pakete: pip install ib_insync anthropic exa-py
"""

import sys, os
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import asyncio, json, re, datetime, shutil
from pathlib import Path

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
        return content[-2000:] if len(content) > 2000 else content
    except Exception:
        return ""

# ── Dependencies ───────────────────────────────────────────────────────────────
_missing: list[str] = []
try:
    from ib_insync import IB, Contract, Forex, util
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

if _missing:
    print(f"[ERROR] pip install {' '.join(_missing)}")
    sys.exit(1)

# ── Konfiguration ──────────────────────────────────────────────────────────────
IBKR_HOST           = "127.0.0.1"
IBKR_PORT           = 7497
CLIENT_ID           = 21               # Kein Konflikt: MCP=1, dashboard=11, analyst_stocks=20, executor_stocks=30
EDGE_THRESHOLD      = 0.03             # 3% Mindest-Edge für Signal (Hybrid-Modus: sensitiver bei Sektor-Trends)
CONFIDENCE_THRESH   = 0.75             # Mindest-AI-Konfidenz
AUTOPILOT_LIMIT_EUR = 150.0
EUR_USD_FALLBACK    = 1.08
SCAN_INTERVAL_S     = 90               # Sekunden zwischen Scans
MKT_DATA_WAIT       = 2.5
EXA_API_KEY         = "2ae8acc3-10a5-4207-97d4-fe549ddc5ae4"
SONNET_MODEL        = "claude-sonnet-4-6"
FORECAST_SIGNALS    = Path("forecast_signals.json")

# ── Event-Suchbegriffe für reqContractDetails ─────────────────────────────────
# Alle verfügbaren ForecastEx-Kategorien (maximale Abdeckung)
EVENT_SEARCH_TERMS = [
    # Zinsen & Geldpolitik
    "Fed", "FedFunds", "FOMC", "Rate",
    # Inflation & Preise
    "CPI", "Inflation", "PCE", "PPI",
    # Arbeitsmarkt
    "NFP", "Payroll", "Unemployment", "Jobs", "Claims",
    # Wirtschaftswachstum
    "GDP", "Growth", "Recession",
    # Stimmungsindikatoren
    "ISM", "PMI", "Consumer", "Sentiment",
    # Immobilien & Konsum
    "Housing", "Retail", "Sales",
    # Handel & Außenwirtschaft
    "Trade", "Deficit", "Tariff",
    # Staatsfinanzen
    "Treasury", "Debt", "Budget",
    # Energie & Rohstoffe
    "Oil", "Crude", "OPEC", "Gold",
    # Krypto (ForecastEx bietet BTC-Preiscontracts)
    "Bitcoin", "BTC", "Crypto",
    # Politik & Wahlen
    "Election", "Vote", "President",
    # Unternehmens-Events
    "Earnings", "IPO",
]

# ── Kontextuelles Hintergrundwissen pro Event-Typ ─────────────────────────────
EVENT_CONTEXT: dict[str, str] = {
    "fed":          "Federal Reserve interest rate decision. Schlüsselfaktoren: CME FedWatch Tool, aktuelle Inflation, jüngste Fed-Statements (hawkish/dovish), Beschäftigung.",
    "fedfunds":     "Federal Funds Rate Entscheidung. Schlüsselfaktoren: CME FedWatch Wahrscheinlichkeiten, Dot-Plot, aktuelle Inflation vs. 2%-Ziel.",
    "fomc":         "FOMC Meeting Rate Decision. Analyse: aktuelle FedWatch-Daten, letztes Meeting-Statement, Inflations- und Beschäftigungstrend.",
    "cpi":          "US Consumer Price Index. Schlüsselfaktoren: Core CPI Trend, Fed-Ziel 2%, Energie/Lebensmittelpreise, Konsensus-Prognose.",
    "inflation":    "US Inflation Metric. Analyse: CPI/PCE Trend, Fed-Reaktionsfunktion, Konsens der Ökonomen.",
    "nfp":          "US Non-Farm Payrolls (Beschäftigungsbericht). Schlüsselfaktoren: Vormonat, ADP-Bericht, Initial Jobless Claims, Konsensus.",
    "payroll":      "US Payrolls Report. Analyse: ADP-Vorindikator, Claims-Trend, Konsensus-Erwartung.",
    "unemployment": "US Unemployment Rate. Schlüsselfaktoren: U-3/U-6, JOLTS Job Openings, Claims, Lohnwachstum.",
    "gdp":          "US GDP Wachstumsrate. Schlüsselfaktoren: Atlanta Fed GDPNow, Trade Balance, Consumer Spending, PCE.",
    "pce":          "US Personal Consumption Expenditures (Fed-Lieblingsindikator). Schlüsselfaktoren: Core PCE vs. 2%-Ziel, monatliche Veränderung.",
    "ppi":          "US Producer Price Index. Schlüsselfaktoren: Supply-Chain-Druck, monatliche Änderung, Konsens.",
    "ism":          "US ISM Manufacturing/Services PMI. Schlüsselfaktoren: Schwelle 50 (Expansion/Kontraktion), Auftragseingänge, Beschäftigungskomponente.",
    "pmi":          "Purchasing Managers Index. Schlüsselfaktoren: Schwelle 50, neue Aufträge, Produktion, Beschäftigung.",
    "consumer":     "US Consumer Confidence/Spending. Schlüsselfaktoren: Michigan Sentiment, Conference Board, PCE-Daten.",
    "sentiment":    "Consumer/Business Sentiment Index. Schlüsselfaktoren: Erwartungskomponente, aktuelle Lage, Inflationserwartungen.",
    "housing":      "US Housing Market Data (Starts, Permits, Sales). Schlüsselfaktoren: 30yr Mortgage Rate, Inventar, Preistrend.",
    "retail":       "US Retail Sales. Schlüsselfaktoren: ex-Auto-Komponente, Vormonat-Revision, Konsensus.",
    "sales":        "US Sales Data. Analyse: Trend, Konsensus, Verbraucherausgaben.",
    "trade":        "US Trade Balance / Defizit. Schlüsselfaktoren: Exporte vs. Importe, USD-Stärke, China-Handel.",
    "deficit":      "US Fiscal Deficit / Trade Deficit. Analyse: CBO-Prognosen, Zoll-Effekte, Staatsausgaben.",
    "tariff":       "US Trade Tariffs. Analyse: Handelspartner-Reaktionen, Inflationseffekt, politische Entwicklungen.",
    "treasury":     "US Treasury Yields / Auktionen. Schlüsselfaktoren: 10yr Yield, Bid-to-Cover, Nachfrage ausländischer Investoren.",
    "debt":         "US National Debt / Debt Ceiling. Analyse: Schuldenobergrenze, X-Date, Fiskalverhandlungen.",
    "budget":       "US Federal Budget. Schlüsselfaktoren: Ausgaben vs. Einnahmen, Defizit, Continuing Resolutions.",
    "oil":          "Crude Oil Price / OPEC Production. Schlüsselfaktoren: EIA Inventory, OPEC-Entscheidungen, globale Nachfrage.",
    "crude":        "Crude Oil. Schlüsselfaktoren: WTI vs. Brent, OPEC+ Fördermengen, US Strategic Reserve.",
    "opec":         "OPEC/OPEC+ Förderentscheidung. Analyse: aktuelle Quoten, Mitgliedskonformität, Saudiarabien-Strategie.",
    "gold":         "Gold Price. Schlüsselfaktoren: USD-Stärke, Realzinsen, geopolitische Risiken, ETF-Flows.",
    "bitcoin":      "Bitcoin Price Event Contract. Schlüsselfaktoren: On-Chain-Daten, ETF-Flows, Macro-Risk-Sentiment, Halving-Zyklus.",
    "btc":          "Bitcoin Price. Analyse: Spot-ETF-Flows, Miner-Aktivität, Liquiditäts-Cluster, Korrelation zu Nasdaq.",
    "crypto":       "Cryptocurrency Market Event. Schlüsselfaktoren: BTC-Dominanz, Stablecoin-Flows, Regulatory News.",
    "election":     "US/Global Election Event. Schlüsselfaktoren: aktuelle Polls, Electoral College, Swing States, Prediction Markets.",
    "vote":         "Wahlabstimmung oder Abstimmungsergebnis. Analyse: aktuelle Umfragen, historische Muster, Wahlbeteiligung.",
    "president":    "US Presidential Election/Approval. Schlüsselfaktoren: Approval Rating, Primary Results, Battleground States.",
    "earnings":     "Corporate Earnings Event. Schlüsselfaktoren: EPS-Konsensus, Revenue-Guidance, Options-Implied-Move.",
    "ipo":          "IPO Event. Analyse: Bewertung vs. Peer-Group, Lock-Up-Perioden, Marktumfeld.",
    "rate":         "Interest Rate Decision. Schlüsselfaktoren: FedWatch-Tool, aktuelle Inflation, Zentralbank-Kommunikation.",
    "recession":    "US Recession Probability. Schlüsselfaktoren: Yield-Curve-Inversion, Leading Indicators, ISM, Arbeitsmarkt.",
    "growth":       "GDP Growth Forecast. Analyse: Atlanta Fed GDPNow, Bloomberg Konsensus, Handelsströme.",
    "claims":       "US Initial Jobless Claims. Schlüsselfaktoren: 4-Wochen-Durchschnitt, saisonale Anpassung, Konsensus.",
    "jobs":         "US Jobs Report / Labor Market. Schlüsselfaktoren: NFP, ADP, JOLTS, Lohnwachstum.",
    "manufacturing": "US Manufacturing Data. Schlüsselfaktoren: ISM Manufacturing, Durable Goods Orders, Kapazitätsauslastung.",
}

def _get_event_context(description: str) -> str:
    desc_low = description.lower()
    for key, ctx in EVENT_CONTEXT.items():
        if key in desc_low:
            return ctx
    return "Wirtschaftliches Ereignis. Analysiere aktuelle Datenpunkte, Konsensus-Prognosen und Markterwartungen."


# ── Logging ────────────────────────────────────────────────────────────────────
def _ts() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]

def _log(tag: str, msg: str) -> None:
    print(f"[{_ts()}] [{tag}] {msg}")


# ── Atomic File I/O ────────────────────────────────────────────────────────────
def _atomic_write(path: Path, data: list | dict) -> None:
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

def _upsert_signal(sig: dict) -> None:
    signals = _load_json(FORECAST_SIGNALS)
    for i, s in enumerate(signals):
        if s.get("contract_id") == sig["contract_id"]:
            signals[i] = sig
            _atomic_write(FORECAST_SIGNALS, signals)
            return
    signals.append(sig)
    _atomic_write(FORECAST_SIGNALS, signals)


# ── IBKR: ForecastEx Contract Discovery ───────────────────────────────────────
def _discover_contracts_sync(ib: IB) -> list[dict]:
    """
    Sucht aktive ForecastEx Contracts via reqContractDetails().
    Gibt [{contract, description, expiry}, ...] zurück.
    """
    found: list[dict] = []
    seen_ids: set[int] = set()

    for term in EVENT_SEARCH_TERMS:
        try:
            template = Contract(
                secType="FORESCAST",
                exchange="ForecastEx",
                localSymbol=term,
            )
            details = ib.reqContractDetails(template)
            for d in details:
                c = d.contract
                if c.conId not in seen_ids:
                    seen_ids.add(c.conId)
                    found.append({
                        "contract":    c,
                        "description": d.longName or d.marketName or c.localSymbol or term,
                        "expiry":      c.lastTradeDateOrContractMonth or "",
                    })
        except Exception as exc:
            _log("DISCOVER", f"'{term}' Fehler: {exc}")
        ib.sleep(0.25)

    _log("DISCOVER", f"{len(found)} ForecastEx Contracts gefunden")
    return found


async def discover_contracts(ib: IB) -> list[dict]:
    return await asyncio.to_thread(_discover_contracts_sync, ib)


# ── IBKR: Marktpreis = Markt-Wahrscheinlichkeit ────────────────────────────────
def _get_market_prob_sync(ib: IB, contract: Contract) -> tuple[float | None, str]:
    """
    Bid/Ask-Mitte = Markt-implizierte Wahrscheinlichkeit (0.0–1.0).
    """
    try:
        ticker = ib.reqMktData(contract, genericTickList="", snapshot=False)
        ib.sleep(MKT_DATA_WAIT)
        bid, ask, last, close_ = ticker.bid, ticker.ask, ticker.last, ticker.close
        ib.cancelMktData(contract)

        def _ok(v) -> bool:
            return v is not None and v == v and 0.0 < v <= 1.0

        if _ok(bid) and _ok(ask):
            return (bid + ask) / 2, "Mid"
        if _ok(last):
            return last, "Last"
        if _ok(close_):
            return close_, "Close"
        return None, "N/A"
    except Exception as exc:
        return None, f"Err:{exc}"


async def get_market_prob(ib: IB, contract: Contract) -> tuple[float | None, str]:
    return await asyncio.to_thread(_get_market_prob_sync, ib, contract)


# ── Exa: Aktuelle News für Event ───────────────────────────────────────────────
def _fetch_event_news_sync(exa: Exa, description: str) -> str:
    try:
        res = exa.search_and_contents(
            f"{description} forecast data consensus probability latest 2026",
            num_results=5,
            use_autoprompt=True,
            text={"max_characters": 400},
        )
        if not res.results:
            return "Keine aktuellen Daten gefunden."
        return "\n".join(
            f"- {r.title}\n  {(r.text or '')[:300]}"
            for r in res.results if r.title
        )
    except Exception as exc:
        return f"Exa Fehler: {exc}"


async def fetch_event_news(exa: Exa, description: str) -> str:
    return await asyncio.to_thread(_fetch_event_news_sync, exa, description)


# ── AI: Wahrscheinlichkeits-Schätzung (Sonnet 4.6) ────────────────────────────
async def ai_estimate(
    client: anthropic.AsyncAnthropic,
    description: str,
    market_prob: float,
    news_text: str,
    expiry: str,
) -> dict | None:
    """
    Sonnet 4.6: Schätzt wahre Eintrittwahrscheinlichkeit des Events.
    Schnell (kein Extended Thinking) – geeignet für 90s-Intervall.
    """
    context = _get_event_context(description)
    learned_rules = _load_learned_rules()
    rules_section = (
        f"\n\nGELERNTE FORECAST-REGELN (aus KI-Review vergangener Trades — ZWINGEND beachten):\n"
        f"{learned_rules}\n"
        f"Bei Regelverstoß: confidence senken und in reasoning nennen.\n"
    ) if learned_rules else ""

    prompt = f"""Du bist ein quantitativer Makro-Ökonom und Forecaster.{rules_section}

EVENT CONTRACT:    {description}
FÄLLIGKEIT:        {expiry or 'Unbekannt'}
MARKTPREIS:        {market_prob:.4f}  ({market_prob*100:.1f}% Markt-Wahrscheinlichkeit)

EVENT-KONTEXT:
{context}

AKTUELLE NACHRICHTEN & DATEN:
{news_text}

AUFGABE:
Schätze die reale Eintrittwahrscheinlichkeit dieses wirtschaftlichen Ereignisses.
Nutze: Konsensus-Prognosen, aktuelle Datenpunkte, Zentralbank-Statements, Marktindikatoren.

Antworte AUSSCHLIESSLICH mit diesem JSON:
{{
  "ai_probability": 0.65,
  "confidence": 0.75,
  "direction": "BUY",
  "reasoning": "Begründung auf Deutsch, max 2 Sätze.",
  "key_factors": ["Faktor 1", "Faktor 2"]
}}

Regeln:
- ai_probability: deine geschätzte Wahrscheinlichkeit (0.0–1.0)
- confidence: Sicherheit deiner Schätzung (0.0–1.0)
- direction: "BUY" wenn ai_probability > {market_prob:.4f} + {EDGE_THRESHOLD} (unterbewertet)
             "SELL" wenn ai_probability < {market_prob:.4f} - {EDGE_THRESHOLD} (überbewertet)
             "HOLD" wenn kein klarer Edge
- Keine anderen Felder, kein Text außerhalb des JSON"""

    try:
        resp = await client.messages.create(
            model=SONNET_MODEL,
            max_tokens=350,
            messages=[{"role": "user", "content": prompt}],
        )
        text = next((b.text.strip() for b in resp.content if b.type == "text"), "")
        m = re.search(r'\{.*\}', text, re.DOTALL)
        return json.loads(m.group()) if m else None
    except Exception as exc:
        _log("AI-ERR", f"'{description[:40]}': {exc}")
        return None


# ── Pipeline: Ein Contract analysieren ────────────────────────────────────────
async def analyze_one(
    entry: dict,
    ib: IB,
    exa: Exa,
    client: anthropic.AsyncAnthropic,
    eur_usd: float,
) -> dict | None:
    contract    = entry["contract"]
    description = entry["description"]
    expiry      = entry["expiry"]

    # Marktpreis + News parallel holen
    market_prob, src = await get_market_prob(ib, contract)
    news_text = await fetch_event_news(exa, description)

    if market_prob is None:
        _log("SKIP", f"{description[:45]} – kein Marktpreis ({src})")
        return None

    # AI-Analyse
    ai_result = await ai_estimate(client, description, market_prob, news_text, expiry)
    if not ai_result:
        return None

    ai_prob    = float(ai_result.get("ai_probability", market_prob))
    confidence = float(ai_result.get("confidence", 0.0))
    direction  = str(ai_result.get("direction", "HOLD")).upper()
    reasoning  = ai_result.get("reasoning", "")
    factors    = ai_result.get("key_factors", [])
    edge       = ai_prob - market_prob

    _log(
        "EDGE",
        f"{description[:35]:<35s}  mkt={market_prob:.3f}  "
        f"ai={ai_prob:.3f}  edge={edge:+.3f}  "
        f"conf={confidence:.0%}  dir={direction}"
    )

    # Kein Signal wenn Edge zu klein oder Konfidenz zu gering
    if abs(edge) < EDGE_THRESHOLD or confidence < CONFIDENCE_THRESH or direction == "HOLD":
        return None

    # Positionsgröße berechnen
    # BUY:  zahle market_prob pro Kontrakt, Auszahlung 1.0 wenn Event eintritt
    # SELL: zahle (1-market_prob) pro Kontrakt (Short), Auszahlung 1.0 wenn NICHT eintritt
    cost_per_contract_usd = market_prob if direction == "BUY" else (1.0 - market_prob)
    cost_per_contract_eur = max(cost_per_contract_usd / eur_usd, 0.001)
    qty               = max(1, min(20, int(AUTOPILOT_LIMIT_EUR / cost_per_contract_eur)))
    position_size_eur = round(qty * cost_per_contract_eur, 2)

    status = "EXECUTE" if position_size_eur <= AUTOPILOT_LIMIT_EUR else "PENDING_APPROVAL"

    sig = {
        "contract_id":       contract.conId,
        "timestamp":         datetime.datetime.now().isoformat(),
        "description":       description,
        "expiry":            expiry,
        "sec_type":          "FORESCAST",
        "exchange":          "ForecastEx",
        "action":            direction,
        "qty":               qty,
        "market_prob":       round(market_prob, 4),
        "ai_prob":           round(ai_prob, 4),
        "edge":              round(edge, 4),
        "limit_price":       round(market_prob, 4),
        "position_size_eur": position_size_eur,
        "confidence":        round(confidence, 3),
        "confirmed":         False,
        "status":            status,
        "reasoning":         reasoning,
        "key_factors":       factors,
        "price_source":      src,
        "note":              f"Edge={edge:+.1%} | Sonnet 4.6 + Exa Neural Search",
    }

    _log(
        "SIGNAL",
        f"{description[:40]}  {direction}  qty={qty}  "
        f"edge={edge:+.1%}  size={position_size_eur:.0f}EUR  [{status}]"
    )
    return sig


# ── Scan-Zyklus ────────────────────────────────────────────────────────────────
async def run_scan(
    ib: IB,
    exa: Exa,
    client: anthropic.AsyncAnthropic,
    eur_usd: float,
    scan_nr: int,
) -> None:
    _log(f"SCAN #{scan_nr}", "Starte ForecastEx Discovery...")

    contracts = await discover_contracts(ib)
    if not contracts:
        _log(f"SCAN #{scan_nr}", "Keine Contracts gefunden. IBKR ForecastTrader aktiv?")
        return

    _log(f"SCAN #{scan_nr}", f"Analysiere {len(contracts)} Event Contracts...")

    # Sequentiell analysieren (Rate-Limiting für API)
    new_signals = 0
    for entry in contracts:
        try:
            sig = await analyze_one(entry, ib, exa, client, eur_usd)
            if isinstance(sig, dict):
                _upsert_signal(sig)
                new_signals += 1
        except Exception as exc:
            _log("ERR", f"{entry.get('description', '?')[:40]}: {exc}")
        await asyncio.sleep(1.0)  # Rate-Limit

    _log(f"SCAN #{scan_nr}", f"Fertig. {new_signals} Signals → {FORECAST_SIGNALS}")


# ── EUR/USD ────────────────────────────────────────────────────────────────────
def _get_eur_usd_sync(ib: IB) -> float:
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


# ── Hauptschleife ──────────────────────────────────────────────────────────────
async def main() -> None:
    print("=" * 64)
    print("  GAMEBREAKING  –  ForecastTrader Analyst")
    print(f"  Modell:         {SONNET_MODEL}")
    print(f"  Edge-Schwelle:  {EDGE_THRESHOLD:.0%}  |  Min-Konfidenz: {CONFIDENCE_THRESH:.0%}  [HYBRID-MODUS]")
    print(f"  Scan-Intervall: {SCAN_INTERVAL_S}s  |  clientId={CLIENT_ID}")
    print(f"  Output:         {FORECAST_SIGNALS}")
    print("=" * 64)

    ib: IB | None = None
    try:
        ib = IB()
        await ib.connectAsync(IBKR_HOST, IBKR_PORT, clientId=CLIENT_ID, readonly=True)
        account = ib.managedAccounts()[0] if ib.managedAccounts() else "?"
        _log("IBKR", f"Verbunden  Account={account}  clientId={CLIENT_ID}")
    except Exception as exc:
        _log("IBKR", f"Verbindung fehlgeschlagen: {exc}")
        _log("IBKR", "Weiter ohne IBKR (kein Marktpreis verfügbar)")
        ib = None

    eur_usd = EUR_USD_FALLBACK
    if ib:
        eur_usd = await asyncio.to_thread(_get_eur_usd_sync, ib)
        _log("IBKR", f"EUR/USD = {eur_usd:.4f}")

    client     = anthropic.AsyncAnthropic()
    exa_client = Exa(api_key=EXA_API_KEY)
    scan_nr    = 0

    while True:
        scan_nr += 1
        try:
            await run_scan(ib, exa_client, client, eur_usd, scan_nr)
        except Exception as exc:
            _log("ERROR", f"Scan #{scan_nr} fehlgeschlagen: {exc}")

        next_at = (
            datetime.datetime.now() + datetime.timedelta(seconds=SCAN_INTERVAL_S)
        ).strftime("%H:%M:%S")
        _log("SLEEP", f"Nächster Scan ~{next_at}")
        await asyncio.sleep(SCAN_INTERVAL_S)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[EXIT] forecast_analyst.py beendet.")
