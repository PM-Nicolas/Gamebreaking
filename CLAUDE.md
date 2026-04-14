# Gamebreaking — Finale Architektur

## 1. Broker & Execution

- **Primary Broker:** Interactive Brokers (IBKR) via `ibkr-mcp` MCP-Server
- **Python-Direktzugriff:** `ib_insync` (clientId=10, MCP belegt clientId=1)
- **Gateway:** `127.0.0.1:7497` (Paper) / `127.0.0.1:7496` (Live)
- **Assets:** Cross-Asset — Aktien (`STK`), Krypto (`CRYPTO`), Optionen (`OPT`), Futures (`FUT`)
- **Fokus:** Aktive Beobachtung von **Pennystocks** (Market Cap < 300 Mio. $)

---

## 2. Intelligence & News

- **Search Engine:** Exa AI (Neural Search) — rauschfreie Finanz-News & SEC-Filings
  - API-Key in `EXA_API_KEY` im jeweiligen Skript
  - `use_autoprompt=True`, `text.max_characters=300`

- **Sentiment-Analyse — Hybrid-Modell:**

  | Kontext | Modell | Begründung |
  |---------|--------|------------|
  | Live-Dashboard | `claude-sonnet-4-6` | Geschwindigkeit, 30s-Refresh |
  | Trade-Verifikation (`analyst.py`) | `claude-opus-4-6` (Effort: Max) | Maximale Analysetiefe vor Order-Freigabe |

---

## 3. Komponenten

### `dashboard.py` — Live Terminal
- Lädt Portfolio dynamisch via `ib_insync` (keine hardcodierten Symbole)
- Kontrakte über `qualifyContracts()` + `conId` eindeutig identifiziert
- Live-Preise: Last → Mid(Bid/Ask) → Close → AvgCost
- Unrealisierter P&L pro Position + Gesamtsumme
- **Neon-Gelber Alarm** für jede Position mit Market Cap < 300 Mio. $ (Pennystock-Flag)
- AI-Sentiment per Exa + Sonnet 4.6, gecacht 5 Min, Hintergrund-Threads
- Auto-Refresh alle 30 Sekunden mit Live-Countdown

### `analyst.py` — Hintergrund-Scanner
- Scannt kontinuierlich auf **Volumen-Spikes** und ungewöhnliche Preisbewegungen
- Verwendet Opus 4.6 (Effort: Max) zur Signal-Validierung
- Schreibt validierte Empfehlungen nach `signals.json`
- Läuft parallel zu `dashboard.py` als separater Prozess

### `signals.json` — Signal-Zwischenspeicher
- Zwischenspeicher für KI-Empfehlungen vor manueller oder autonomer Freigabe
- Pflichtfelder: `symbol`, `action` (`BUY`/`SELL`), `qty`, `confidence`, `confirmed`
- Opus-Confidence-Score wird als `"confidence": 0.0–1.0` gespeichert

```json
{
  "symbol": "AAPL",
  "action": "BUY",
  "qty": 5,
  "limit_price": 195.00,
  "confidence": 0.97,
  "confirmed": false,
  "note": "Volumen-Spike +340%, SEC-Filing positiv"
}
```

---

## 4. Sicherheitsregeln & Autonomie

### Autopilot-Modus
- Trades mit Positionsgröße **≤ 150 €** werden **autonom ausgeführt**, wenn:
  - Opus 4.6 Risk-Check **≥ 95 % Confidence**
  - `signals.json`-Eintrag vorhanden (von `analyst.py` geschrieben)
- Kein manueller Eingriff erforderlich in diesem Bereich

### Manuelle Freigabe erforderlich bei:
- Positionsgröße **> 150 €**
- Market Cap des Ziels **< 10 Mio. $** (Extrem-Warnstufe)
- Confidence des Opus-Checks **< 95 %**

### Panic-Switch
- Globaler Stopp-Befehl im Terminal schließt **sofort alle offenen Positionen**
- Tastenkürzel / Kommando: wird in `dashboard.py` implementiert
- Sendet Market-Orders zum sofortigen Schließen aller Positionen via IBKR

---

## 5. Abhängigkeiten

```
ib_insync>=0.9.86  # IBKR Gateway-Verbindung
rich>=13.0.0       # Terminal-UI
anthropic>=0.40.0  # Sonnet 4.6 (Dashboard) + Opus 4.6 (analyst.py)
exa-py>=2.9.0      # Neural News Search & SEC-Filings
```

Installation: `pip install -r requirements.txt`
