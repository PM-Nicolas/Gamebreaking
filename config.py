#!/usr/bin/env python3
"""
config.py — Gamebreaking Globaler Konfigurationsschalter
=========================================================

PAPER_MODE = True   → Kostenloser Paper-Trading-Modus
                       - Yahoo Finance für Marktdaten (keine IBKR-Verbindung nötig)
                       - Lokale Signalvalidierung    (kein Claude API / Exa-Kosten)
                       - Internes Paper-Portfolio    (JSON-Persistenz, P&L-Tracking)

PAPER_MODE = False  → Live-Modus (nach Einzahlung aktivieren)
                       - IBKR für Marktdaten + echte Orders
                       - Claude Opus 4.6 (Extended Thinking) für Signalanalyse
                       - Exa AI Neural Search für News & Social

Alle anderen Features bleiben identisch: Crypto-Shorting, Futures, alle
Asset-Klassen, Excel-Export, KPIs, Quant-Scanner, Forecast-Trader.
"""

# ══════════════════════════════════════════════════════════════════════════════
#  ► HAUPT-SCHALTER  (nur diese Zeile ändern für Live-Umschaltung)
# ══════════════════════════════════════════════════════════════════════════════
PAPER_MODE = True        # True = Paper Trading | False = Live IBKR + Claude API

# ── Paper Trading ─────────────────────────────────────────────────────────────
PAPER_STARTING_CASH_USD = 10_000.0    # Virtuelles Startkapital in USD
PAPER_PORTFOLIO_FILE          = "paper_portfolio.json"
PAPER_CRYPTO_PORTFOLIO_FILE   = "paper_crypto_portfolio.json"
PAPER_CRYPTO_STARTING_CASH_USD = 2_000.0   # Separates virtuelles Crypto-Budget
PAPER_SLIPPAGE_PCT             = 0.001      # 0.1% Slippage-Simulation (realistisch)

# ── IBKR (nur relevant wenn PAPER_MODE = False) ───────────────────────────────
IBKR_HOST             = "127.0.0.1"
IBKR_PORT             = 7497          # 7497 = IBKR Paper | 7496 = IBKR Live
CLIENT_ID_DASHBOARD   = 11
CLIENT_ID_ANALYST     = 20
CLIENT_ID_EXECUTOR    = 30

# ── Yahoo Finance Ticker-Mapping (IBKR-Symbol → Yahoo Finance) ────────────────
YF_FUTURES_MAP: dict[str, str] = {
    "GC":  "GC=F",    # Gold
    "CL":  "CL=F",    # Crude Oil (WTI)
    "ES":  "ES=F",    # S&P 500 E-Mini
    "NQ":  "NQ=F",    # Nasdaq 100 E-Mini
    "YM":  "YM=F",    # Dow Jones E-Mini
    "RTY": "RTY=F",   # Russell 2000
    "ZW":  "ZW=F",    # Wheat
    "ZC":  "ZC=F",    # Corn
    "ZS":  "ZS=F",    # Soybeans
    "NG":  "NG=F",    # Natural Gas
    "SI":  "SI=F",    # Silver
    "HG":  "HG=F",    # Copper
    "PL":  "PL=F",    # Platinum
    "BZ":  "BZ=F",    # Brent Crude
}
YF_FOREX_MAP: dict[str, str] = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
    "AUDUSD": "AUDUSD=X",
    "USDCHF": "USDCHF=X",
    "USDCAD": "USDCAD=X",
    "NZDUSD": "NZDUSD=X",
}

# ── KI / API (nur relevant wenn PAPER_MODE = False) ───────────────────────────
ANTHROPIC_MODEL_FAST = "claude-sonnet-4-6"
ANTHROPIC_MODEL_DEEP = "claude-opus-4-6"
EXA_API_KEY          = "2ae8acc3-10a5-4207-97d4-fe549ddc5ae4"
THINKING_BUDGET      = 8_000

# ── ML-Modell-Version ─────────────────────────────────────────────────────────
#
#  Version  | Beschreibung                              | Status
#  ---------|-------------------------------------------|---------------------
#  rl       | PPO RL-Agent (Walk-Forward, 25% Max-Pos)  | ► PRODUKTION (aktiv)
#  v4       | Long + Regime-Filter (HMM / LightGBM)     | Fallback
#  v5       | Long + Short (Bear/Crash)                 | Experimentell
#  v5.1     | Long + Short gefiltert + Inverse ETF      | Experimentell
#
#  rl ist die aktive Produktionsversion (seit 2026-03-29):
#    - PPO Walk-Forward (3J Train, 6M Val, 1J Test)
#    - VecNormalize + Entropy Decay
#    - Max 25% pro Ticker (Konzentrationslimit)
#    - Regime-Filter bleibt als Sicherheitsnetz
#
#  Backtest-Ergebnis rl (2016-01-01 bis 2026-03-26, $10k Startkapital):
#    Gesamtrendite: +202.32%  |  End-Kapital: $30,232
#    Sharpe:           0.89   |  Max Drawdown: -18.55%
#    CAGR:           12.86%   |  6/8 Folds profitabel
#
#  Fallback v4 (bei RL-Degradation automatisch aktiviert):
#    Gesamtrendite:  +15.94%  |  End-Kapital: $11,594
#    Sharpe:           0.62   |  Max Drawdown:  -4.55%
#
#  Modell-Dateien: models/rl_agent_fold_*.zip
#  Regime-Datei:   models/regime_detector.pkl
#  Fallback:       models/signal_model_wf.pkl
#
ML_VERSION = "rl"   # Aktive Produktionsversion — Fallback: "v4"

# ── Trading-Regeln (gelten für BEIDE Modi) ────────────────────────────────────
PENNYSTOCK_THRESHOLD    = 300_000_000   # 300 Mio. $ Market Cap → Alarm
PENNYSTOCK_MIN_QTY      = 50
AUTOPILOT_LIMIT_EUR     = 150.0         # ≤ 150 € → autonome Ausführung
CONFIDENCE_THRESH       = 0.50          # Basis-Konfidenz-Schwelle
GAMECHANGER_SCORE       = 60            # Score ≥ 60 → GAMECHANGER
EUR_USD_FALLBACK        = 1.08
ATR_MULTIPLIER          = 1.5
MAX_RISK_USD_PER_TRADE  = 75.0
MAX_CONCURRENT_TRADES   = 5
MAX_CAPITAL_PCT_CLASS   = 0.20          # Max 20% des Kapitals pro Asset-Klasse
