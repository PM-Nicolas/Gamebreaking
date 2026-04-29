#!/usr/bin/env python3
"""
live_intraday_trader.py  --  Gamebreaking Live/Paper Intraday Trader
=====================================================================
Verbindet sich mit IBKR TWS/Gateway und tradet basierend auf
Signalen aus IntradayWalkForwardModel (intraday_signal_model.py).

Asset-Klassen:
  Aktien   -- 9:30-16:00 ET, Overnight-Positionen erlaubt
  Crypto   -- 24/7, kein Session-Close
  Futures  -- Regular Trading Hours, Overnight erlaubt

CLI:
  python live_intraday_trader.py --port 7497 --mode paper
  python live_intraday_trader.py --port 7497 --mode paper --dry-run
  python live_intraday_trader.py --port 7497 --mode paper --no-futures
  python live_intraday_trader.py --port 7497 --tickers AAPL NVDA --mode paper

Crypto-Bars:
  IBKR reqHistoricalData (PAXOS) wird zuerst versucht.
  Fallback: IntradayDataLoader.load_crypto_bars() aus intraday_data.py
  (Alpaca Crypto API oder yfinance). Orders weiterhin ueber IBKR.
  ADA/USD und XRP/USD: Signal wird berechnet auch wenn IBKR-Contract
  nicht verfuegbar ist (nur Order-Platzierung wird dann uebersprungen).
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import signal
import sys
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ── Excel-Export ──────────────────────────────────────────────────────────────
try:
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils.dataframe import dataframe_to_rows
    _OPENPYXL_OK = True
except ImportError:
    _OPENPYXL_OK = False
    print("[Trader] WARN: openpyxl nicht installiert -> pip install openpyxl (Excel-Export deaktiviert)")

# ── yfinance für Daily-Daten (Polygon-Ersatz) ─────────────────────────────────
try:
    import yfinance as yf
    _YF_OK = True
except ImportError:
    _YF_OK = False
    print("[Trader] WARN: yfinance nicht installiert -> pip install yfinance")

warnings.filterwarnings("ignore", message="X does not have valid feature names")
warnings.filterwarnings("ignore", category=DeprecationWarning)

# ── Zeitzonen ─────────────────────────────────────────────────────────────────
try:
    import pytz
    ET  = pytz.timezone("America/New_York")
    UTC = pytz.utc
    _TZ_OK = True
except ImportError:
    _TZ_OK = False
    ET  = None
    UTC = None
    print("[Trader] WARN: pytz nicht installiert -> pip install pytz")

# ── ib_insync ─────────────────────────────────────────────────────────────────
try:
    from ib_insync import (
        IB, Contract, Stock, Future,
        MarketOrder, LimitOrder, StopOrder,
        util,
    )
    try:
        from ib_insync import Crypto as IBCrypto
    except ImportError:
        IBCrypto = None
    _IB_OK = True
except ImportError:
    _IB_OK = False
    print("[Trader] FEHLER: ib_insync nicht installiert -> pip install ib_insync")

# ── Projekt-Imports ───────────────────────────────────────────────────────────
try:
    from config import (
        PAPER_CRYPTO_PORTFOLIO_FILE,
        PAPER_CRYPTO_STARTING_CASH_USD,
        PAPER_SLIPPAGE_PCT,
    )
except ImportError:
    PAPER_CRYPTO_PORTFOLIO_FILE    = "paper_crypto_portfolio.json"
    PAPER_CRYPTO_STARTING_CASH_USD = 2_000.0
    PAPER_SLIPPAGE_PCT             = 0.001

try:
    from intraday_signal_model import (
        IntradayWalkForwardModel,
        compute_intraday_features,
        compute_position_size,
        check_risk_constraints,
        apply_trailing_stop,
        INTRADAY_FEATURE_COLS,
        ALL_FEATURE_COLS,
        STOP_LOSS_PCT,
    )
    _MODEL_OK = True
except ImportError as e:
    _MODEL_OK = False
    print(f"[Trader] FEHLER: intraday_signal_model nicht gefunden: {e}")

try:
    from analyst_ml import FEATURE_COLS, DEFAULT_SECTOR_MAP
    _ANALYST_OK = True
except ImportError:
    _ANALYST_OK = False
    FEATURE_COLS: List[str] = []
    DEFAULT_SECTOR_MAP: Dict[str, str] = {}

try:
    from backtest_ml import load_all_bars, build_features
    _BT_OK = True
except ImportError:
    _BT_OK = False

try:
    from regime_detector import RegimeDetector
    _REGIME_OK = True
except ImportError:
    _REGIME_OK = False

try:
    from intraday_data import IntradayDataLoader
    _INTRADAY_LOADER_OK = True
except ImportError:
    _INTRADAY_LOADER_OK = False

# ── Ticker-Universen ──────────────────────────────────────────────────────────
STOCK_TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMD", "TSLA",
    "AMZN", "GOOGL", "META", "XOM", "WMT", "UNH",
]

CRYPTO_TICKERS = ["BTC/USD", "ETH/USD", "SOL/USD", "ADA/USD", "XRP/USD"]

FUTURES_TICKERS = ["ES", "NQ", "GC", "CL"]

DEFAULT_UNIVERSE = STOCK_TICKERS + CRYPTO_TICKERS + FUTURES_TICKERS

# Futures-Exchange-Mapping
FUTURES_EXCHANGE: Dict[str, str] = {
    "ES": "CME",
    "NQ": "CME",
    "GC": "COMEX",
    "CL": "NYMEX",
}

# ── Verzeichnisse & Pfade ─────────────────────────────────────────────────────
LOGS_DIR    = Path("logs")
MODEL_PATH  = "models/intraday_signal_model.pkl"
EXCEL_PATH  = Path("trades_stocks.xlsx")  # Täglicher Excel-Export
LOGS_DIR.mkdir(exist_ok=True)

# ── Betriebskonstanten ────────────────────────────────────────────────────────
LIMIT_ORDER_TIMEOUT_S  = 30       # Sekunden bis Limit-Order -> Market-Order
HEARTBEAT_INTERVAL_S   = 60       # Verbindungscheck-Intervall
MAX_RECONNECT_TRIES    = 3        # Max. Reconnect-Versuche
RECONNECT_PAUSE_S      = 10       # Pause zwischen Reconnect-Versuchen
KILL_SWITCH_DAILY_DD   = -0.05    # -5% Tages-Drawdown -> Kill-Switch
MAX_DAILY_TRADES_WARN  = 50       # Warnung ab dieser Trade-Anzahl
DUPLICATE_ORDER_SECS   = 300      # 5min Sperre fuer gleichen Ticker
DAILY_FEATURE_LOOKBACK = 300      # Tage rueckblickend (mind. 200 Handelstage fuer RegimeDetector)
MIN_INTRADAY_BARS      = 26       # Mindest-Bars fuer Feature-Berechnung
CRYPTO_BAR_LOOKBACK_D  = 5        # Tage History fuer Crypto-Bars (IntradayDataLoader)
CRYPTO_BAR_TTL_S       = 900      # Cache-TTL fuer Crypto-Bars: 15 Minuten


# ── Positionsdaten-Struktur ───────────────────────────────────────────────────
@dataclass
class PositionInfo:
    symbol:        str
    side:          str            # "long" | "short"
    qty:           float
    entry_price:   float
    stop_price:    float
    highest_price: float          # Long: laufendes Maximum, Short: laufendes Minimum
    stop_order_id: Optional[int]  # IBKR Order-ID der Stop-Order
    entry_time:    datetime
    asset_class:   str            # "stock" | "crypto" | "futures"
    pct_of_port:   float          # Positionsgroesse als % des Portfolios


# ── Paper-Crypto-Portfolio ────────────────────────────────────────────────────

class PaperCryptoPortfolio:
    """
    Internes virtuelles Portfolio fuer Crypto-Trades wenn IBKR-Contract
    nicht verfuegbar ist (z.B. PAXOS im Paper-Account).

    Persistiert in paper_crypto_portfolio.json.
    Jede Methode, die den Zustand aendert, speichert sofort.
    """

    def __init__(
        self,
        starting_cash: float = PAPER_CRYPTO_STARTING_CASH_USD,
        slippage_pct:  float = PAPER_SLIPPAGE_PCT,
        file_path:     str   = PAPER_CRYPTO_PORTFOLIO_FILE,
    ):
        self.slippage_pct = slippage_pct
        self.file_path    = Path(file_path)
        self._data        = self._load()

        if not self._data.get("initialized"):
            self._data = {
                "initialized":  True,
                "cash":         starting_cash,
                "starting_cash": starting_cash,
                "positions":    {},    # symbol → posdict
                "realized_pnl": 0.0,
                "trade_log":    [],
            }
            self._save()
            print(f"[PaperCrypto] Neues Portfolio erstellt: "
                  f"${starting_cash:,.0f} Startkapital → {self.file_path}")

    # ── Persistenz ────────────────────────────────────────────────────────────

    def _load(self) -> dict:
        if self.file_path.exists():
            try:
                with open(self.file_path, encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"[PaperCrypto] WARN: Portfolio-Datei unlesbar ({e}), neu erstellen")
        return {}

    def _save(self):
        with open(self.file_path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2, default=str)

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def cash(self) -> float:
        return float(self._data["cash"])

    @property
    def positions(self) -> dict:
        return self._data["positions"]

    @property
    def realized_pnl(self) -> float:
        return float(self._data["realized_pnl"])

    def portfolio_value(self, current_prices: Dict[str, float]) -> float:
        """
        Gesamtwert = Cash + Marktwert aller offenen Positionen.
        current_prices: {symbol: preis}  (fehlende Symbole → Entry-Preis)
        """
        val = self.cash
        for sym, pos in self.positions.items():
            price = current_prices.get(sym, pos["entry_price"])
            qty   = pos["qty"]
            if pos["side"] == "long":
                val += qty * price
            else:
                # Short: reserviertes Margin + unrealisierter P&L
                val += qty * pos["entry_price"] + qty * (pos["entry_price"] - price)
        return val

    # ── Trade-Simulation ──────────────────────────────────────────────────────

    def open_position(
        self,
        symbol:      str,
        side:        str,   # "long" | "short"
        qty:         float,
        price:       float,
        stop_price:  float,
        pct_of_port: float,
    ) -> Optional[float]:
        """
        Simuliert einen Kauf/Leerverkauf mit Slippage.
        Gibt Fill-Preis zurueck oder None wenn kein Kapital.
        """
        slippage  = price * self.slippage_pct
        fill      = price + slippage if side == "long" else price - slippage
        cost      = fill * qty       # Margin/Kapitaleinsatz

        if cost > self.cash:
            print(f"  [PaperCrypto] {symbol}: nicht genug Kapital "
                  f"(benoetigt=${cost:.2f}, vorhanden=${self.cash:.2f})")
            return None

        self._data["cash"] -= cost
        self._data["positions"][symbol] = {
            "side":          side,
            "qty":           qty,
            "entry_price":   fill,
            "stop_price":    stop_price,
            "highest_price": fill,
            "entry_time":    datetime.utcnow().isoformat(),
            "pct_of_port":   pct_of_port,
        }
        self._save()
        return fill

    def close_position(
        self,
        symbol: str,
        price:  float,
        reason: str,
    ) -> float:
        """Schliesst eine Position (mit Slippage) und gibt realisierten P&L zurueck."""
        pos = self._data["positions"].get(symbol)
        if pos is None:
            return 0.0

        slippage   = price * self.slippage_pct
        fill       = price - slippage if pos["side"] == "long" else price + slippage
        qty        = pos["qty"]

        if pos["side"] == "long":
            pnl = (fill - pos["entry_price"]) * qty
            self._data["cash"] += fill * qty
        else:
            pnl = (pos["entry_price"] - fill) * qty
            # Margin zurueck + P&L
            self._data["cash"] += pos["entry_price"] * qty + pnl

        self._data["realized_pnl"] += pnl
        self._data["trade_log"].append({
            "symbol":      symbol,
            "side":        pos["side"],
            "qty":         qty,
            "entry_price": pos["entry_price"],
            "exit_price":  fill,
            "pnl":         round(pnl, 2),
            "reason":      reason,
            "closed_at":   datetime.utcnow().isoformat(),
        })
        del self._data["positions"][symbol]
        self._save()
        return pnl

    def update_stop(self, symbol: str, new_stop: float, new_highest: float):
        """Aktualisiert Trailing-Stop einer offenen Position."""
        if symbol in self._data["positions"]:
            self._data["positions"][symbol]["stop_price"]    = new_stop
            self._data["positions"][symbol]["highest_price"] = new_highest
            self._save()


# ── Hauptklasse ───────────────────────────────────────────────────────────────
class IBKRIntradayTrader:

    def __init__(
        self,
        host:        str   = "127.0.0.1",
        port:        int   = 7497,
        client_id:   int   = 10,
        model_path:  str   = MODEL_PATH,
        capital:     float = 10_000.0,
        mode:        str   = "paper",
        dry_run:     bool  = False,
        tickers:     Optional[List[str]] = None,
        use_crypto:  bool  = True,
        use_futures: bool  = True,
    ):
        # Port-Safety: Paper nur 7497, Live nur 7496
        if mode == "paper" and port != 7497:
            raise ValueError(f"Paper-Mode erfordert Port 7497, nicht {port}")
        if mode == "live" and port != 7496:
            raise ValueError(f"Live-Mode erfordert Port 7496, nicht {port}")

        self.host        = host
        self.port        = port
        self.client_id   = client_id
        self.model_path  = model_path
        self.capital     = capital
        self.mode        = mode
        self.dry_run     = dry_run

        # Ticker-Universum zusammenstellen
        if tickers is not None:
            self.tickers = list(tickers)
        else:
            self.tickers = list(STOCK_TICKERS)
            if use_crypto:
                self.tickers += CRYPTO_TICKERS
            if use_futures:
                self.tickers += FUTURES_TICKERS

        # IBKR- und Modell-Objekte
        self.ib:    Optional[IB]                        = None
        self.model: Optional[IntradayWalkForwardModel]  = None

        # Interner Zustand
        self._running:           bool                     = False
        self._positions:         Dict[str, PositionInfo]  = {}
        self._daily_features:    Dict[str, pd.Series]     = {}  # Daily-Feature-Cache
        self._last_order_time:   Dict[str, datetime]      = {}  # Duplicate-Check
        self._daily_pnl:         float                    = 0.0
        self._daily_trades:      int                      = 0
        self._start_equity:      float                    = capital
        self._daily_init_done:   bool                     = False
        self._front_month_cache:    Dict[str, Contract]      = {}  # Futures Front-Month
        self._contracts_cache:      Dict[str, Contract]      = {}  # Qualifizierte Contracts

        # Crypto-Bar-Cache (IntradayDataLoader-Fallback)
        self._crypto_bars:          Dict[str, pd.DataFrame]  = {}  # {symbol: OHLCV-DF}
        self._crypto_bars_updated:  Dict[str, datetime]      = {}  # letzter Update-Zeitpunkt
        self._intraday_loader: Optional[object] = (
            IntradayDataLoader() if _INTRADAY_LOADER_OK else None
        )
        # Set der Crypto-Symbole ohne verfuegbaren IBKR-Contract (nur Signal, keine Order)
        self._crypto_no_contract:   set = set()
        # Set der Ticker, fuer die die Feature-Debug-Zeile bereits ausgegeben wurde
        self._feature_debug_logged: set = set()

        # Internes Paper-Portfolio fuer Crypto ohne IBKR-Contract
        self._paper_crypto = PaperCryptoPortfolio()

    # =========================================================================
    # Verbindungs-Management
    # =========================================================================

    def _connect(self) -> bool:
        """Verbindet mit IBKR TWS/Gateway."""
        if not _IB_OK:
            print("[Trader] FEHLER: ib_insync nicht verfuegbar.")
            return False
        self.ib = IB()
        try:
            self.ib.connect(self.host, self.port, clientId=self.client_id)
            print(f"[Trader] Verbunden mit TWS ({self.mode.upper()}) "
                  f"auf Port {self.port}  (clientId={self.client_id})")
            return True
        except Exception as e:
            print(f"[Trader] FEHLER beim Verbinden: {e}")
            return False

    def _reconnect(self) -> bool:
        """Erneut verbinden -- bis zu 3 Versuche mit je 10s Pause."""
        for attempt in range(1, MAX_RECONNECT_TRIES + 1):
            print(f"[Trader] Reconnect-Versuch {attempt}/{MAX_RECONNECT_TRIES} ...")
            time.sleep(RECONNECT_PAUSE_S)
            try:
                if self.ib and self.ib.isConnected():
                    self.ib.disconnect()
            except Exception:
                pass
            if self._connect():
                return True
        print("[Trader] FEHLER: Alle Reconnect-Versuche fehlgeschlagen. Bot stoppt.")
        return False

    def _disconnect(self):
        """Trennt Verbindung zu TWS."""
        if self.ib and self.ib.isConnected():
            self.ib.disconnect()
            print("[Trader] Verbindung getrennt.")

    # =========================================================================
    # Modell laden
    # =========================================================================

    def _load_model(self) -> bool:
        """Laedt das gespeicherte IntradayWalkForwardModel."""
        if not _MODEL_OK:
            return False
        self.model = IntradayWalkForwardModel(verbose=False)
        ok = self.model.load(self.model_path)
        if ok:
            print(f"[Trader] Modell geladen: {self.model_path}")
        else:
            print(f"[Trader] WARN: Modell nicht gefunden ({self.model_path}).")
        return ok

    # =========================================================================
    # yfinance Daily-Bars (Polygon-Ersatz)
    # =========================================================================

    def _load_daily_bars_yfinance(
        self,
        tickers: List[str],
        start_date: str,
        end_date: str,
    ) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
        """
        Laedt Daily-Bars via yfinance (kostenlos, kein Rate-Limit).
        
        Returns:
            ticker_bars: Dict[symbol -> DataFrame(date, open, high, low, close, volume)]
            market_bars: Dict mit SPY, VIXY, HYG, LQD fuer Regime-Detektor
        """
        # Market-Symbole fuer Regime-Detektor
        market_symbols = ["SPY", "VIXY", "HYG", "LQD"]
        all_symbols = list(set(tickers + market_symbols))
        
        ticker_bars: Dict[str, pd.DataFrame] = {}
        market_bars: Dict[str, pd.DataFrame] = {}
        
        print(f"  [yfinance] Lade {len(all_symbols)} Symbole ({start_date} bis {end_date})...")
        
        for sym in all_symbols:
            try:
                df = yf.download(
                    sym,
                    start=start_date,
                    end=end_date,
                    progress=False,
                    auto_adjust=True,
                )
                
                if df.empty:
                    continue
                
                # Spalten normalisieren (yfinance gibt manchmal MultiIndex zurueck)
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                
                df = df.rename(columns={
                    "Open": "open",
                    "High": "high",
                    "Low": "low",
                    "Close": "close",
                    "Volume": "volume",
                })
                
                # Nur relevante Spalten
                df = df[["open", "high", "low", "close", "volume"]].copy()
                df.index = pd.to_datetime(df.index)
                
                # In die richtige Kategorie einsortieren
                if sym in market_symbols:
                    market_bars[sym] = df
                if sym in tickers:
                    ticker_bars[sym] = df
                    
            except Exception as e:
                print(f"  [yfinance] WARN: {sym} fehlgeschlagen: {e}")
                continue
        
        print(f"  [yfinance] Geladen: {len(ticker_bars)} Ticker, {len(market_bars)} Market-Symbole")
        return ticker_bars, market_bars

    # =========================================================================
    # Tages-Initialisierung (9:15 ET)
    # =========================================================================

    @staticmethod
    def _ibkr_to_yf(symbol: str) -> str:
        """Konvertiert IBKR-Crypto-Format zu yfinance-Format: BTC/USD -> BTC-USD."""
        return symbol.replace("/", "-")

    @staticmethod
    def _yf_to_ibkr(symbol: str) -> str:
        """Konvertiert yfinance-Crypto-Format zu IBKR-Format: BTC-USD -> BTC/USD."""
        # Nur Crypto-Symbole umwandeln (enthalten '-USD' / '-USDT')
        if symbol.endswith("-USD") or symbol.endswith("-USDT"):
            return symbol.replace("-", "/", 1)
        return symbol

    def _morning_init(self):
        """
        Laedt Daily-Features via yfinance und cached sie fuer den Tag.

        Wird beim Bot-Start SOFORT aufgerufen (unabhaengig von Uhrzeit/Wochenende)
        und danach einmal pro Tag im Pre-Market-Fenster (9:00-9:30 ET).

        Unterstuetzt Aktien UND Crypto (BTC/USD -> BTC-USD fuer yfinance).
        Futures werden uebersprungen (keine Daily-Features in build_features).
        Laedt immer den letzten verfuegbaren Handelstag, auch am Wochenende.
        """
        print("[MORNING] Tages-Initialisierung -- lade Daily-Features ...")

        # Aktien + Crypto (kein Futures — build_features unterstuetzt keine Futures-Daily)
        feature_tickers_ibkr = [t for t in self.tickers if t not in FUTURES_TICKERS]

        if not _BT_OK or not _YF_OK or not feature_tickers_ibkr:
            print("[MORNING] WARN: yfinance oder backtest_ml nicht verfuegbar "
                  "-- Daily-Features deaktiviert")
            self._daily_features  = {}
            self._daily_init_done = True
            return

        # IBKR-Format -> yfinance-Format (BTC/USD -> BTC-USD)
        yf_to_ibkr_map: Dict[str, str] = {}
        feature_tickers_yf: List[str] = []
        for sym in feature_tickers_ibkr:
            yf_sym = self._ibkr_to_yf(sym)
            yf_to_ibkr_map[yf_sym] = sym
            feature_tickers_yf.append(yf_sym)

        # Lookback-Zeitraum: Heute + Buffer damit auch am Wochenende der Freitag drin ist
        end_date   = datetime.utcnow().strftime("%Y-%m-%d")
        start_date = (datetime.utcnow() -
                      timedelta(days=DAILY_FEATURE_LOOKBACK)).strftime("%Y-%m-%d")

        print(f"[MORNING] Lade Bars fuer {len(feature_tickers_yf)} Ticker "
              f"({start_date} bis {end_date}) ...")

        # Lade Bars via yfinance
        try:
            ticker_bars_yf, market_bars = self._load_daily_bars_yfinance(
                feature_tickers_yf, start_date, end_date
            )
        except Exception as e:
            print(f"[MORNING] FEHLER: yfinance Daily-Bars fehlgeschlagen: {e}")
            self._daily_init_done = True
            return

        if not ticker_bars_yf:
            print("[MORNING] FEHLER: Keine Bars von yfinance erhalten -- "
                  "Daily-Features nicht verfuegbar.")
            self._daily_init_done = True
            return

        loaded_yf = list(ticker_bars_yf.keys())
        missing_yf = [s for s in feature_tickers_yf if s not in ticker_bars_yf]
        if missing_yf:
            print(f"[MORNING] WARN: Keine Daten fuer {missing_yf}")

        # Regime-DF optional via gespeichertem RegimeDetector
        regime_df = None
        if _REGIME_OK:
            rd_path = Path("models/regime_detector.pkl")
            if rd_path.exists():
                try:
                    rd = RegimeDetector()
                    if rd.load(str(rd_path)):
                        regime_df = rd.predict(market_bars, ticker_bars_yf)
                    else:
                        print("[MORNING] WARN: RegimeDetector .load() fehlgeschlagen")
                except Exception as e:
                    print(f"[MORNING] WARN: RegimeDetector fehlgeschlagen: {e}")

        try:
            feat_df = build_features(
                ticker_bars_yf, market_bars, regime_df=regime_df, verbose=False
            )
        except Exception as e:
            print(f"[MORNING] FEHLER: build_features fehlgeschlagen: {e}")
            self._daily_init_done = True
            return

        # Letzten Feature-Tag pro Ticker cachen; Symbol-Key = IBKR-Format
        self._daily_features = {}
        for yf_sym in loaded_yf:
            ibkr_sym = yf_to_ibkr_map.get(yf_sym, yf_sym)
            sym_df = feat_df[feat_df["symbol"] == yf_sym].copy()
            if sym_df.empty:
                continue
            sym_df = sym_df.sort_values("date")
            last_row = sym_df.iloc[-1]
            avail = [c for c in FEATURE_COLS if c in last_row.index]
            if avail:
                self._daily_features[ibkr_sym] = last_row[avail]

        n_loaded  = len(self._daily_features)
        n_total   = len(feature_tickers_ibkr)
        n_missing = n_total - n_loaded
        if n_loaded == n_total:
            print(f"[MORNING] Daily-Features geladen fuer {n_loaded}/{n_total} Ticker")
        else:
            missing_ibkr = [t for t in feature_tickers_ibkr
                            if t not in self._daily_features]
            print(f"[MORNING] Daily-Features geladen fuer {n_loaded}/{n_total} Ticker -- "
                  f"FEHLER fuer {n_missing} Ticker: {missing_ibkr}")

        self._daily_init_done = True

    # =========================================================================
    # Contract-Erstellung
    # =========================================================================

    def _asset_class(self, symbol: str) -> str:
        """Ermittelt die Asset-Klasse eines Symbols."""
        if "/" in symbol:
            return "crypto"
        if symbol in FUTURES_TICKERS:
            return "futures"
        return "stock"

    def _get_contract(self, symbol: str) -> Optional[Contract]:
        """Gibt den qualifizierten IBKR Contract zurueck (gecacht)."""
        if symbol in self._contracts_cache:
            return self._contracts_cache[symbol]

        raw = self._create_contract(symbol)
        if raw is None:
            return None

        try:
            qualified = self.ib.qualifyContracts(raw)
            if qualified:
                self._contracts_cache[symbol] = qualified[0]
                return qualified[0]
        except Exception as e:
            print(f"[Trader] WARN: Contract-Qualifikation fehlgeschlagen ({symbol}): {e}")

        return None

    def _create_contract(self, symbol: str) -> Optional[Contract]:
        """Erstellt den rohen (nicht qualifizierten) IBKR Contract."""
        if "/" in symbol:
            # Crypto: z.B. "BTC/USD" -> Crypto("BTC", "USD", "PAXOS")
            if IBCrypto is None:
                print(f"[Trader] WARN: Crypto nicht unterstuetzt in dieser ib_insync-Version")
                return None
            base = symbol.split("/")[0]
            return IBCrypto(symbol=base, currency="USD", exchange="PAXOS")

        elif symbol in FUTURES_TICKERS:
            return self._get_front_month_future(symbol)

        else:
            return Stock(symbol, "SMART", "USD")

    def _get_front_month_future(self, symbol: str) -> Optional[Contract]:
        """Ermittelt den naechsten Front-Month Futures-Kontrakt via reqContractDetails."""
        if symbol in self._front_month_cache:
            return self._front_month_cache[symbol]

        exchange = FUTURES_EXCHANGE.get(symbol, "CME")
        fut = Future(symbol, exchange=exchange)
        try:
            details = self.ib.reqContractDetails(fut)
            if not details:
                print(f"[Trader] WARN: Keine Contract-Details fuer {symbol}")
                return None
            # Naechsten Verfall waehlen
            details.sort(
                key=lambda d: d.contract.lastTradeDateOrContractMonth
            )
            front = details[0].contract
            self._front_month_cache[symbol] = front
            print(f"[Trader] Futures Front-Month {symbol}: {front.lastTradeDateOrContractMonth}")
            return front
        except Exception as e:
            print(f"[Trader] WARN: Front-Month fuer {symbol} nicht gefunden: {e}")
            return None

    # =========================================================================
    # Marktdaten
    # =========================================================================

    def _get_intraday_bars(self, symbol: str,
                            contract: Optional[Contract]) -> Optional[pd.DataFrame]:
        """
        Holt 15min-Bars fuer ein Symbol.

        Aktien/Futures: IBKR reqHistoricalData (contract muss vorhanden sein).

        Crypto:
          1. Versuch: IBKR reqHistoricalData (funktioniert im Live-Account mit PAXOS-Data)
          2. Fallback: IntradayDataLoader.load_crypto_bars() (Alpaca/yfinance)
             -> gecacht, TTL 15 Minuten
          Gibt DataFrame mit open/high/low/close/volume und DatetimeIndex zurueck.
        """
        ac = self._asset_class(symbol)

        if ac == "crypto":
            return self._get_crypto_bars(symbol, contract)

        # Aktien / Futures: contract muss vorhanden sein
        if contract is None:
            return None

        what_to_show = "TRADES"
        use_rth      = True

        try:
            bars = self.ib.reqHistoricalData(
                contract,
                endDateTime       = "",
                durationStr       = "3 D",
                barSizeSetting    = "15 mins",
                whatToShow        = what_to_show,
                useRTH            = use_rth,
                formatDate        = 1,
                keepUpToDate      = False,
            )
        except Exception as e:
            print(f"[Trader] WARN: reqHistoricalData fehlgeschlagen ({symbol}): {e}")
            return None

        if not bars or len(bars) < MIN_INTRADAY_BARS:
            if bars:
                print(f"  [Bars] {symbol}: Nur {len(bars)} Bars (min. {MIN_INTRADAY_BARS} noetig)")
            return None

        df = util.df(bars)
        df = df.rename(columns={"date": "timestamp"})
        df = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.set_index("timestamp").astype(float)
        return df

    def _get_crypto_bars(self, symbol: str,
                          contract: Optional[Contract]) -> Optional[pd.DataFrame]:
        """
        Holt Crypto-Bars mit zweistufiger Fallback-Logik:
          1. IBKR reqHistoricalData (Live-Account mit PAXOS)
          2. IntradayDataLoader (Alpaca/yfinance), TTL-gecacht 15min

        Contract darf None sein (dann wird Schritt 1 uebersprungen).
        
        WICHTIG: Im Paper-Trading hat IBKR keine PAXOS-Permissions,
        daher wird fuer ALLE Crypto-Ticker auf yfinance gefallbackt.
        """
        ibkr_df = None
        
        # Schritt 1: IBKR versuchen (nur wenn Contract vorhanden)
        if contract is not None:
            try:
                bars = self.ib.reqHistoricalData(
                    contract,
                    endDateTime    = "",
                    durationStr    = "3 D",
                    barSizeSetting = "15 mins",
                    whatToShow     = "AGGTRADES",
                    useRTH         = False,
                    formatDate     = 1,
                    keepUpToDate   = False,
                )
                if bars and len(bars) >= MIN_INTRADAY_BARS:
                    df = util.df(bars)
                    df = df.rename(columns={"date": "timestamp"})
                    df = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
                    df["timestamp"] = pd.to_datetime(df["timestamp"])
                    ibkr_df = df.set_index("timestamp").astype(float)
            except Exception:
                pass  # IBKR-Fehler -> still auf Fallback

        # Wenn IBKR erfolgreich war, nutze diese Daten
        if ibkr_df is not None and len(ibkr_df) >= MIN_INTRADAY_BARS:
            return ibkr_df

        # Schritt 2: IntradayDataLoader (Alpaca/yfinance) als Fallback
        # Greift fuer ALLE Crypto wenn IBKR keine Daten liefert (z.B. Paper-Trading)
        print(f"  [Crypto] {symbol}: IBKR keine Daten -> yfinance Fallback")
        return self._get_crypto_bars_external(symbol)

    def _get_crypto_bars_external(self, symbol: str) -> Optional[pd.DataFrame]:
        """
        Laedt Crypto-Bars via IntradayDataLoader (gecacht, TTL=15min).
        Gibt die letzten CRYPTO_BAR_LOOKBACK_D Tage als 15min-DataFrame zurueck.
        """
        if not _INTRADAY_LOADER_OK or self._intraday_loader is None:
            return None

        now = datetime.utcnow()
        last_update = self._crypto_bars_updated.get(symbol)

        # Cache gueltig?
        if (last_update is not None
                and (now - last_update).total_seconds() < CRYPTO_BAR_TTL_S
                and symbol in self._crypto_bars
                and len(self._crypto_bars[symbol]) >= MIN_INTRADAY_BARS):
            return self._crypto_bars[symbol]

        # Neu laden
        end_str   = now.strftime("%Y-%m-%d")
        start_str = (now - timedelta(days=CRYPTO_BAR_LOOKBACK_D)).strftime("%Y-%m-%d")

        try:
            result = self._intraday_loader.load_crypto_bars(
                [symbol], start_str, end_str
            )
            df = result.get(symbol)
        except Exception as e:
            print(f"  [Crypto] WARN: IntradayDataLoader fehlgeschlagen ({symbol}): {e}")
            # Alten Cache zurueckgeben wenn vorhanden
            return self._crypto_bars.get(symbol)

        if df is None or df.empty or len(df) < MIN_INTRADAY_BARS:
            print(f"  [Crypto] WARN: Keine Bars via Fallback fuer {symbol}")
            return self._crypto_bars.get(symbol)  # letzter bekannter Stand

        # Sicherstellen dass DataFrame das richtige Format hat
        df = df.copy()
        for col in ("open", "high", "low", "close", "volume"):
            if col not in df.columns:
                df[col] = 0.0
        df = df[["open", "high", "low", "close", "volume"]].astype(float)

        self._crypto_bars[symbol]         = df
        self._crypto_bars_updated[symbol] = now
        return df

    def _get_midprice(self, contract: Contract) -> Optional[float]:
        """Holt Midpoint (Bid+Ask)/2, Fallback auf Last- oder Close-Preis."""
        try:
            ticker = self.ib.reqMktData(contract, snapshot=True)
            self.ib.sleep(1.5)
            if ticker.bid and ticker.ask and ticker.bid > 0 and ticker.ask > 0:
                return (ticker.bid + ticker.ask) / 2.0
            if ticker.last and ticker.last > 0:
                return float(ticker.last)
            if ticker.close and ticker.close > 0:
                return float(ticker.close)
        except Exception as e:
            print(f"[Trader] WARN: Preisabfrage fehlgeschlagen: {e}")
        return None

    def _get_portfolio_value(self) -> float:
        """
        Liest NetLiquidation vom IBKR Account und addiert den Wert
        des internen Paper-Crypto-Portfolios (falls Positionen offen).
        """
        ibkr_value = self.capital
        try:
            for av in self.ib.accountValues():
                if av.tag == "NetLiquidation" and av.currency == "USD":
                    ibkr_value = float(av.value)
                    break
        except Exception:
            pass

        # Paper-Crypto: aktuelle Preise fuer offene Positionen holen
        if self._paper_crypto.positions:
            prices: Dict[str, float] = {}
            for sym in list(self._paper_crypto.positions):
                p = self._get_paper_crypto_price(sym)
                if p:
                    prices[sym] = p
            crypto_val = self._paper_crypto.portfolio_value(prices)
            # Nur den Ueberschuss ueber das urspruengliche Startkapital addieren
            # (Cash + unrealisierter P&L, ohne das Startkapital doppelt zu zaehlen,
            #  da IBKR das Crypto-Budget nicht kennt -- wir addieren den Gesamtwert)
            return ibkr_value + crypto_val

        return ibkr_value + self._paper_crypto.cash  # Cash ist Teil des Gesamtkapitals

    def _get_paper_crypto_price(self, symbol: str) -> Optional[float]:
        """
        Holt aktuellen Marktpreis eines Crypto-Symbols via yfinance.
        Konvertierung: 'BTC/USD' -> 'BTC-USD'
        """
        if not _YF_OK:
            return None
        yf_sym = symbol.replace("/", "-")
        try:
            hist = yf.Ticker(yf_sym).history(period="1d", interval="1m")
            if not hist.empty:
                return float(hist["Close"].iloc[-1])
        except Exception as e:
            print(f"  [PaperCrypto] Preis-Fehler {symbol}: {e}")
        return None

    def _paper_crypto_manage_stops(self, portfolio_value: float):
        """
        Prueft alle offenen Paper-Crypto-Positionen auf Trailing-Stop.
        Wird jeden 15min-Tick aufgerufen (auch ausserhalb von RTH).
        """
        if not _MODEL_OK:
            return
        for symbol in list(self._paper_crypto.positions):
            pos  = self._paper_crypto.positions.get(symbol)
            if pos is None:
                continue
            mid = self._get_paper_crypto_price(symbol)
            if mid is None or mid <= 0:
                continue

            new_highest = (
                max(pos["highest_price"], mid) if pos["side"] == "long"
                else min(pos["highest_price"], mid)
            )

            new_stop, close_now = apply_trailing_stop(
                entry_price   = pos["entry_price"],
                current_price = mid,
                stop_price    = pos["stop_price"],
                side          = pos["side"],
            )

            if abs(new_stop - pos["stop_price"]) > 0.0001:
                self._paper_crypto.update_stop(symbol, new_stop, new_highest)

            if close_now:
                ret = (
                    (mid - pos["entry_price"]) / pos["entry_price"]
                    if pos["side"] == "long"
                    else (pos["entry_price"] - mid) / pos["entry_price"]
                )
                reason = f"Trailing-Stop (ret={ret:+.1%})"
                pnl = self._paper_crypto.close_position(symbol, mid, reason)
                self._daily_pnl    += pnl
                self._daily_trades += 1
                print(f"  [CLOSE] {symbol} PAPER-CRYPTO: {reason}  "
                      f"P&L={pnl:+.2f}$")
                self._log_trade({
                    "symbol":      symbol,
                    "action":      "CLOSE",
                    "side":        pos["side"],
                    "qty":         pos["qty"],
                    "entry_price": pos["entry_price"],
                    "exit_price":  mid,
                    "pnl":         round(pnl, 2),
                    "reason":      reason,
                    "asset_class": "crypto",
                    "paper_crypto": True,
                })

    # =========================================================================
    # Feature-Vektor
    # =========================================================================

    def _build_feature_vector(self, symbol: str,
                               intraday_df: pd.DataFrame) -> Optional[pd.Series]:
        """
        Baut den 60-dim Feature-Vektor fuer model.predict_bar():
          50 Daily-Features aus Morning-Cache + 10 Intraday-Features aus Live-Bars.
        """
        if intraday_df is None or len(intraday_df) < MIN_INTRADAY_BARS:
            return None

        # 10 Intraday-Features aus Live-Bars berechnen
        try:
            idf = compute_intraday_features(intraday_df, bar_minutes=15)
        except Exception as e:
            print(f"[Trader] WARN: compute_intraday_features ({symbol}): {e}")
            return None

        if idf.empty:
            return None

        last_bar        = idf.iloc[-1]
        daily_feats     = self._daily_features.get(symbol, pd.Series(dtype=float))

        # Vollstaendigen Feature-Vektor zusammenbauen
        vec: Dict[str, float] = {}
        for col in ALL_FEATURE_COLS:
            if col in INTRADAY_FEATURE_COLS:
                vec[col] = float(last_bar.get(col, 0.0))
            else:
                raw = daily_feats.get(col, np.nan)
                # NaN durch 0.0 ersetzen (Imputer im Modell macht den Rest)
                vec[col] = float(raw) if raw == raw else 0.0

        # ── WORKAROUND: Training-/Inference-Mismatch ──────────────────────────
        # Das gespeicherte Modell wurde mit same-day-Close-Daten trainiert
        # (ret_1d, vwap_dev = heutiger Close, Lookahead-Bias).
        # Morning-Cache enthaelt nur Vortagsdaten -> Scores 0.17-0.36 statt >0.55.
        # Loesung: ret_1d und vwap_dev durch heutige Intraday-Approximationen ersetzen.
        # ENTFERNEN nach Neutraining mit: python intraday_signal_model.py --tickers ... --backtest
        session_ret = float(last_bar.get("session_return", 0.0))
        intra_vwap  = float(last_bar.get("vwap_dev_intraday", 0.0))
        if session_ret != 0.0:
            vec["ret_1d"] = session_ret      # heutiger Session-Return ≈ ret_1d aus Training
        if intra_vwap != 0.0:
            vec["vwap_dev"] = intra_vwap     # Session-VWAP-Abweichung ≈ daily vwap_dev
        # ── ENDE WORKAROUND ───────────────────────────────────────────────────

        return pd.Series(vec)

    # =========================================================================
    # Order-Platzierung
    # =========================================================================

    def _place_entry_order(
        self,
        symbol:    str,
        contract:  Contract,
        action:    str,       # "BUY" | "SELL"
        qty:       int,
        mid_price: float,
    ) -> Optional[float]:
        """
        Versucht zuerst eine Limit-Order am Midpoint (30s Timeout).
        Bei Nicht-Ausfuehrung: Limit canceln und Market-Order senden.
        Gibt Ausfuehrungspreis zurueck.
        """
        if self.dry_run:
            print(f"  [DRY-RUN] {action} {qty}x {symbol} @ ~{mid_price:.4f}")
            return mid_price

        # 1. Limit-Order
        limit_price = round(mid_price, 4)
        lmt_order   = LimitOrder(action, qty, limit_price, transmit=True)
        trade       = self.ib.placeOrder(contract, lmt_order)

        for _ in range(LIMIT_ORDER_TIMEOUT_S):
            self.ib.sleep(1)
            if trade.orderStatus.status in ("Filled", "Cancelled", "Inactive"):
                break

        if trade.orderStatus.status == "Filled":
            fill = trade.orderStatus.avgFillPrice or mid_price
            print(f"  [Order] Limit-Fill: {action} {qty}x {symbol} @ {fill:.4f}")
            return fill

        # Limit nicht ausgefuehrt -> canceln
        try:
            self.ib.cancelOrder(trade.order)
            self.ib.sleep(1)
        except Exception:
            pass

        # 2. Market-Order als Fallback
        mkt_trade = self.ib.placeOrder(contract, MarketOrder(action, qty))
        for _ in range(15):
            self.ib.sleep(1)
            if mkt_trade.orderStatus.status == "Filled":
                break

        if mkt_trade.orderStatus.status == "Filled":
            fill = mkt_trade.orderStatus.avgFillPrice or mid_price
            print(f"  [Order] Market-Fill: {action} {qty}x {symbol} @ {fill:.4f}")
            return fill

        print(f"  [Order] WARN: Order fuer {symbol} nicht ausgefuehrt")
        return None

    def _place_stop_order(
        self,
        symbol:     str,
        contract:   Contract,
        action:     str,      # "SELL" fuer Long, "BUY" fuer Short
        qty:        float,
        stop_price: float,
    ) -> Optional[int]:
        """Platziert Stop-Loss Order und gibt Order-ID zurueck."""
        if self.dry_run:
            return 0
        try:
            stop_ord = StopOrder(action, int(qty), round(stop_price, 4), transmit=True)
            trade    = self.ib.placeOrder(contract, stop_ord)
            self.ib.sleep(0.5)
            return trade.order.orderId
        except Exception as e:
            print(f"  [Stop] WARN: Stop-Order fehlgeschlagen ({symbol}): {e}")
            return None

    def _cancel_stop_order(self, order_id: Optional[int]):
        """Canceliert eine bestehende Stop-Order anhand der Order-ID."""
        if not order_id or self.dry_run:
            return
        try:
            for trade in self.ib.openTrades():
                if trade.order.orderId == order_id:
                    self.ib.cancelOrder(trade.order)
                    self.ib.sleep(0.3)
                    return
        except Exception:
            pass

    def _close_position(self, symbol: str, pos: PositionInfo, reason: str):
        """Schliesst eine Position sofort per Market-Order."""
        contract = self._get_contract(symbol)
        if contract is None:
            print(f"  [Close] WARN: Kein Contract fuer {symbol}")
            return

        action = "SELL" if pos.side == "long" else "BUY"
        print(f"  [CLOSE] {symbol}: {reason}  (Entry={pos.entry_price:.4f})")

        fill_price = pos.entry_price  # Fallback

        if not self.dry_run:
            self._cancel_stop_order(pos.stop_order_id)
            mkt_trade = self.ib.placeOrder(contract, MarketOrder(action, int(pos.qty)))
            for _ in range(20):
                self.ib.sleep(1)
                if mkt_trade.orderStatus.status == "Filled":
                    fill_price = mkt_trade.orderStatus.avgFillPrice or pos.entry_price
                    break

        pnl = (
            (fill_price - pos.entry_price) * pos.qty
            if pos.side == "long"
            else (pos.entry_price - fill_price) * pos.qty
        )

        self._daily_pnl    += pnl
        self._daily_trades += 1
        del self._positions[symbol]

        self._log_trade({
            "symbol":      symbol,
            "action":      "CLOSE",
            "side":        pos.side,
            "qty":         pos.qty,
            "entry_price": pos.entry_price,
            "exit_price":  fill_price,
            "pnl":         round(pnl, 2),
            "reason":      reason,
            "asset_class": pos.asset_class,
        })

    # =========================================================================
    # Signal-Verarbeitung (pro Ticker)
    # =========================================================================

    def _process_ticker(self, symbol: str, portfolio_value: float):
        """
        Verarbeitet einen Ticker im 15min-Tick:
        Bars laden -> Features -> Predict -> Risk-Check -> Order.

        Crypto-Sonderfall: Wenn IBKR-Contract nicht verfuegbar (z.B. ADA/USD,
        XRP/USD im Paper-Account), wird das Signal trotzdem berechnet und
        geloggt. Nur die Order-Platzierung wird uebersprungen.
        """
        ac       = self._asset_class(symbol)
        contract = self._get_contract(symbol)

        # ADA/USD und XRP/USD: IBKR Paper hat keine PAXOS-Permissions fuer diese Ticker.
        # Contract auf None erzwingen -> Paper-Crypto-Portfolio greift immer.
        if symbol in {"ADA/USD", "XRP/USD"}:
            contract = None

        # Aktien/Futures ohne Contract: direkt abbrechen
        if contract is None and ac != "crypto":
            print(f"  [DEBUG] {symbol}: Kein Contract (ac={ac})")
            return

        # Crypto ohne Contract: Paper-Crypto-Simulation
        contract_available = (contract is not None)
        if ac == "crypto" and not contract_available:
            if symbol not in self._crypto_no_contract:
                print(f"  [Crypto] {symbol}: kein IBKR-Contract "
                      f"-> Paper-Crypto-Simulation aktiv")
                self._crypto_no_contract.add(symbol)

        # Intraday-Bars holen (Crypto: mit Fallback, contract darf None sein)
        intraday_df = self._get_intraday_bars(symbol, contract)
        if intraday_df is None:
            if ac != "crypto":
                print(f"  [DEBUG] {symbol}: Keine Intraday-Bars")
            return

        # 60-Feature-Vektor aufbauen
        features = self._build_feature_vector(symbol, intraday_df)

        # Feature-Diagnose: einmalig beim ersten Tick pro Ticker
        if features is not None and symbol not in self._feature_debug_logged:
            self._feature_debug_logged.add(symbol)
            n_total    = len(features)
            n_nan      = int(features.isna().sum())
            n_nonzero  = int((features.fillna(0.0) != 0.0).sum())
            daily_ok   = symbol in self._daily_features and not self._daily_features[symbol].empty
            print(
                f"  [DEBUG] {symbol}: Features {n_total - n_nan}/{n_total}, "
                f"non-zero={n_nonzero}, NaN={n_nan}, "
                f"daily_loaded={'True' if daily_ok else 'False'}"
            )

        if features is None:
            print(f"  [SIGNAL] {symbol}: FEHLER - keine Features berechnet")
            return

        # Modell-Signal
        if self.model is None or not self.model._is_fitted:
            return

        try:
            pred = self.model.predict_bar(features)
        except Exception as e:
            print(f"[Trader] WARN: predict_bar ({symbol}): {e}")
            return

        sig        = pred["signal"]        # "LONG" | "SHORT" | "NEUTRAL"
        confidence = pred["confidence"]
        pos_pct    = pred["position_size_pct"]
        regime     = pred.get("regime", "sideways")

        # Signal-Log
        if sig == "NEUTRAL":
            if self.model.optimal_thresholds:
                _fold = max(self.model.optimal_thresholds.keys(), default=0)
                _thrs = self.model.optimal_thresholds.get(_fold, {})
                _thr  = (_thrs.get("long", 0.5) + _thrs.get("short", 0.5)) / 2
            else:
                _thr = 0.5
            print(f"  [SIGNAL] {symbol}: NEUTRAL  "
                  f"Long={pred['prob_4bar']:.2f}/{pred['prob_26bar']:.2f}/{pred['prob_78bar']:.2f}  "
                  f"Short={pred['short_prob_4bar']:.2f}/{pred['short_prob_26bar']:.2f}/{pred['short_prob_78bar']:.2f}  "
                  f"Thr={_thr:.2f}")

        # Position bereits offen (IBKR oder Paper-Crypto) -> nur Trailing-Stop
        if symbol in self._positions or symbol in self._paper_crypto.positions:
            return

        if sig == "NEUTRAL":
            return

        # Duplicate-Order-Check (5min Sperre)
        last_ord = self._last_order_time.get(symbol)
        now_utc  = datetime.utcnow()
        if last_ord and (now_utc - last_ord).total_seconds() < DUPLICATE_ORDER_SECS:
            return

        # Risk-Constraints pruefen
        pos_snapshot = {
            s: {
                "pct":    p.pct_of_port,
                "side":   p.side,
                "sector": DEFAULT_SECTOR_MAP.get(s, "XLK"),
            }
            for s, p in self._positions.items()
        }
        allowed, risk_reason = check_risk_constraints(
            symbol, sig, pos_pct, pos_snapshot, portfolio_value
        )
        if not allowed:
            print(f"  [SKIP] {symbol} ({sig}): {risk_reason}")
            return

        # Kein IBKR-Contract fuer Crypto → internes Paper-Trade simulieren
        if not contract_available:
            mid_price = self._get_paper_crypto_price(symbol)
            if mid_price is None or mid_price <= 0:
                print(f"  [PaperCrypto] {symbol}: kein Preis verfuegbar, ueberspringe")
                return

            side   = "long" if sig == "LONG" else "short"
            qty    = max(0.001, round(pos_pct * portfolio_value / mid_price, 6))
            stop_p = (
                mid_price * (1.0 - STOP_LOSS_PCT) if side == "long"
                else mid_price * (1.0 + STOP_LOSS_PCT)
            )
            icon   = "LONG" if sig == "LONG" else "SHORT"

            fill_price = self._paper_crypto.open_position(
                symbol      = symbol,
                side        = side,
                qty         = qty,
                price       = mid_price,
                stop_price  = stop_p,
                pct_of_port = pos_pct,
            )
            if fill_price is None:
                return

            _votes = pred["long_votes"] if sig == "LONG" else pred["short_votes"]
            print(f"  [SIGNAL] {symbol}: *** {icon} ***  Conf={confidence:.2f}  "
                  f"Votes={_votes}/3  -> ORDER qty={qty:.4f} @${fill_price:.4f}  (PAPER-CRYPTO)")

            self._last_order_time[symbol] = datetime.utcnow()
            self._daily_trades += 1
            self._log_trade({
                "symbol":       symbol,
                "action":       sig,
                "side":         side,
                "qty":          qty,
                "price":        fill_price,
                "stop_price":   stop_p,
                "confidence":   confidence,
                "regime":       regime,
                "pos_pct":      pos_pct,
                "asset_class":  "crypto",
                "paper_crypto": True,
                "dry_run":      self.dry_run,
            })
            return

        # Aktuellen Marktpreis abfragen
        mid_price = self._get_midprice(contract)
        if mid_price is None or mid_price <= 0:
            return

        qty    = max(1, int(pos_pct * portfolio_value / mid_price))
        action = "BUY" if sig == "LONG" else "SELL"
        icon   = "LONG" if sig == "LONG" else "SHORT"

        _votes = pred["long_votes"] if sig == "LONG" else pred["short_votes"]
        print(f"  [SIGNAL] {symbol}: *** {icon} ***  Conf={confidence:.2f}  "
              f"Votes={_votes}/3  -> ORDER qty={qty} @${mid_price:.2f}")

        # Entry-Order platzieren
        fill_price = self._place_entry_order(symbol, contract, action, qty, mid_price)
        if fill_price is None:
            return

        # Stop-Loss Level berechnen (-3%)
        side = "long" if sig == "LONG" else "short"
        if side == "long":
            stop_price  = fill_price * (1.0 - STOP_LOSS_PCT)
            stop_action = "SELL"
        else:
            stop_price  = fill_price * (1.0 + STOP_LOSS_PCT)
            stop_action = "BUY"

        stop_id = self._place_stop_order(
            symbol, contract, stop_action, qty, stop_price
        )

        # Position registrieren
        self._positions[symbol] = PositionInfo(
            symbol        = symbol,
            side          = side,
            qty           = float(qty),
            entry_price   = fill_price,
            stop_price    = stop_price,
            highest_price = fill_price,
            stop_order_id = stop_id,
            entry_time    = now_utc,
            asset_class   = self._asset_class(symbol),
            pct_of_port   = pos_pct,
        )
        self._last_order_time[symbol] = now_utc
        self._daily_trades += 1

        if self._daily_trades >= MAX_DAILY_TRADES_WARN:
            print(f"  [WARN] Tages-Trade-Limit {MAX_DAILY_TRADES_WARN} erreicht")

        self._log_trade({
            "symbol":      symbol,
            "action":      sig,
            "side":        side,
            "qty":         qty,
            "price":       fill_price,
            "stop_price":  stop_price,
            "confidence":  confidence,
            "regime":      regime,
            "pos_pct":     pos_pct,
            "asset_class": self._asset_class(symbol),
            "dry_run":     self.dry_run,
        })

    # =========================================================================
    # Stop/Trailing-Stop-Management
    # =========================================================================

    def _manage_stops(self, portfolio_value: float):
        """
        Prueft alle offenen Positionen auf Stop-Loss und Trailing-Stop.
        Wird jeden 15min-Tick VOR der Signal-Verarbeitung aufgerufen.

        Stop-Logik (Long):
          +0%   bis +1.5%: Stop bei -3% vom Einstieg
          +1.5% bis +3%:   Stop auf Break-Even
          +3%   bis +5%:   Stop auf +1.5%
          ab +5%:          Stop auf +3%
        """
        for symbol, pos in list(self._positions.items()):
            contract = self._get_contract(symbol)
            if contract is None:
                continue

            mid = self._get_midprice(contract)
            if mid is None or mid <= 0:
                continue

            # Hoeherem Preis folgen (Trailing)
            if pos.side == "long":
                pos.highest_price = max(pos.highest_price, mid)
            else:
                pos.highest_price = min(pos.highest_price, mid)

            # Neuen Stop berechnen
            new_stop, close_now = apply_trailing_stop(
                entry_price  = pos.entry_price,
                current_price= mid,
                stop_price   = pos.stop_price,
                side         = pos.side,
            )

            # Stop-Order aktualisieren wenn sich der Stop verschoben hat
            if abs(new_stop - pos.stop_price) > 0.0001 and not self.dry_run:
                self._cancel_stop_order(pos.stop_order_id)
                stop_action = "SELL" if pos.side == "long" else "BUY"
                new_id = self._place_stop_order(
                    symbol, contract, stop_action, int(pos.qty), new_stop
                )
                pos.stop_order_id = new_id
                pos.stop_price    = new_stop

            # Position schliessen wenn Stop ausgeloest
            if close_now:
                ret = ((mid - pos.entry_price) / pos.entry_price
                       if pos.side == "long"
                       else (pos.entry_price - mid) / pos.entry_price)
                self._close_position(
                    symbol, pos, reason=f"Trailing-Stop (ret={ret:+.1%})"
                )

    # =========================================================================
    # Kill-Switch
    # =========================================================================

    def _check_kill_switch(self, portfolio_value: float) -> bool:
        """Schliesst alle Positionen und stoppt den Bot bei -5% Tages-Verlust."""
        dd = (portfolio_value - self._start_equity) / max(self._start_equity, 1)
        if dd <= KILL_SWITCH_DAILY_DD:
            print(f"\n  [KILL-SWITCH] Tages-Drawdown {dd:.1%} <= {KILL_SWITCH_DAILY_DD:.0%}")
            print("  Schliesse alle Positionen ...")
            for sym in list(self._positions.keys()):
                self._close_position(self._positions[sym].symbol,
                                     self._positions[sym],
                                     reason="Kill-Switch")
            return True
        return False

    # =========================================================================
    # Zeitplanung
    # =========================================================================

    def _next_15min_boundary(self) -> datetime:
        """Berechnet den naechsten vollen 15-Minuten-Zeitpunkt (UTC)."""
        now = datetime.utcnow()
        next_min = ((now.minute // 15) + 1) * 15
        if next_min >= 60:
            return now.replace(minute=0, second=1, microsecond=0) + timedelta(hours=1)
        return now.replace(minute=next_min, second=1, microsecond=0)

    def _is_stock_session(self) -> bool:
        """True wenn US-Aktienmarkt geoeffnet (9:30-16:00 ET, Mo-Fr)."""
        if not _TZ_OK:
            return True  # ohne pytz immer traeden
        now_et = datetime.now(ET)
        if now_et.weekday() >= 5:   # Wochenende
            print(f"  [SESSION] Wochenende (weekday={now_et.weekday()})")
            return False
        open_  = now_et.replace(hour=9,  minute=30, second=0, microsecond=0)
        close_ = now_et.replace(hour=16, minute=0,  second=0, microsecond=0)
        is_open = open_ <= now_et < close_
        if not is_open:
            print(f"  [SESSION] Markt zu: now_et={now_et.strftime('%H:%M')} (9:30-16:00 ET)")
        return is_open

    def _is_premarket_window(self) -> bool:
        """True wenn 9:00-9:30 ET (Fenster fuer Tages-Initialisierung)."""
        if not _TZ_OK:
            return False
        now_et = datetime.now(ET)
        if now_et.weekday() >= 5:
            return False
        start_ = now_et.replace(hour=9, minute=0,  second=0, microsecond=0)
        open_  = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
        return start_ <= now_et < open_

    # =========================================================================
    # Haupt-Loop
    # =========================================================================

    def run(self):
        """Startet den Live-Trader. Laeuft bis Ctrl+C oder Kill-Switch."""
        if not self._connect():
            return
        self._load_model()

        self._running      = True
        self._start_equity = self._get_portfolio_value()
        last_heartbeat     = time.time()

        # Daily-Features sofort beim Start laden -- unabhaengig von Uhrzeit und Wochentag.
        # Damit ist der Bot auch bei Start um 15:00 UTC oder am Wochenende sofort einsatzbereit.
        if not self._daily_init_done:
            self._morning_init()

        print(f"\n[Trader] {self.mode.upper()}-Trading-Loop gestartet")
        print(f"  Tickers ({len(self.tickers)}): {self.tickers}")
        print(f"  Kapital:  {self._start_equity:.0f} USD")
        print(f"  Dry-Run:  {self.dry_run}")
        print(f"  Modell:   {self.model_path}")
        if self.dry_run:
            print("  [DRY-RUN] Keine echten Orders werden platziert.")
        print()

        while self._running:
            try:
                now_utc    = datetime.utcnow()
                port_value = self._get_portfolio_value()

                # Tages-Initialisierung im Pre-Market-Fenster (9:00-9:30 ET)
                if self._is_premarket_window() and not self._daily_init_done:
                    self._morning_init()

                # Tages-Reset um Mitternacht UTC
                if now_utc.hour == 0 and now_utc.minute < 15:
                    self._daily_pnl         = 0.0
                    self._daily_trades      = 0
                    self._daily_init_done   = False
                    self._front_month_cache.clear()
                    self._crypto_bars_updated.clear()  # Crypto-Bar-Cache invalidieren
                    self._start_equity      = port_value

                # Kill-Switch pruefen
                if self._check_kill_switch(port_value):
                    self._running = False
                    break

                # Trailing-Stop-Management fuer alle offenen Positionen
                if self._positions:
                    self._manage_stops(port_value)
                # Paper-Crypto Trailing-Stops (auch ausserhalb RTH, da 24/7)
                if self._paper_crypto.positions:
                    self._paper_crypto_manage_stops(port_value)

                # Status-Ausgabe
                print(f"\n[{now_utc.strftime('%H:%M UTC')}]  "
                      f"Equity={port_value:.0f}$  "
                      f"Pos={len(self._positions)}  "
                      f"Tages-P&L={self._daily_pnl:+.0f}$  "
                      f"Trades={self._daily_trades}")

                # Signale fuer jedes Asset im Universum
                for symbol in self.tickers:
                    if not self._running:
                        break
                    ac = self._asset_class(symbol)
                    # Aktien und Futures nur waehrend RTH
                    if ac in ("stock", "futures") and not self._is_stock_session():
                        continue
                    # DEBUG: Zeige welche Ticker verarbeitet werden
                    if ac == "stock":
                        print(f"  [LOOP] Verarbeite {symbol} (ac={ac})")
                    try:
                        self._process_ticker(symbol, port_value)
                    except Exception as e:
                        print(f"  [WARN] Fehler bei {symbol}: {e}")

                # Portfolio-Snapshot loggen
                self._log_portfolio(port_value)

                # Heartbeat / Reconnect
                if time.time() - last_heartbeat > HEARTBEAT_INTERVAL_S:
                    last_heartbeat = time.time()
                    if not self.ib.isConnected():
                        print("[Trader] Verbindung verloren -- Reconnect ...")
                        if not self._reconnect():
                            self._running = False
                            break

                # Auf naechsten 15min-Tick schlafen (ib.sleep verarbeitet Events)
                next_tick  = self._next_15min_boundary()
                sleep_secs = max(5.0, (next_tick - datetime.utcnow()).total_seconds())
                print(f"  Naechster Tick: {next_tick.strftime('%H:%M')} UTC "
                      f"(in {sleep_secs:.0f}s)")
                self.ib.sleep(sleep_secs)

            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"[Trader] FEHLER im Loop: {e}")
                time.sleep(5)

        self._shutdown()

    # =========================================================================
    # Graceful Shutdown
    # =========================================================================

    def _shutdown(self):
        """
        Graceful Shutdown:
        - Alle offenen Orders canceln
        - Letzten Portfolio-Snapshot speichern
        - Offene Positionen anzeigen (NICHT automatisch schliessen)
        - Tages-Summary schreiben
        """
        print("\n[Trader] Shutdown wird durchgefuehrt ...")

        # Offene Orders canceln
        if self.ib and self.ib.isConnected():
            try:
                open_orders = self.ib.openOrders()
                for order in open_orders:
                    self.ib.cancelOrder(order)
                if open_orders:
                    self.ib.sleep(1)
                    print(f"  {len(open_orders)} offene Orders gecancelt.")
            except Exception:
                pass

        # Letzter Portfolio-Snapshot
        try:
            pv = self._get_portfolio_value()
            self._log_portfolio(pv)
        except Exception:
            pass

        # Offene Positionen anzeigen (bleiben bestehen -- Stop schutzt)
        if self._positions:
            print(f"\n  Offene IBKR-Positionen ({len(self._positions)}) bleiben bestehen:")
            for sym, pos in self._positions.items():
                print(f"    {sym:8s} {pos.side.upper():5s}  qty={pos.qty:.1f}  "
                      f"entry={pos.entry_price:.4f}  stop={pos.stop_price:.4f}")

        # Paper-Crypto: offene Positionen + realisierter P&L
        if self._paper_crypto.positions:
            print(f"\n  Offene PAPER-CRYPTO-Positionen "
                  f"({len(self._paper_crypto.positions)}) bleiben bestehen:")
            for sym, pos in self._paper_crypto.positions.items():
                cur = self._get_paper_crypto_price(sym) or pos["entry_price"]
                unreal = (
                    (cur - pos["entry_price"]) * pos["qty"]
                    if pos["side"] == "long"
                    else (pos["entry_price"] - cur) * pos["qty"]
                )
                print(f"    {sym:10s} {pos['side'].upper():5s}  qty={pos['qty']:.4f}  "
                      f"entry={pos['entry_price']:.4f}  cur={cur:.4f}  "
                      f"unreal={unreal:+.2f}$")
        print(f"\n  [PaperCrypto] Realisierter P&L gesamt: "
              f"{self._paper_crypto.realized_pnl:+.2f}$  "
              f"Cash: ${self._paper_crypto.cash:,.2f}")

        # Excel-Export (trades_stocks.xlsx)
        self._export_to_excel()

        self._log_daily_summary()
        self._disconnect()
        print("[Trader] Shutdown abgeschlossen.")

    # =========================================================================
    # Logging
    # =========================================================================

    def _log_trade(self, record: dict):
        """Schreibt Trade-Event in logs/live_trades.json."""
        record.setdefault("timestamp", datetime.utcnow().isoformat())
        record["mode"] = self.mode

        log_file = LOGS_DIR / "live_trades.json"
        entries: List[dict] = []
        if log_file.exists():
            try:
                with open(log_file, encoding="utf-8") as f:
                    entries = json.load(f)
            except Exception:
                pass
        entries.append(record)
        with open(log_file, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2, default=str)

    def _log_portfolio(self, portfolio_value: float):
        """Alle 15min Portfolio-Snapshot in logs/portfolio_log.json."""
        snap = {
            "timestamp":     datetime.utcnow().isoformat(),
            "equity":        portfolio_value,
            "daily_pnl":     self._daily_pnl,
            "daily_trades":  self._daily_trades,
            "drawdown":      (portfolio_value - self._start_equity)
                             / max(self._start_equity, 1),
            "open_positions": len(self._positions),
            "positions": {
                sym: {
                    "side":        p.side,
                    "qty":         p.qty,
                    "entry_price": p.entry_price,
                    "stop_price":  p.stop_price,
                    "asset_class": p.asset_class,
                }
                for sym, p in self._positions.items()
            },
        }
        log_file = LOGS_DIR / "portfolio_log.json"
        entries: List[dict] = []
        if log_file.exists():
            try:
                with open(log_file, encoding="utf-8") as f:
                    entries = json.load(f)
            except Exception:
                pass
        # Max. 500 Snapshots vorhalten
        entries.append(snap)
        entries = entries[-500:]
        with open(log_file, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2, default=str)

    def _export_to_excel(self):
        """
        Exportiert Tages-Trades in trades_stocks.xlsx mit 4 Sheets:
        - Trades {DATUM}: Alle Trade-Einträge
        - Performance {DATUM}: Trade-Statistiken
        - KPIs {DATUM}: Rendite-Kennzahlen
        - Equity {DATUM}: Equity-Kurve mit Drawdown
        """
        if not _OPENPYXL_OK:
            print("[Trader] Excel-Export übersprungen (openpyxl nicht installiert)")
            return

        today_str = datetime.utcnow().strftime("%Y-%m-%d")
        
        # Lade heutige Trades aus live_trades.json
        trades_file = LOGS_DIR / "live_trades.json"
        if not trades_file.exists():
            print("[Trader] Keine Trades zum Exportieren gefunden")
            return

        try:
            with open(trades_file, encoding="utf-8") as f:
                all_trades = json.load(f)
        except Exception as e:
            print(f"[Trader] Fehler beim Laden der Trades: {e}")
            return

        # Filtere nur heutige Trades (Entry-Trades: LONG/SHORT)
        today_trades = [
            t for t in all_trades
            if t.get("timestamp", "").startswith(today_str)
            and t.get("action") in ("LONG", "SHORT")
        ]

        if not today_trades:
            print(f"[Trader] Keine Trades für {today_str} zum Exportieren")
            return

        # Lade Portfolio-Snapshots für Equity-Kurve
        portfolio_file = LOGS_DIR / "portfolio_log.json"
        portfolio_snaps = []
        if portfolio_file.exists():
            try:
                with open(portfolio_file, encoding="utf-8") as f:
                    all_snaps = json.load(f)
                portfolio_snaps = [
                    s for s in all_snaps
                    if s.get("timestamp", "").startswith(today_str)
                ]
            except Exception:
                pass

        # Workbook erstellen oder laden
        if EXCEL_PATH.exists():
            try:
                wb = load_workbook(EXCEL_PATH)
            except Exception:
                wb = Workbook()
                wb.remove(wb.active)
        else:
            wb = Workbook()
            wb.remove(wb.active)

        # Sheet-Namen
        trades_sheet_name = f"Trades {today_str}"
        perf_sheet_name   = f"Performance {today_str}"
        kpis_sheet_name   = f"KPIs {today_str}"
        equity_sheet_name = f"Equity {today_str}"

        # Alte Sheets für heute entfernen (falls vorhanden)
        for name in [trades_sheet_name, perf_sheet_name, kpis_sheet_name, equity_sheet_name]:
            if name in wb.sheetnames:
                del wb[name]

        # ═══════════════════════════════════════════════════════════════════════
        # Sheet 1: Trades
        # ═══════════════════════════════════════════════════════════════════════
        ws_trades = wb.create_sheet(trades_sheet_name)
        
        # Header
        headers = [
            "Zeit", "Symbol", "Typ", "Aktion", "Qty", "Einstiegspreis ($)",
            "Est. Stop-Loss ($)", "Take-Profit ($)", "P&L ($)", "P&L %",
            "News-Conf.", "Score", "Risiko", "Sentiment", "Gamechanger",
            "OrderID", "Begründung (KI)"
        ]
        ws_trades.append(headers)

        # Header-Styling
        header_font = Font(bold=True)
        header_fill = PatternFill("solid", fgColor="DAEEF3")
        for col, cell in enumerate(ws_trades[1], 1):
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center")

        # Trades einfügen
        for t in today_trades:
            timestamp = t.get("timestamp", "")
            zeit = timestamp.split("T")[1][:8] if "T" in timestamp else timestamp
            symbol = t.get("symbol", "")
            
            # Asset-Typ bestimmen
            if "/" in symbol:
                typ = "CRYPTO"
            elif symbol in FUTURES_TICKERS:
                typ = "FUT"
            else:
                typ = "STK"
            
            aktion = "BUY" if t.get("action") == "LONG" else "SELL"
            qty = t.get("qty", 0)
            entry_price = t.get("price", 0)
            stop_price = t.get("stop_price", 0)
            
            # Take-Profit schätzen (2% über Entry für Long, 2% unter für Short)
            if t.get("action") == "LONG":
                take_profit = entry_price * 1.02
            else:
                take_profit = entry_price * 0.98
            
            # P&L (bei Entry noch 0)
            pnl = t.get("pnl", 0)
            pnl_pct = 0
            
            # Confidence → News-Conf. und Score
            confidence = t.get("confidence", 0.5)
            news_conf = round(confidence, 4)
            score = int(confidence * 100)
            
            # Risiko aus pos_pct ableiten
            pos_pct = t.get("pos_pct", 0.05)
            if pos_pct >= 0.15:
                risiko = "HIGH"
            elif pos_pct >= 0.08:
                risiko = "MEDIUM"
            else:
                risiko = "LOW"
            
            # Sentiment aus Regime
            regime = t.get("regime", "unknown")
            if regime in ("Bull", "bull"):
                sentiment = "bullish"
            elif regime in ("Bear", "bear", "Crash", "crash"):
                sentiment = "bearish"
            else:
                sentiment = "neutral"
            
            # Gamechanger (nicht mehr verwendet)
            gamechanger = "–"
            
            # OrderID
            order_id = f"PAPER-{int(datetime.utcnow().timestamp() * 1000)}"
            
            # Begründung
            begruendung = (
                f"[LGBM] Conf={confidence:.0%}  Regime={regime}  "
                f"PosSize={pos_pct:.1%}"
            )
            
            row = [
                zeit, symbol, typ, aktion, qty, round(entry_price, 6),
                round(stop_price, 4), round(take_profit, 6), pnl, pnl_pct,
                news_conf, score, risiko, sentiment, gamechanger,
                order_id, begruendung
            ]
            ws_trades.append(row)

        # Spaltenbreiten anpassen
        col_widths = [10, 8, 6, 7, 5, 18, 18, 15, 10, 8, 11, 7, 8, 10, 12, 22, 50]
        for i, width in enumerate(col_widths, 1):
            ws_trades.column_dimensions[chr(64 + i) if i <= 26 else f"A{chr(64 + i - 26)}"].width = width

        # ═══════════════════════════════════════════════════════════════════════
        # Sheet 2: Performance
        # ═══════════════════════════════════════════════════════════════════════
        ws_perf = wb.create_sheet(perf_sheet_name)
        
        # Statistiken berechnen
        n_trades = len(today_trades)
        pnls = [t.get("pnl", 0) for t in today_trades]
        winners = [p for p in pnls if p > 0]
        losers = [p for p in pnls if p < 0]
        scratches = [p for p in pnls if p == 0]
        
        n_winners = len(winners)
        n_losers = len(losers)
        n_scratch = len(scratches)
        win_rate = n_winners / n_trades if n_trades > 0 else 0
        loss_rate = n_losers / n_trades if n_trades > 0 else 0
        
        avg_winner = sum(winners) / n_winners if n_winners > 0 else 0
        avg_loser = sum(losers) / n_losers if n_losers > 0 else 0
        avg_trade = sum(pnls) / n_trades if n_trades > 0 else 0
        
        gross_profit = sum(winners)
        gross_loss = abs(sum(losers))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0
        
        max_winner = max(winners) if winners else 0
        max_loser = min(losers) if losers else 0
        
        expected_value = (win_rate * avg_winner) + (loss_rate * avg_loser)
        total_pnl = sum(pnls)

        # BUY vs SELL Stats
        buy_trades = [t for t in today_trades if t.get("action") == "LONG"]
        sell_trades = [t for t in today_trades if t.get("action") == "SHORT"]
        buy_pnls = [t.get("pnl", 0) for t in buy_trades]
        sell_pnls = [t.get("pnl", 0) for t in sell_trades]
        buy_winners = len([p for p in buy_pnls if p > 0])
        sell_winners = len([p for p in sell_pnls if p > 0])
        buy_winrate = buy_winners / len(buy_trades) * 100 if buy_trades else 0
        sell_winrate = sell_winners / len(sell_trades) * 100 if sell_trades else 0

        # Performance Sheet aufbauen
        perf_data = [
            ["Performance-Analyse — Stocks & Crypto", None, None, None, None, None],
            [None, None, None, None, None, None],
            ["── Trade-Statistik", None, None, None, None, None],
            ["Gesamt Trades", n_trades, None, None, None, None],
            ["Gewinner", n_winners, None, None, None, None],
            ["Verlierer", n_losers, None, None, None, None],
            ["Scratch (0$)", n_scratch, None, None, None, None],
            ["Win-Rate", round(win_rate, 2), None, None, None, None],
            ["Loss-Rate", round(loss_rate, 2), None, None, None, None],
            ["Profit-Factor", round(profit_factor, 2), None, None, None, None],
            ["Avg. Gewinner ($)", round(avg_winner, 2), None, None, None, None],
            ["Avg. Verlierer ($)", round(avg_loser, 2), None, None, None, None],
            ["Avg. Trade ($)", round(avg_trade, 2), None, None, None, None],
            ["Größter Gewinner ($)", round(max_winner, 2), None, None, None, None],
            ["Größter Verlierer ($)", round(max_loser, 2), None, None, None, None],
            ["Erwartungswert ($)", round(expected_value, 2), None, None, None, None],
            ["Total P&L ($)", round(total_pnl, 2), None, None, None, None],
            [None, None, None, None, None, None],
            [None, None, None, None, None, None],
            ["── BUY vs SELL", None, None, None, None, None],
            ["Kennzahl", "BUY", "SELL", None, None, None],
            ["Trades", len(buy_trades), len(sell_trades), None, None, None],
            ["Win-Rate (%)", round(buy_winrate, 1), round(sell_winrate, 1), None, None, None],
            ["Total P&L ($)", round(sum(buy_pnls), 2), round(sum(sell_pnls), 2), None, None, None],
            [None, None, None, None, None, None],
            [None, None, None, None, None, None],
            ["── Top-5 Trades (P&L)", None, None, None, None, None],
            ["#", "Symbol", "Aktion", "P&L ($)", "News-Conf.", "Score"],
        ]
        
        # Top 5 Trades
        sorted_trades = sorted(today_trades, key=lambda x: x.get("pnl", 0), reverse=True)[:5]
        for i, t in enumerate(sorted_trades, 1):
            conf = t.get("confidence", 0.5)
            perf_data.append([
                i,
                t.get("symbol", ""),
                "BUY" if t.get("action") == "LONG" else "SELL",
                round(t.get("pnl", 0), 2),
                round(conf, 2),
                int(conf * 100)
            ])
        
        perf_data.append([None, None, None, None, None, None])
        perf_data.append([None, None, None, None, None, None])
        perf_data.append(["Trade #", "P&L ($)", None, None, None, None])
        
        for i, t in enumerate(today_trades, 1):
            perf_data.append([i, round(t.get("pnl", 0), 2), None, None, None, None])

        for row in perf_data:
            ws_perf.append(row)

        # Header-Styling
        ws_perf["A1"].font = Font(bold=True, size=14)
        ws_perf["A3"].font = Font(bold=True)
        ws_perf["A20"].font = Font(bold=True)
        ws_perf["A27"].font = Font(bold=True)

        # ═══════════════════════════════════════════════════════════════════════
        # Sheet 3: KPIs
        # ═══════════════════════════════════════════════════════════════════════
        ws_kpis = wb.create_sheet(kpis_sheet_name)
        
        # Equity-Werte
        equity_start = self.capital
        equity_end = self._get_portfolio_value() if self.ib and self.ib.isConnected() else self.capital + total_pnl
        
        # Max Drawdown aus Portfolio-Snapshots
        if portfolio_snaps:
            equities = [s.get("equity", equity_start) for s in portfolio_snaps]
            peak = equity_start
            max_dd = 0
            for eq in equities:
                if eq > peak:
                    peak = eq
                dd = peak - eq
                if dd > max_dd:
                    max_dd = dd
        else:
            max_dd = max(0, equity_start - equity_end)
        
        mdd_pct = (max_dd / equity_start * 100) if equity_start > 0 else 0
        
        # Sharpe Ratio (vereinfacht)
        if len(pnls) > 1 and np.std(pnls) > 0:
            sharpe = (np.mean(pnls) / np.std(pnls)) * np.sqrt(252)
        else:
            sharpe = 0
        
        if sharpe >= 2.0:
            sharpe_bewertung = "Exzellent (>2.0)"
        elif sharpe >= 1.0:
            sharpe_bewertung = "Gut (1.0-2.0)"
        else:
            sharpe_bewertung = "Moderat (0-1.0)"

        kpis_data = [
            ["Stocks & Crypto KPIs", None],
            ["── Rendite ──────────────────────", None],
            ["Total P&L (USD)", round(total_pnl, 2)],
            ["Avg. Trade P&L (USD)", round(avg_trade, 2)],
            ["Erwartungswert / Trade (USD)", round(expected_value, 2)],
            ["Equity Start (USD)", equity_start],
            ["Equity Ende (USD)", round(equity_end, 2)],
            [None, None],
            ["── Risiko ───────────────────────", None],
            ["Max Drawdown – MDD (USD)", round(max_dd, 2)],
            ["MDD als % Equity-Start", round(mdd_pct, 2)],
            [None, None],
            ["── Sharpe Ratio (ann., rf=0%) ───", None],
            ["Sharpe Ratio", round(sharpe, 2)],
            ["Bewertung", sharpe_bewertung],
            ["Berechnungsbasis", "mean(PnL) / std(PnL) × √252"],
            ["Risikofreie Rate", "0% (konservativ)"],
            [None, None],
            ["── Trefferquote ─────────────────", None],
            ["Gesamt Trades", n_trades],
            ["Gewinner", n_winners],
            ["Verlierer", n_losers],
            ["Win-Rate (%)", round(win_rate * 100, 1)],
            ["Profit-Factor", round(profit_factor, 2)],
            ["Avg. Gewinner (USD)", round(avg_winner, 2)],
            ["Avg. Verlierer (USD)", round(avg_loser, 2)],
            ["Größter Gewinner (USD)", round(max_winner, 2)],
            ["Größter Verlierer (USD)", round(max_loser, 2)],
        ]

        for row in kpis_data:
            ws_kpis.append(row)

        ws_kpis["A1"].font = Font(bold=True, size=14)
        ws_kpis.column_dimensions["A"].width = 35
        ws_kpis.column_dimensions["B"].width = 25

        # ═══════════════════════════════════════════════════════════════════════
        # Sheet 4: Equity
        # ═══════════════════════════════════════════════════════════════════════
        ws_equity = wb.create_sheet(equity_sheet_name)
        
        equity_headers = ["Zeit", "Equity (USD)", "Kum. P&L (USD)", "Drawdown (USD)"]
        ws_equity.append(equity_headers)
        
        for cell in ws_equity[1]:
            cell.font = Font(bold=True)
            cell.fill = PatternFill("solid", fgColor="DAEEF3")

        # Equity-Kurve aus Portfolio-Snapshots oder Trades
        if portfolio_snaps:
            peak = equity_start
            for snap in portfolio_snaps:
                ts = snap.get("timestamp", "")
                zeit = ts.split("T")[1][:8] if "T" in ts else ts
                equity = snap.get("equity", equity_start)
                kum_pnl = equity - equity_start
                if equity > peak:
                    peak = equity
                drawdown = peak - equity
                ws_equity.append([zeit, round(equity, 2), round(kum_pnl, 2), round(drawdown, 2)])
        else:
            # Fallback: Aus Trades ableiten
            running_equity = equity_start
            peak = equity_start
            for t in today_trades:
                ts = t.get("timestamp", "")
                zeit = ts.split("T")[1][:8] if "T" in ts else ts
                pnl = t.get("pnl", 0)
                running_equity += pnl
                if running_equity > peak:
                    peak = running_equity
                kum_pnl = running_equity - equity_start
                drawdown = peak - running_equity
                ws_equity.append([zeit, round(running_equity, 2), round(kum_pnl, 2), round(drawdown, 2)])

        for col in ["A", "B", "C", "D"]:
            ws_equity.column_dimensions[col].width = 18

        # ═══════════════════════════════════════════════════════════════════════
        # Speichern
        # ═══════════════════════════════════════════════════════════════════════
        try:
            wb.save(EXCEL_PATH)
            print(f"[Trader] Excel-Export: {EXCEL_PATH} ({n_trades} Trades)")
        except Exception as e:
            print(f"[Trader] Excel-Export fehlgeschlagen: {e}")

    def _log_daily_summary(self):
        """Tages-Zusammenfassung in logs/daily_summary.json schreiben."""
        summary = {
            "date":          datetime.utcnow().date().isoformat(),
            "mode":          self.mode,
            "daily_pnl":     round(self._daily_pnl, 2),
            "daily_trades":  self._daily_trades,
            "tickers":       self.tickers,
            "dry_run":       self.dry_run,
        }
        log_file = LOGS_DIR / "daily_summary.json"
        entries: List[dict] = []
        if log_file.exists():
            try:
                with open(log_file, encoding="utf-8") as f:
                    entries = json.load(f)
            except Exception:
                pass
        entries.append(summary)
        with open(log_file, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2, default=str)

        print(f"\n  [DAILY SUMMARY]  P&L={self._daily_pnl:+.2f}$  "
              f"Trades={self._daily_trades}  Datum={summary['date']}")


# ── Signal-Handler fuer Ctrl+C / SIGTERM ──────────────────────────────────────

_trader_instance: Optional[IBKRIntradayTrader] = None

def _signal_handler(sig, frame):
    print("\n[Trader] Shutdown-Signal empfangen (SIGINT/SIGTERM) ...")
    if _trader_instance is not None:
        _trader_instance._running = False


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    global _trader_instance

    parser = argparse.ArgumentParser(
        description="Gamebreaking Intraday Live Trader (LightGBM)",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
Beispiele:
  # Paper Trading (Standard):
  python live_intraday_trader.py --port 7497 --mode paper

  # Dry-Run (Signale berechnen, keine Orders):
  python live_intraday_trader.py --port 7497 --mode paper --dry-run

  # Nur Aktien (kein Crypto/Futures):
  python live_intraday_trader.py --port 7497 --mode paper --no-crypto --no-futures

  # Custom Ticker:
  python live_intraday_trader.py --port 7497 --tickers AAPL NVDA TSLA --mode paper

  # Live Trading (Port 7496):
  python live_intraday_trader.py --port 7496 --mode live --no-crypto --no-futures
""",
    )
    parser.add_argument(
        "--port", type=int, default=7497,
        help="TWS-Port (7497=Paper, 7496=Live) [default: 7497]",
    )
    parser.add_argument(
        "--tickers", nargs="*", default=None,
        help="Custom Ticker-Liste (default: volles 20-Asset-Universum)",
    )
    parser.add_argument(
        "--capital", type=float, default=10_000.0,
        help="Startkapital in USD [default: 10000]",
    )
    parser.add_argument(
        "--mode", choices=["paper", "live"], default="paper",
        help="Trading-Modus [default: paper]",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Nur Signale berechnen, KEINE Orders platzieren",
    )
    parser.add_argument(
        "--no-crypto", action="store_true",
        help="Crypto-Ticker ausschliessen",
    )
    parser.add_argument(
        "--no-futures", action="store_true",
        help="Futures-Ticker ausschliessen",
    )
    parser.add_argument(
        "--model", default=MODEL_PATH,
        help=f"Pfad zum gespeicherten Modell [default: {MODEL_PATH}]",
    )
    parser.add_argument(
        "--client-id", type=int, default=10,
        help="IBKR Client-ID (MCP belegt 1) [default: 10]",
    )
    args = parser.parse_args()

    # Konsistenzpruefungen
    if args.mode == "live" and args.port == 7497:
        print("[Trader] FEHLER: Live-Mode erfordert Port 7496, nicht 7497.")
        sys.exit(1)
    if args.mode == "paper" and args.port == 7496:
        print("[Trader] FEHLER: Paper-Mode erfordert Port 7497, nicht 7496.")
        sys.exit(1)
    if not _IB_OK:
        print("[Trader] FEHLER: ib_insync nicht installiert -> pip install ib_insync")
        sys.exit(1)

    _trader_instance = IBKRIntradayTrader(
        host        = "127.0.0.1",
        port        = args.port,
        client_id   = args.client_id,
        model_path  = args.model,
        capital     = args.capital,
        mode        = args.mode,
        dry_run     = args.dry_run,
        tickers     = args.tickers,
        use_crypto  = not args.no_crypto,
        use_futures = not args.no_futures,
    )

    signal.signal(signal.SIGINT,  _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    _trader_instance.run()


if __name__ == "__main__":
    main()
