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
LOGS_DIR.mkdir(exist_ok=True)

# ── Betriebskonstanten ────────────────────────────────────────────────────────
LIMIT_ORDER_TIMEOUT_S  = 30       # Sekunden bis Limit-Order -> Market-Order
HEARTBEAT_INTERVAL_S   = 60       # Verbindungscheck-Intervall
MAX_RECONNECT_TRIES    = 3        # Max. Reconnect-Versuche
RECONNECT_PAUSE_S      = 10       # Pause zwischen Reconnect-Versuchen
KILL_SWITCH_DAILY_DD   = -0.05    # -5% Tages-Drawdown -> Kill-Switch
MAX_DAILY_TRADES_WARN  = 50       # Warnung ab dieser Trade-Anzahl
DUPLICATE_ORDER_SECS   = 300      # 5min Sperre fuer gleichen Ticker
DAILY_FEATURE_LOOKBACK = 90       # Tage rueckblickend fuer Polygon-Pull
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
    # Tages-Initialisierung (9:15 ET)
    # =========================================================================

    def _morning_init(self):
        """
        Laedt Daily-Features via Polygon API und cached sie fuer den Tag.
        Wird einmal pro Tag um ~9:15 ET aufgerufen.
        """
        print("[Trader] Tages-Initialisierung ...")
        polygon_key = os.getenv("POLYGON_API_KEY", "")

        stock_tickers = [t for t in self.tickers if t in STOCK_TICKERS]

        if not _BT_OK or not polygon_key or not stock_tickers:
            print("[Trader] WARN: Polygon-Key fehlt oder backtest_ml nicht verfuegbar "
                  "-- Daily-Features deaktiviert (alle 0.0)")
            self._daily_features  = {}
            self._daily_init_done = True
            return

        end_date   = datetime.utcnow().strftime("%Y-%m-%d")
        start_date = (datetime.utcnow() -
                      timedelta(days=DAILY_FEATURE_LOOKBACK)).strftime("%Y-%m-%d")

        try:
            ticker_bars, market_bars = load_all_bars(
                stock_tickers, start_date, end_date, polygon_key, verbose=False
            )
        except Exception as e:
            print(f"[Trader] WARN: load_all_bars fehlgeschlagen: {e}")
            self._daily_init_done = True
            return

        if not ticker_bars:
            print("[Trader] WARN: Keine Bars von Polygon erhalten.")
            self._daily_init_done = True
            return

        # Regime-DF optional via gespeichertem RegimeDetector
        regime_df = None
        if _REGIME_OK:
            rd_path = Path("models/regime_detector.pkl")
            if rd_path.exists():
                try:
                    with open(rd_path, "rb") as f:
                        rd = pickle.load(f)
                    regime_df = rd.predict(market_bars, ticker_bars)
                except Exception as e:
                    print(f"[Trader] WARN: RegimeDetector fehlgeschlagen: {e}")

        try:
            feat_df = build_features(
                ticker_bars, market_bars, regime_df=regime_df, verbose=False
            )
        except Exception as e:
            print(f"[Trader] WARN: build_features fehlgeschlagen: {e}")
            self._daily_init_done = True
            return

        # Jeweils letzten Feature-Tag pro Ticker cachen
        self._daily_features = {}
        for sym in stock_tickers:
            sym_df = feat_df[feat_df["symbol"] == sym].copy()
            if sym_df.empty:
                continue
            sym_df = sym_df.sort_values("date")
            last_row = sym_df.iloc[-1]
            avail = [c for c in FEATURE_COLS if c in last_row.index]
            self._daily_features[sym] = last_row[avail]

        print(f"[Trader] Daily-Features gecacht: {len(self._daily_features)}/{len(stock_tickers)} Ticker")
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
        """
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
                    df = df.set_index("timestamp").astype(float)
                    return df
            except Exception:
                pass  # IBKR-Fehler -> still auf Fallback

        # Schritt 2: IntradayDataLoader (Alpaca/yfinance)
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
        """Liest NetLiquidation vom IBKR Account."""
        try:
            for av in self.ib.accountValues():
                if av.tag == "NetLiquidation" and av.currency == "USD":
                    return float(av.value)
        except Exception:
            pass
        return self.capital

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

        # Aktien/Futures ohne Contract: direkt abbrechen
        if contract is None and ac != "crypto":
            return

        # Crypto ohne Contract: Signal-Only-Modus markieren
        contract_available = (contract is not None)
        if ac == "crypto" and not contract_available:
            if symbol not in self._crypto_no_contract:
                print(f"  [Crypto] {symbol}: Contract nicht verfuegbar -- "
                      f"nur Signal-Monitoring (keine Orders)")
                self._crypto_no_contract.add(symbol)

        # Intraday-Bars holen (Crypto: mit Fallback, contract darf None sein)
        intraday_df = self._get_intraday_bars(symbol, contract)
        if intraday_df is None:
            return

        # 60-Feature-Vektor aufbauen
        features = self._build_feature_vector(symbol, intraday_df)
        if features is None:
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

        # Position bereits offen -> nur Trailing-Stop (in _manage_stops)
        if symbol in self._positions:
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

        # Kein IBKR-Contract fuer Crypto: Signal loggen, aber keine Order
        if not contract_available:
            print(f"  [SIGNAL] {symbol} ({sig})  conf={confidence:.2f}  "
                  f"regime={regime}  -- Signal berechnet aber Order nicht moeglich "
                  f"(Contract nicht verfuegbar)")
            self._log_trade({
                "symbol":      symbol,
                "action":      f"SIGNAL_ONLY_{sig}",
                "confidence":  confidence,
                "regime":      regime,
                "pos_pct":     pos_pct,
                "asset_class": ac,
                "note":        "Contract nicht verfuegbar -- nur Monitoring",
            })
            return

        # Aktuellen Marktpreis abfragen
        mid_price = self._get_midprice(contract)
        if mid_price is None or mid_price <= 0:
            return

        qty    = max(1, int(pos_pct * portfolio_value / mid_price))
        action = "BUY" if sig == "LONG" else "SELL"
        icon   = "LONG" if sig == "LONG" else "SHORT"

        print(f"  [{icon}] {symbol}  conf={confidence:.2f}  regime={regime}"
              f"  qty={qty}  ~{mid_price:.4f}  pos={pos_pct:.1%}")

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
            return False
        open_  = now_et.replace(hour=9,  minute=30, second=0, microsecond=0)
        close_ = now_et.replace(hour=16, minute=0,  second=0, microsecond=0)
        return open_ <= now_et < close_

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
            print(f"\n  Offene Positionen ({len(self._positions)}) bleiben bestehen:")
            for sym, pos in self._positions.items():
                print(f"    {sym:8s} {pos.side.upper():5s}  qty={pos.qty:.1f}  "
                      f"entry={pos.entry_price:.4f}  stop={pos.stop_price:.4f}")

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
