#!/usr/bin/env python3
"""
backtest_engine.py  —  Chronologische Backtesting-Engine
=========================================================
Läuft den bestehenden Bot (4-Säulen-Modell aus local_signals.py)
Monat für Monat gegen historische Polygon.io-Daten.

Nach jedem simulierten Monat wird review_intelligence.py getriggert
um trading_rules_learned.md iterativ aufzubauen.

Nutzung:
  # Standard-Backtest (Default-Watchlist, 10 Jahre)
  python backtest_engine.py

  # Eigene Ticker
  python backtest_engine.py --tickers AAPL TSLA NVDA GME AMC

  # Ticker aus Datei (eine Zeile = ein Ticker)
  python backtest_engine.py --tickers-file watchlist.txt

  # Kürzerer Zeitraum
  python backtest_engine.py --start 2020-01-01 --end 2023-12-31

  # Startkapital
  python backtest_engine.py --capital 50000

  # Daten vorab herunterladen (einmalig, danach gecacht)
  python backtest_engine.py --prefetch-only

Umgebungsvariablen:
  POLYGON_API_KEY   Pflicht — Polygon.io API-Key
  ANTHROPIC_API_KEY Optional — nur für monatliche Opus-Reviews nötig
"""

import os
import sys
import json
import shutil
import argparse
import subprocess
import traceback
from pathlib import Path
from datetime import datetime, date, timedelta
from calendar import monthrange
from typing import Optional

import pandas as pd
import numpy as np

# Eigene Module
sys.path.insert(0, str(Path(__file__).parent))
from polygon_data import PolygonDataFetcher
from backtest_broker import BacktestBroker, ClosedTrade

# ── Konfiguration ──────────────────────────────────────────────────────────────
RESULTS_DIR           = Path("backtest_results")
TRADE_HISTORY_FILE    = Path("trade_context_history.json")
RULES_FILE            = Path("trading_rules_learned.md")
EQUITY_LOG_FILE       = RESULTS_DIR / "equity_curve.csv"
MONTHLY_LOG_FILE      = RESULTS_DIR / "monthly_returns.csv"

# Trading-Parameter (identisch mit config.py)
CONFIDENCE_THRESH     = 0.50
GAMECHANGER_SCORE     = 60
MAX_CONCURRENT_TRADES = 5
MAX_RISK_USD_PER_TRADE = 75.0
MAX_CAPITAL_PCT_CLASS  = 0.20
AUTOPILOT_LIMIT_EUR   = 150.0
EUR_USD_RATE          = 1.08   # Fester Kurs für historische Simulation
PENNYSTOCK_MIN_QTY    = 50

# Quant-Scanner-Parameter (identisch mit quant_scanner.py)
VOLUME_SPIKE_FACTOR   = 3.5
VOLUME_PERIODS        = 20
VOLATILITY_THRESHOLD  = 0.01   # 1% Tagesmove triggert Analyse

# Position-Management
MAX_HOLD_DAYS         = 20     # Maximale Haltedauer in Handelstagen
STOP_LOSS_PCT         = 0.08   # 8% Stop-Loss
TAKE_PROFIT_PCT       = 0.15   # 15% Take-Profit (oder target_price wenn näher)

# Markt-Kontext Ticker (werden immer mitgeladen)
# I:VIX erfordert Polygon Indizes-Subscription -> VIXY ETF als VIX-Proxy
# VIXY (ProShares VIX Short-Term Futures ETF) korreliert ~0.95 mit VIX
MARKET_TICKERS        = ["SPY", "QQQ", "GLD", "VIXY"]
VIX_TICKER            = "VIXY"

# Default-Watchlist: Mix aus liquiden und volatilen Titeln
DEFAULT_WATCHLIST = [
    # Large-Cap Tech (immer liquide, gute Testbasis)
    "AAPL", "MSFT", "NVDA", "AMD", "TSLA", "META", "AMZN", "GOOGL",
    # Volatile / Pennystock-nahe (Fokus des Systems)
    "AMC", "GME", "BBBY", "CLOV", "SNDL", "TLRY", "WKHS", "SPCE",
    "MULN", "NKLA", "RIDE", "GOEV", "IDAI", "MVIS",
    # Biotech (häufige Pennystock-Kandidaten)
    "SAVA", "CRTX", "AGTC", "AGIO", "AKBA",
    # ETFs für Sektor-Kontext
    "QQQ", "SPY", "IWM", "ARKK", "SOXL",
]


# ── Technische Indikatoren (1:1 aus local_signals.py übernommen) ──────────────

def _rsi(closes: list[float], period: int = 14) -> float:
    """RSI(period). Gibt 50.0 zurück bei zu wenig Daten."""
    if len(closes) < period + 1:
        return 50.0
    gains, losses = [], []
    for i in range(1, len(closes)):
        d = closes[i] - closes[i - 1]
        gains.append(max(d, 0.0))
        losses.append(max(-d, 0.0))
    ag = sum(gains[-period:]) / period
    al = sum(losses[-period:]) / period
    if al == 0:
        return 100.0
    return round(100.0 - (100.0 / (1.0 + ag / al)), 1)


def _ema(prices: list[float], period: int) -> Optional[float]:
    """EMA(period). Gibt None zurück bei zu wenig Daten."""
    if len(prices) < period:
        return None
    k   = 2.0 / (period + 1.0)
    ema = sum(prices[:period]) / period
    for p in prices[period:]:
        ema = p * k + ema * (1.0 - k)
    return ema


# ── Markt-Kontext (identisch mit quant_scanner.py Säule D) ────────────────────

def compute_market_context(
    market_bars: dict[str, pd.DataFrame],
    as_of_idx:   int,
) -> dict:
    """
    Berechnet Market-Context-Score für einen gegebenen Bar-Index.
    Identische Logik wie update_market_context() in quant_scanner.py:

      Market Score = 50 (Base)
        + 20 wenn SPY bullish (EMA20 > EMA50), -20 wenn bearish
        + 15 wenn QQQ bullish,                 -15 wenn bearish
        +  5 wenn GLD bullish
        + 10 wenn VIX < 15,  -20 wenn VIX > 25

    Returns:
        {market_score, spy_trend, qqq_trend, gld_trend, vix_level, regime}
    """
    score = 50.0
    spy_trend = qqq_trend = gld_trend = "unknown"
    vix_level = 20.0

    def _trend(ticker: str) -> str:
        df = market_bars.get(ticker)
        if df is None or len(df) <= as_of_idx or as_of_idx < 50:
            return "unknown"
        window = df["close"].iloc[max(0, as_of_idx - 60):as_of_idx + 1].tolist()
        e20 = _ema(window, 20)
        e50 = _ema(window, 50)
        if e20 and e50:
            return "bullish" if e20 > e50 else "bearish"
        return "unknown"

    spy_trend = _trend("SPY")
    qqq_trend = _trend("QQQ")
    gld_trend = _trend("GLD")

    if spy_trend == "bullish":   score += 20
    elif spy_trend == "bearish": score -= 20
    if qqq_trend == "bullish":   score += 15
    elif qqq_trend == "bearish": score -= 15
    if gld_trend == "bullish":   score += 5

    # VIX via VIXY-Proxy (ProShares VIX Short-Term Futures ETF)
    # VIXY-Preis ~3-5x kleiner als VIX-Level -> Skalierung x4 als Näherung
    vix_df = market_bars.get("VIXY")
    if vix_df is not None and len(vix_df) > as_of_idx:
        try:
            vixy_price = float(vix_df["close"].iloc[as_of_idx])
            vix_level  = vixy_price * 4.0   # VIXY -> VIX-Näherung
        except Exception:
            pass

    if vix_level < 15:   score += 10
    elif vix_level > 25: score -= 20

    score = max(0.0, min(100.0, score))
    regime = "RISK_ON" if score >= 65 else ("RISK_OFF" if score < 40 else "NEUTRAL")

    return {
        "market_score": score,
        "spy_trend":    spy_trend,
        "qqq_trend":    qqq_trend,
        "gld_trend":    gld_trend,
        "vix_level":    vix_level,
        "regime":       regime,
    }


# ── Signal-Analyse (4-Säulen, identisch mit local_signals.py) ─────────────────

def analyze_ticker(
    symbol:      str,
    sec_type:    str,
    bars:        list[float],       # Schlusskurse bis heute (inkl.)
    volumes:     list[float],       # Volumen bis heute (inkl.)
    market_ctx:  dict,
    news_score:  Optional[float] = None,  # Polygon-News-Sentiment (None = proxy)
) -> Optional[dict]:
    """
    4-Säulen-Analyse. IDENTISCHE LOGIK wie local_signals.py:local_analyze().
    Einzige Erweiterung: echter Markt-Kontext (Säule D) statt fester 50.
    Optionaler echter News-Score (Säule C) statt RSI-Proxy.

    Returns signal-dict oder None wenn kein Signal.
    """
    if len(bars) < 10 or len(volumes) < 2:
        return None

    price = bars[-1]
    if price <= 0:
        return None

    # ── Säule A: Quant-Score ──────────────────────────────────────────────────
    avg_vol   = sum(volumes[-VOLUME_PERIODS - 1:-1]) / VOLUME_PERIODS if len(volumes) > VOLUME_PERIODS else sum(volumes[:-1]) / max(len(volumes) - 1, 1)
    today_vol = volumes[-1]
    vol_ratio = today_vol / avg_vol if avg_vol > 0 else 1.0

    prev_close       = bars[-2]
    price_change_pct = (price - prev_close) / prev_close * 100.0 if prev_close else 0.0

    vol_score   = min(vol_ratio * 25.0, 100.0)
    mom_score   = min(abs(price_change_pct) * 10.0, 100.0)
    quant_score = vol_score * 0.60 + mom_score * 0.40

    # ── Säule B: Technischer Score ────────────────────────────────────────────
    rsi   = _rsi(bars)
    ema20 = _ema(bars, 20)
    ema50 = _ema(bars, 50)

    if rsi < 25:        rsi_score = 90
    elif rsi < 35:      rsi_score = 70
    elif rsi < 45:      rsi_score = 55
    elif rsi < 55:      rsi_score = 50
    elif rsi < 65:      rsi_score = 40
    elif rsi < 75:      rsi_score = 30
    else:               rsi_score = 15

    ema_score = 70.0 if (ema20 and ema50 and ema20 > ema50) else 30.0

    # 52-Wochen-Position aus verfügbaren Daten (max 252 Bars)
    window_252 = bars[-252:] if len(bars) >= 252 else bars
    hi, lo     = max(window_252), min(window_252)
    rng        = hi - lo
    pos_score  = 50.0
    if rng > 0:
        pos_in_range = (price - lo) / rng
        pos_score    = 65.0 if pos_in_range < 0.15 else (35.0 if pos_in_range > 0.85 else 50.0)

    tech_score = rsi_score * 0.45 + ema_score * 0.35 + pos_score * 0.20

    # ── Säule C: News-Score ───────────────────────────────────────────────────
    # Echter Score wenn vorhanden, sonst RSI-Proxy (identisch local_signals.py)
    if news_score is not None:
        c_score = news_score
    elif rsi < 30:
        c_score = 65.0
    elif rsi > 70:
        c_score = 35.0
    else:
        c_score = 50.0

    # ── Säule D: Markt-Kontext ────────────────────────────────────────────────
    market_score = market_ctx.get("market_score", 50.0)

    # ── Konfidenz-Berechnung (identisch local_signals.py) ─────────────────────
    a          = quant_score  / 100.0
    b          = tech_score   / 100.0
    c          = c_score      / 100.0
    d          = market_score / 100.0
    base_conf  = a * 0.40 + b * 0.30 + c * 0.30
    confidence = round(base_conf * 0.85 + d * 0.15, 4)

    # ── Trade-Richtung ────────────────────────────────────────────────────────
    if rsi < 35 or (price_change_pct > 0.5 and rsi < 65):
        action    = "BUY"
        sentiment = "bullish"
    elif rsi > 65 or (price_change_pct < -0.5 and rsi > 45):
        action    = "SELL"
        sentiment = "bearish"
    else:
        action    = "BUY"
        sentiment = "neutral"

    # ── Opportunity Score ──────────────────────────────────────────────────────
    opportunity_score = min(int(confidence * 100 + quant_score * 0.15), 100)

    # ── Mindest-Qty und Position-Größe ─────────────────────────────────────────
    if sec_type == "CRYPTO":
        rec_qty: float = 0.0001 if symbol.upper() == "BTC" else 0.001
    elif price < 5.0:
        rec_qty = float(PENNYSTOCK_MIN_QTY)
    else:
        rec_qty = float(max(1, int(MAX_RISK_USD_PER_TRADE / price)))

    position_size_eur = rec_qty * price / EUR_USD_RATE

    # ── Gamechanger Flag ──────────────────────────────────────────────────────
    gamechanger = (opportunity_score >= GAMECHANGER_SCORE and vol_ratio >= 3.0)

    # ── Stop-Loss und Take-Profit ─────────────────────────────────────────────
    atr_est      = price * 0.02
    target_price = round(price + atr_est if action == "BUY" else price - atr_est, 6)
    stop_loss    = round(price * (1 - STOP_LOSS_PCT) if action == "BUY" else price * (1 + STOP_LOSS_PCT), 6)

    ema_label = "N/A"
    if ema20 and ema50:
        ema_label = "Bullish" if ema20 > ema50 else "Bearish"

    reasoning = (
        f"[BACKTEST] RSI={rsi:.0f}  VolRatio={vol_ratio:.1f}x  "
        f"Move={price_change_pct:+.1f}%  EMA={ema_label}  "
        f"MarketScore={market_score:.0f}  Conf={confidence:.0%}"
    )

    return {
        "symbol":           symbol,
        "sec_type":         sec_type,
        "action":           action,
        "sentiment":        sentiment,
        "confidence":       confidence,
        "opportunity_score": opportunity_score,
        "quant_score":      round(quant_score, 1),
        "tech_score":       round(tech_score, 1),
        "news_score":       round(c_score, 1),
        "market_score":     round(market_score, 1),
        "vol_ratio":        round(vol_ratio, 2),
        "price_change_pct": round(price_change_pct, 2),
        "rsi":              rsi,
        "price":            price,
        "rec_qty":          rec_qty,
        "position_size_eur": round(position_size_eur, 2),
        "target_price":     target_price,
        "stop_loss":        stop_loss,
        "gamechanger":      gamechanger,
        "risk_level":       "HIGH" if quant_score > 70 else ("MEDIUM" if quant_score > 40 else "LOW"),
        "reasoning":        reasoning,
        "catalysts":        [f"Vol-Spike {vol_ratio:.1f}×"] if vol_ratio >= 2 else [],
        "market_ctx":       market_ctx,
    }


# ── Hauptklasse ────────────────────────────────────────────────────────────────

class BacktestEngine:
    """
    Chronologische Backtesting-Engine.

    Läuft den Bot Monat für Monat gegen historische Polygon-Daten.
    Verwendet EXAKT dieselbe 4-Säulen-Logik wie local_signals.py.
    """

    def __init__(
        self,
        tickers:        list[str],
        start_date:     str,         # 'YYYY-MM-DD'
        end_date:       str,         # 'YYYY-MM-DD'
        initial_capital: float = 10_000.0,
        polygon_api_key: Optional[str] = None,
        use_news:        bool   = False,   # Polygon-News für Säule C nutzen (langsamer)
        run_reviews:     bool   = True,    # review_intelligence.py nach jedem Monat
        verbose:         bool   = True,
    ):
        self.tickers         = [t.upper() for t in tickers if t.upper() not in MARKET_TICKERS]
        self.start_date      = start_date
        self.end_date        = end_date
        self.initial_capital = initial_capital
        self.use_news        = use_news
        self.run_reviews     = run_reviews
        self.verbose         = verbose

        api_key = polygon_api_key or os.getenv("POLYGON_API_KEY", "")
        self.polygon = PolygonDataFetcher(api_key)
        self.broker  = BacktestBroker(initial_capital)

        RESULTS_DIR.mkdir(exist_ok=True)

        # Laufende Statistiken
        self.equity_log:   list[dict] = []   # Tagesweise Equity-Snapshots
        self.monthly_log:  list[dict] = []   # Monats-Returns
        self.signal_log:   list[dict] = []   # Alle generierten Signale
        self.all_tickers   = list(set(self.tickers + MARKET_TICKERS + ["SPY", "QQQ", "GLD"]))

    # ── Öffentliche Methoden ───────────────────────────────────────────────────

    def prefetch_data(self) -> None:
        """Lädt alle benötigten historischen Daten herunter und cached sie."""
        print(f"\n{'='*60}")
        print(f"  DATEN-PREFETCH  {self.start_date} -> {self.end_date}")
        print(f"  {len(self.all_tickers)} Ticker")
        print(f"{'='*60}")
        self.polygon.prefetch_tickers(
            self.all_tickers, self.start_date, self.end_date, verbose=self.verbose
        )
        print("\n[OK] Alle Daten gecacht.\n")

    def run(self) -> dict:
        """
        Startet den kompletten Backtest.
        Returns: Performance-Zusammenfassung als dict.
        """
        print(f"\n{'='*60}")
        print(f"  GAMEBREAKING BACKTEST ENGINE")
        print(f"  Zeitraum:   {self.start_date} -> {self.end_date}")
        print(f"  Ticker:     {len(self.tickers)} Watchlist + Markt-Kontext")
        print(f"  Kapital:    ${self.initial_capital:,.0f}")
        print(f"  News-Modul: {'Polygon-News' if self.use_news else 'RSI-Proxy'}")
        print(f"  Reviews:    {'Monatlich via Opus' if self.run_reviews else 'Deaktiviert'}")
        print(f"{'='*60}\n")

        # ── Historische Daten laden ────────────────────────────────────────────
        print("[1/4] Lade Marktdaten von Polygon.io …")
        ticker_bars, market_bars = self._load_all_data()
        if not ticker_bars:
            print("[FEHLER] Keine Marktdaten geladen. POLYGON_API_KEY prüfen.")
            return {}

        # ── Handelstage-Index aufbauen ─────────────────────────────────────────
        print("[2/4] Baue Handelstage-Index auf …")
        trading_days = self._build_trading_days(market_bars)
        if not trading_days:
            print("[FEHLER] Keine Handelstage gefunden.")
            return {}
        print(f"       {len(trading_days)} Handelstage ({trading_days[0]} -> {trading_days[-1]})")

        # ── Monat-für-Monat Simulation ─────────────────────────────────────────
        print("[3/4] Starte chronologische Simulation …\n")
        months = self._group_by_month(trading_days)

        for month_idx, (month_label, days) in enumerate(months.items(), 1):
            self._run_month(month_label, days, ticker_bars, market_bars, trading_days)
            if month_idx % 12 == 0:
                equity = self.broker.get_equity({})
                print(f"  [Jahr {month_idx // 12}] Equity: ${equity:,.2f}  "
                      f"Trades: {len(self.broker.closed_trades)}")

        # Restliche Positionen am Ende schließen
        self._close_remaining(ticker_bars, trading_days)

        # ── Report generieren ──────────────────────────────────────────────────
        print("\n[4/4] Generiere Performance-Report …")
        from backtest_report import BacktestReporter
        reporter = BacktestReporter(
            equity_log    = self.equity_log,
            monthly_log   = self.monthly_log,
            closed_trades = self.broker.closed_trades,
            initial_capital = self.initial_capital,
            tickers       = self.tickers,
            start_date    = self.start_date,
            end_date      = self.end_date,
        )
        summary = reporter.generate()
        self._save_logs()
        return summary

    # ── Monat-Simulation ──────────────────────────────────────────────────────

    def _run_month(
        self,
        month_label:  str,
        trading_days: list[str],
        ticker_bars:  dict[str, pd.DataFrame],
        market_bars:  dict[str, pd.DataFrame],
        all_days:     list[str],
    ) -> None:
        """Verarbeitet einen Kalendermonat Tag für Tag."""
        if self.verbose:
            signals_before = len(self.signal_log)

        for day_str in trading_days:
            day_idx = all_days.index(day_str)
            self._process_day(day_str, day_idx, ticker_bars, market_bars, all_days)

        # Monats-Ende: Statistiken berechnen
        last_day = trading_days[-1]
        prices   = self._get_current_prices(ticker_bars, all_days.index(last_day))
        equity   = self.broker.get_equity(prices)
        prev_eq  = self.monthly_log[-1]["equity_end"] if self.monthly_log else self.initial_capital
        monthly_ret = (equity - prev_eq) / prev_eq * 100 if prev_eq > 0 else 0.0

        self.monthly_log.append({
            "month":           month_label,
            "equity_end":      round(equity, 2),
            "monthly_return":  round(monthly_ret, 4),
            "trades_closed":   len([t for t in self.broker.closed_trades
                                    if t.exit_date.strftime("%Y-%m") == month_label]),
            "open_positions":  self.broker.get_open_count(),
        })

        new_signals = len(self.signal_log) - (signals_before if self.verbose else 0)
        if self.verbose:
            print(f"  {month_label}  |  Equity: ${equity:>10,.2f}  "
                  f"({monthly_ret:+.2f}%)  |  Signale: {new_signals if self.verbose else '?':>3}  "
                  f"Pos: {self.broker.get_open_count()}")

        # Monatlicher Review via review_intelligence.py
        if self.run_reviews:
            new_trades = [
                t for t in self.broker.closed_trades
                if t.exit_date.strftime("%Y-%m") == month_label
            ]
            if new_trades:
                self._trigger_review(month_label, new_trades)

    def _process_day(
        self,
        day_str:     str,
        day_idx:     int,
        ticker_bars: dict[str, pd.DataFrame],
        market_bars: dict[str, pd.DataFrame],
        all_days:    list[str],
    ) -> None:
        """Verarbeitet einen einzelnen Handelstag."""
        # 1. Markt-Kontext für diesen Tag berechnen
        market_ctx = compute_market_context(market_bars, day_idx)

        # 2. Aktuelle Preise und Volumen abrufen
        prices  = self._get_current_prices(ticker_bars, day_idx)
        volumes = self._get_current_volumes(ticker_bars, day_idx)

        # 3. Stop-Loss / Take-Profit prüfen
        self.broker.check_stops_and_targets(prices, volumes, _parse_date(day_str))

        # 4. Max-Haltedauer prüfen (20 Tage)
        self.broker.close_old_positions(
            MAX_HOLD_DAYS, _parse_date(day_str), prices, volumes
        )

        # 5. Jeden Ticker analysieren
        open_count = self.broker.get_open_count()
        for symbol in self.tickers:
            if open_count >= MAX_CONCURRENT_TRADES:
                break
            if self.broker.has_position(symbol):
                continue  # Keine Doppel-Position

            df = ticker_bars.get(symbol)
            if df is None or day_idx >= len(df):
                continue

            # Mindestens 25 Bars Historik nötig
            start_idx = max(0, day_idx - 252)
            window    = df.iloc[start_idx:day_idx + 1]
            if len(window) < 25:
                continue

            bars    = window["close"].tolist()
            vols    = window["volume"].tolist()

            # Volumen-Spike oder Volatilitäts-Trigger prüfen (wie quant_scanner.py)
            if not self._has_trigger(vols, bars):
                continue

            # News-Score (optional)
            news_score = None
            if self.use_news:
                try:
                    news_score = self.polygon.get_news_sentiment_score(symbol, day_str)
                except Exception:
                    pass

            # 4-Säulen-Analyse
            signal = analyze_ticker(symbol, "STK", bars, vols, market_ctx, news_score)
            if signal is None:
                continue

            # Nur wenn über Konfidenz-Schwelle und BUY-Signal
            if signal["confidence"] < CONFIDENCE_THRESH:
                continue
            if signal["action"] != "BUY":
                continue

            # Kapital-Limit pro Asset-Klasse (20%) und Max-Risk-Check
            equity   = self.broker.get_equity(prices)
            max_pos  = equity * MAX_CAPITAL_PCT_CLASS
            pos_size = signal["rec_qty"] * signal["price"]
            qty      = signal["rec_qty"]

            # Hard-Skip: Einzelne Aktie kostet mehr als Max-Risk-Budget
            # Verhindert max(1, int(75/4000)) = 1 -> $4000 Einzelposition
            if signal["price"] > MAX_RISK_USD_PER_TRADE * 2:
                continue

            if pos_size > max_pos:
                qty = int(max_pos / signal["price"])
                if qty <= 0:
                    continue  # Kann nicht 1 Aktie im Budget halten -> überspringen

            # Order platzieren
            signal_id = f"{symbol}_{day_str}"
            self.broker.register_signal_meta(signal_id, {
                "confidence":      signal["confidence"],
                "opportunity_score": signal["opportunity_score"],
                "sentiment":       signal["sentiment"],
                "risk_level":      signal["risk_level"],
                "gamechanger":     signal["gamechanger"],
                "reasoning":       signal["reasoning"],
                "catalysts":       signal["catalysts"],
            })

            fill = self.broker.place_order(
                symbol       = symbol,
                action       = "BUY",
                qty          = qty,
                bar_close    = signal["price"],
                daily_volume = vols[-1],
                sec_type     = "STK",
                signal_id    = signal_id,
                timestamp    = _parse_date(day_str),
                target_price = signal["target_price"],
                stop_loss    = signal["stop_loss"],
            )
            if fill:
                open_count += 1
                self.signal_log.append({
                    "date":        day_str,
                    "symbol":      symbol,
                    "action":      "BUY",
                    "price":       fill.fill_price,
                    "qty":         fill.qty,
                    "confidence":  signal["confidence"],
                    "vol_ratio":   signal["vol_ratio"],
                    "gamechanger": signal["gamechanger"],
                })

        # 6. Equity-Snapshot
        equity = self.broker.get_equity(prices)
        self.equity_log.append({
            "date":       day_str,
            "equity":     round(equity, 2),
            "cash":       round(self.broker.cash, 2),
            "n_positions": self.broker.get_open_count(),
        })

    # ── Hilfsfunktionen ────────────────────────────────────────────────────────

    def _has_trigger(self, volumes: list[float], closes: list[float]) -> bool:
        """
        Prüft ob Volumen-Spike oder Volatilitäts-Trigger vorliegt.
        Identische Logik wie quant_scanner.py:check_triggers().
        """
        if len(volumes) < VOLUME_PERIODS + 1:
            return True  # Zu wenig Daten -> immer analysieren

        avg_vol   = sum(volumes[-VOLUME_PERIODS - 1:-1]) / VOLUME_PERIODS
        today_vol = volumes[-1]
        vol_ratio = today_vol / avg_vol if avg_vol > 0 else 1.0

        if vol_ratio >= VOLUME_SPIKE_FACTOR:
            return True

        if len(closes) >= 2:
            change_pct = abs(closes[-1] - closes[-2]) / closes[-2] if closes[-2] else 0
            if change_pct >= VOLATILITY_THRESHOLD:
                return True

        return False

    def _load_all_data(
        self,
    ) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
        """Lädt tägliche Bars für alle Ticker von Polygon.io."""
        ticker_bars: dict[str, pd.DataFrame] = {}
        market_bars: dict[str, pd.DataFrame] = {}

        all_to_load = list(set(self.tickers + MARKET_TICKERS + ["SPY", "QQQ", "GLD"]))
        for i, ticker in enumerate(all_to_load):
            if self.verbose and (i % 10 == 0 or len(all_to_load) <= 20):
                print(f"  Lade {ticker} ({i+1}/{len(all_to_load)}) …")
            try:
                df = self.polygon.get_daily_bars(ticker, self.start_date, self.end_date)
                if df.empty:
                    continue
                if ticker in MARKET_TICKERS or ticker in ["SPY", "QQQ", "GLD"]:
                    market_bars[ticker] = df
                else:
                    ticker_bars[ticker] = df
                    # Auch in market_bars wenn relevant
                if ticker in ["SPY", "QQQ", "GLD"]:
                    market_bars[ticker] = df
            except Exception as exc:
                if self.verbose:
                    print(f"  WARN {ticker}: {exc}")

        return ticker_bars, market_bars

    def _build_trading_days(self, market_bars: dict[str, pd.DataFrame]) -> list[str]:
        """Extrahiert Handelstage aus SPY-Bars (Proxy für US-Markt-Kalender)."""
        spy = market_bars.get("SPY")
        if spy is None or spy.empty:
            spy = market_bars.get("QQQ")
        if spy is None or spy.empty:
            return []
        days = [idx.strftime("%Y-%m-%d") for idx in spy.index]
        return [d for d in days if self.start_date <= d <= self.end_date]

    def _group_by_month(self, trading_days: list[str]) -> dict[str, list[str]]:
        """Gruppiert Handelstage nach Monat (YYYY-MM)."""
        months: dict[str, list[str]] = {}
        for day in trading_days:
            month = day[:7]   # 'YYYY-MM'
            months.setdefault(month, []).append(day)
        return months

    def _get_current_prices(
        self, ticker_bars: dict[str, pd.DataFrame], day_idx: int
    ) -> dict[str, float]:
        """Schlusskurse aller Ticker am gegebenen Tag-Index."""
        prices: dict[str, float] = {}
        for symbol, df in ticker_bars.items():
            if day_idx < len(df):
                prices[symbol] = float(df["close"].iloc[day_idx])
        return prices

    def _get_current_volumes(
        self, ticker_bars: dict[str, pd.DataFrame], day_idx: int
    ) -> dict[str, float]:
        """Tages-Volumen aller Ticker am gegebenen Tag-Index."""
        vols: dict[str, float] = {}
        for symbol, df in ticker_bars.items():
            if day_idx < len(df) and "volume" in df.columns:
                vols[symbol] = float(df["volume"].iloc[day_idx])
        return vols

    def _close_remaining(
        self,
        ticker_bars: dict[str, pd.DataFrame],
        all_days:    list[str],
    ) -> None:
        """Schließt alle offenen Positionen am letzten Handelstag."""
        if not all_days:
            return
        last_idx = len(all_days) - 1
        prices  = self._get_current_prices(ticker_bars, last_idx)
        volumes = self._get_current_volumes(ticker_bars, last_idx)
        closed  = self.broker.close_all_positions(
            prices, volumes,
            timestamp = _parse_date(all_days[-1]),
            reason    = "BACKTEST_END",
        )
        if closed and self.verbose:
            print(f"\n  [BACKTEST_END] {len(closed)} Positionen geschlossen.")

    def _trigger_review(self, month_label: str, new_trades: list[ClosedTrade]) -> None:
        """
        Schreibt abgeschlossene Trades in trade_context_history.json
        und ruft review_intelligence.py auf.
        """
        # Bestehende History laden
        history: list[dict] = []
        if TRADE_HISTORY_FILE.exists():
            try:
                history = json.loads(TRADE_HISTORY_FILE.read_text(encoding="utf-8"))
            except Exception:
                history = []

        # Neue Trades anhängen
        for trade in new_trades:
            history.append(trade.to_review_dict())

        # Atomar schreiben
        tmp = TRADE_HISTORY_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
        shutil.move(str(tmp), str(TRADE_HISTORY_FILE))

        # review_intelligence.py aufrufen
        anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
        if not anthropic_key:
            if self.verbose:
                print(f"  [REVIEW] {month_label}: ANTHROPIC_API_KEY fehlt -> übersprungen")
            return

        if self.verbose:
            print(f"  [REVIEW] {month_label}: Triggere Opus-Review für {len(new_trades)} Trades …")
        try:
            result = subprocess.run(
                [sys.executable, "review_intelligence.py"],
                capture_output=True, text=True, timeout=300,
                env={**os.environ, "ANTHROPIC_API_KEY": anthropic_key},
            )
            if result.returncode == 0 and self.verbose:
                print(f"  [REVIEW] OK — trading_rules_learned.md aktualisiert")
            elif self.verbose:
                print(f"  [REVIEW] WARN: {result.stderr[:200]}")
        except subprocess.TimeoutExpired:
            if self.verbose:
                print(f"  [REVIEW] Timeout nach 5 Min")
        except Exception as exc:
            if self.verbose:
                print(f"  [REVIEW] Fehler: {exc}")

    def _save_logs(self) -> None:
        """Speichert Equity-Curve und Monatslogs als CSV."""
        if self.equity_log:
            pd.DataFrame(self.equity_log).to_csv(EQUITY_LOG_FILE, index=False)
        if self.monthly_log:
            pd.DataFrame(self.monthly_log).to_csv(MONTHLY_LOG_FILE, index=False)
        if self.signal_log:
            pd.DataFrame(self.signal_log).to_csv(RESULTS_DIR / "signal_log.csv", index=False)
        if self.verbose:
            print(f"  Logs gespeichert in {RESULTS_DIR}/")


# ── Hilfsfunktionen ────────────────────────────────────────────────────────────

def _parse_date(date_str: str) -> datetime:
    return datetime.strptime(date_str, "%Y-%m-%d")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gamebreaking Backtesting Engine — Polygon.io historische Daten"
    )
    parser.add_argument(
        "--tickers", nargs="+", default=None,
        help="Watchlist-Ticker (z.B. --tickers AAPL TSLA GME)",
    )
    parser.add_argument(
        "--tickers-file", default=None,
        help="Textdatei mit Tickern (eine Zeile = ein Ticker)",
    )
    parser.add_argument(
        "--start", default="2015-01-01",
        help="Startdatum YYYY-MM-DD (Standard: 2015-01-01)",
    )
    parser.add_argument(
        "--end", default=datetime.now().strftime("%Y-%m-%d"),
        help="Enddatum YYYY-MM-DD (Standard: heute)",
    )
    parser.add_argument(
        "--capital", type=float, default=10_000.0,
        help="Startkapital in USD (Standard: 10000)",
    )
    parser.add_argument(
        "--use-news", action="store_true",
        help="Polygon-News für Säule C nutzen (langsamer, genauer)",
    )
    parser.add_argument(
        "--no-reviews", action="store_true",
        help="Monatliche Opus-Reviews deaktivieren",
    )
    parser.add_argument(
        "--prefetch-only", action="store_true",
        help="Nur Daten herunterladen, nicht simulieren",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Weniger Output",
    )
    args = parser.parse_args()

    # Ticker bestimmen
    tickers = DEFAULT_WATCHLIST
    if args.tickers:
        tickers = [t.upper() for t in args.tickers]
    elif args.tickers_file:
        path = Path(args.tickers_file)
        if path.exists():
            tickers = [
                line.strip().upper()
                for line in path.read_text().splitlines()
                if line.strip() and not line.startswith("#")
            ]
        else:
            print(f"[FEHLER] Datei nicht gefunden: {args.tickers_file}")
            sys.exit(1)

    engine = BacktestEngine(
        tickers         = tickers,
        start_date      = args.start,
        end_date        = args.end,
        initial_capital = args.capital,
        use_news        = args.use_news,
        run_reviews     = not args.no_reviews,
        verbose         = not args.quiet,
    )

    if args.prefetch_only:
        engine.prefetch_data()
        return

    # Daten sicherstellen (cached wenn schon vorhanden)
    engine.prefetch_data()

    # Backtest starten
    summary = engine.run()

    if summary:
        print(f"\n{'='*60}")
        print("  BACKTEST ABGESCHLOSSEN")
        print(f"{'='*60}")
        for key, val in summary.items():
            if isinstance(val, float):
                print(f"  {key:<30} {val:>10.4f}")
            else:
                print(f"  {key:<30} {str(val):>10}")
        print(f"\n  Ergebnisse: {RESULTS_DIR}/")
        print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
