#!/usr/bin/env python3
"""
backtest_ml.py  --  ML-Backtest Engine (Phase 2)
=================================================
Laeuft WalkForwardModel + MLRiskManager gegen dieselben historischen Daten
wie backtest_engine.py (gleiche Periode, gleiche Ticker, gleiche Kosten).

Ablauf:
  1. Feature Engineering via FeatureEngineer (analyst_ml.py)
  2. Walk-Forward ML Training via WalkForwardModel (signal_model.py)
  3. Tagesweise Simulation mit ML-Signalen + ATR-Stops (risk_ml.py)
  4. Gleicher Broker (backtest_broker.py) fuer identische Kosten
  5. Vergleichs-Report: ML vs. Rule-Based Side-by-Side

Ergebnisse:
  backtest_results/ml_report.json
  backtest_results/ml_report.txt
  backtest_results/ml_equity_curve.png    (mit Rule-Based-Kurve wenn vorhanden)
  backtest_results/ml_trades.csv

Nutzung:
  python backtest_ml.py
  python backtest_ml.py --tickers AAPL TSLA NVDA
  python backtest_ml.py --start 2023-01-01 --end 2024-12-31
  python backtest_ml.py --capital 10000
  python backtest_ml.py --prefetch-only
"""

import os
import sys
import json
from dotenv import load_dotenv
load_dotenv()
import argparse
import traceback
from pathlib import Path
from datetime import datetime, date, timedelta
from typing import Optional

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from polygon_data import PolygonDataFetcher
from backtest_broker import BacktestBroker, ClosedTrade
from analyst_ml import FeatureEngineer, FEATURE_COLS, TARGET_CONFIG, SHORT_TARGET_CONFIG
from signal_model import WalkForwardModel
from risk_ml import (MLRiskManager, RegimeRiskFilter, compute_atr, PositionSizing,
                     ShortPositionTracker)
from regime_detector import RegimeDetector

# ── Konfiguration ───────────────────────────────────────────────────────────

RESULTS_DIR    = Path("backtest_results")
RESULTS_DIR.mkdir(exist_ok=True)

ML_EQUITY_CSV  = RESULTS_DIR / "ml_equity_curve.csv"
ML_MONTHLY_CSV = RESULTS_DIR / "ml_monthly_returns.csv"
ML_TRADES_CSV  = RESULTS_DIR / "ml_trades.csv"
ML_REPORT_JSON = RESULTS_DIR / "ml_report.json"
ML_REPORT_TXT  = RESULTS_DIR / "ml_report.txt"
ML_CHART_PNG   = RESULTS_DIR / "ml_equity_curve.png"

MARKET_TICKERS   = ["SPY", "QQQ", "GLD", "VIXY", "XLK", "XLV", "XLY", "XLI",
                    "HYG", "LQD"]   # Credit-Spread-Proxy fuer Regime-Detektor
SIGNAL_THRESHOLD = 0.60    # Fallback wenn kein Fold-Threshold verfuegbar
MAX_HOLD_DAYS    = 20      # Maximale Haltedauer in Handelstagen

DEFAULT_WATCHLIST = [
    "AAPL", "MSFT", "NVDA", "AMD", "TSLA", "META", "AMZN", "GOOGL",
    "AMC", "GME", "BBBY", "CLOV", "SNDL", "TLRY", "WKHS", "SPCE",
    "MULN", "NKLA", "RIDE", "GOEV", "IDAI", "MVIS",
    "SAVA", "CRTX", "AGTC", "AGIO", "AKBA",
    "QQQ", "SPY", "IWM", "ARKK", "SOXL",
]


# ── Hilfsfunktionen ─────────────────────────────────────────────────────────

def _safe_print(text: str) -> None:
    try:
        print(text.encode("cp1252", errors="replace").decode("cp1252"))
    except Exception:
        print(text)


def _to_datetime(d) -> datetime:
    """Konvertiert date oder Timestamp zu datetime."""
    if isinstance(d, datetime):
        return d
    if isinstance(d, date):
        return datetime(d.year, d.month, d.day)
    return pd.Timestamp(d).to_pydatetime()


def _load_comparison_equity() -> Optional[pd.DataFrame]:
    old_csv = RESULTS_DIR / "equity_curve.csv"
    if old_csv.exists():
        try:
            return pd.read_csv(old_csv, parse_dates=["date"])
        except Exception:
            pass
    return None


def _bar_ts(bars: pd.DataFrame, d: date) -> pd.Timestamp:
    """Erstellt einen mit dem Bar-Index kompatiblen Timestamp (tz-aware oder naive)."""
    tz = bars.index.tz
    return pd.Timestamp(d, tz=tz) if tz is not None else pd.Timestamp(d)


def _get_price_and_volume(
    bars: pd.DataFrame, sim_date: date
) -> tuple[Optional[float], float]:
    """Gibt (close, volume) fuer ein bestimmtes Datum aus einem OHLCV-DataFrame."""
    if bars is None or bars.empty:
        return None, 100_000.0
    # Timezone des Index respektieren (Polygon liefert UTC-aware Index)
    tz = bars.index.tz
    ts = pd.Timestamp(sim_date, tz=tz) if tz is not None else pd.Timestamp(sim_date)
    idx = bars.index.searchsorted(ts)
    if idx >= len(bars):
        return None, 100_000.0
    row    = bars.iloc[idx]
    ts_row = bars.index[idx]
    if ts_row.date() != sim_date:
        return None, 100_000.0
    price  = float(row["close"])
    volume = float(row.get("volume", 100_000))
    return price, volume


# ── Daten laden ──────────────────────────────────────────────────────────────

def load_all_bars(
    tickers:     list[str],
    start_date:  str,
    end_date:    str,
    polygon_key: str,
    verbose:     bool = True,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """
    Laedt Tages-Bars fuer alle Ticker und Markt-Kontext-Ticker.

    Returns:
        (ticker_bars, market_bars)  je {symbol: OHLCV-DataFrame}
    """
    fetcher = PolygonDataFetcher(polygon_key)

    if verbose:
        _safe_print("  [ML-BT] Lade Markt-Bars (SPY, QQQ, GLD, VIXY) ...")
    market_bars: dict[str, pd.DataFrame] = {}
    for mt in MARKET_TICKERS:
        try:
            df = fetcher.get_daily_bars(mt, start_date, end_date)
            if not df.empty:
                market_bars[mt] = df
        except Exception as e:
            if verbose:
                _safe_print(f"  [ML-BT] WARN: {mt}: {e}")

    ticker_bars: dict[str, pd.DataFrame] = {}
    total = len(tickers)
    if verbose:
        _safe_print(f"  [ML-BT] Lade {total} Ticker-Bars ...")

    for i, symbol in enumerate(tickers, 1):
        if verbose:
            print(f"  [{i:>3}/{total}] {symbol:<10} ...", end="", flush=True)
        try:
            df = fetcher.get_daily_bars(symbol, start_date, end_date)
            if df.empty:
                if verbose:
                    print(" leer -> skip")
                continue
            ticker_bars[symbol] = df
            if verbose:
                print(f" {len(df)} Bars OK")
        except Exception as e:
            if verbose:
                print(f" FEHLER: {e}")

    return ticker_bars, market_bars


# ── Feature Engineering ──────────────────────────────────────────────────────

def build_features(
    ticker_bars:     dict[str, pd.DataFrame],
    market_bars:     dict[str, pd.DataFrame],
    regime_df:       Optional[pd.DataFrame] = None,
    verbose:         bool = True,
    cross_asset_df:  Optional[pd.DataFrame] = None,
    asset_class_map: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Baut vollstaendigen Feature-Datensatz inkl. Targets fuer alle Ticker.
    Wenn regime_df angegeben wird, werden die 4 Regime-Prob-Features gesetzt.

    Stufe 5: cross_asset_df und asset_class_map werden an FeatureEngineer weitergegeben.
    """
    fe = FeatureEngineer()

    if verbose:
        _safe_print(f"\n  [ML-BT] Feature Engineering fuer {len(ticker_bars)} Ticker ...")

    from analyst_ml import DEFAULT_SECTOR_MAP
    feature_df = fe.build_full_dataset(
        ticker_bars, market_bars, trigger_only=False, sector_map=DEFAULT_SECTOR_MAP,
        cross_asset_df=cross_asset_df, asset_class_map=asset_class_map,
    )

    if feature_df.empty:
        return feature_df

    # Targets hinzufuegen (nutzt Zukunftsdaten -- nur fuer Training!)
    feature_df = fe.add_targets(feature_df, ticker_bars)
    feature_df["date"] = pd.to_datetime(feature_df["date"])
    feature_df = feature_df.sort_values("date").reset_index(drop=True)

    # Regime-Wahrscheinlichkeiten einmergen (G-Features)
    if regime_df is not None and not regime_df.empty:
        prob_cols = ["prob_bull", "prob_bear", "prob_sideways", "prob_crash"]
        r = regime_df[prob_cols].copy()
        r.index = r.index.normalize()
        r = r.rename(columns={
            "prob_bull":     "regime_bull_prob",
            "prob_bear":     "regime_bear_prob",
            "prob_sideways": "regime_sideways_prob",
            "prob_crash":    "regime_crash_prob",
        })
        r["_merge_date"] = r.index
        feature_df["_merge_date"] = feature_df["date"].dt.normalize()
        feature_df = feature_df.drop(
            columns=[c for c in ["regime_bull_prob","regime_bear_prob",
                                 "regime_sideways_prob","regime_crash_prob"]
                     if c in feature_df.columns]
        )
        feature_df = feature_df.merge(
            r.reset_index(drop=True), on="_merge_date", how="left"
        ).drop(columns=["_merge_date"])
        for col in ["regime_bull_prob","regime_bear_prob",
                    "regime_sideways_prob","regime_crash_prob"]:
            if col not in feature_df.columns:
                feature_df[col] = 0.25
            else:
                feature_df[col] = feature_df[col].fillna(0.25)
        if verbose:
            regime_coverage = feature_df["regime_bull_prob"].notna().mean()
            _safe_print(f"  [ML-BT] Regime-Features eingemergt "
                        f"(Coverage: {regime_coverage:.1%})")

    if verbose:
        _safe_print(f"  [ML-BT] Features: {len(feature_df)} Zeilen "
                    f"fuer {feature_df['symbol'].nunique()} Ticker")

    return feature_df


# ── Walk-Forward Training ────────────────────────────────────────────────────

def run_wf_training(
    feature_df: pd.DataFrame,
    verbose:    bool = True,
) -> tuple[WalkForwardModel, pd.DataFrame]:
    """
    Trainiert WalkForwardModel und gibt Out-of-Sample Predictions zurueck.
    Passt n_train_months automatisch an verfuegbare Datenmenge an:
      >= 14 Monate -> 12 Monate Training (Standard)
      >= 8 Monate  ->  6 Monate Training
      >= 5 Monate  ->  3 Monate Training
      < 5 Monate   -> Fehler
    """
    available = int(feature_df["date"].dt.to_period("M").nunique())

    if available >= 14:
        n_train = 12
    elif available >= 8:
        n_train = 6
    elif available >= 5:
        n_train = 3
    else:
        raise ValueError(
            f"Zu wenig Daten fuer Walk-Forward: {available} Monate. "
            f"Mindestens 5 Monate benoetigt (empfohlen: 14+)."
        )

    if verbose and n_train < 12:
        _safe_print(f"  [ML-BT] INFO: {available} Monate Daten verfuegbar — "
                    f"n_train_months automatisch auf {n_train} gesetzt.")
        _safe_print(f"  [ML-BT] TIPP: Mehr Geschichte -> besseres Modell.")

    # Val-Monate: 3 bei Standard, proportional weniger bei kuerzem Zeitraum
    # (mind. 2 Netto-Train-Monate noetig)
    default_val = 3
    n_val = min(default_val, max(1, n_train - 2))

    model = WalkForwardModel(
        n_train_months=n_train,
        n_val_months=n_val,
        test_month_size=1,
        verbose=verbose,
    )
    preds = model.fit_predict(feature_df)
    model.save("models/signal_model_wf.pkl")
    return model, preds


def run_wf_training_short(
    feature_df: pd.DataFrame,
    verbose:    bool = True,
) -> tuple["WalkForwardModel", pd.DataFrame]:
    """
    Trainiert separates Short-Modell (Phase 2.8).
    Identische Walk-Forward-Parameter wie Long-Modell, aber:
      - direction="short" -> verwendet short_target_* als Labels
      - Output: short_ensemble_score, short_predicted_magnitude, short_prob_*
    """
    # Pruefe ob Short-Target-Spalten vorhanden
    short_cols = list(SHORT_TARGET_CONFIG.keys()) + ["short_target_risk_adj_5d"]
    missing = [c for c in short_cols if c not in feature_df.columns]
    if missing:
        if verbose:
            _safe_print(f"  [ML-Short] WARN: Short-Target-Spalten fehlen: {missing}")
            _safe_print(f"  [ML-Short] -> Short-Modell wird uebersprungen.")
        return None, pd.DataFrame()

    available = int(feature_df["date"].dt.to_period("M").nunique())
    if available >= 14:
        n_train = 12
    elif available >= 8:
        n_train = 6
    elif available >= 5:
        n_train = 3
    else:
        if verbose:
            _safe_print(f"  [ML-Short] Zu wenig Daten ({available} Mo) -> uebersprungen.")
        return None, pd.DataFrame()

    n_val = min(3, max(1, n_train - 2))

    model = WalkForwardModel(
        n_train_months  = n_train,
        n_val_months    = n_val,
        test_month_size = 1,
        verbose         = verbose,
        direction       = "short",
    )
    preds = model.fit_predict(feature_df)
    model.save("models/signal_model_short_wf.pkl")
    return model, preds


# ── Tagesweise Simulation ─────────────────────────────────────────────────────

def run_simulation(
    predictions_df:  pd.DataFrame,
    ticker_bars:     dict[str, pd.DataFrame],
    initial_capital: float = 10_000.0,
    verbose:         bool = True,
    model:           "WalkForwardModel" = None,
    regime_df:       Optional[pd.DataFrame] = None,
    short_model:     "WalkForwardModel" = None,
    short_preds_df:  Optional[pd.DataFrame] = None,
) -> tuple[list[dict], list[dict], list[ClosedTrade]]:
    """
    Simuliert Long- und Short-Trades tagesweise (Phase 2.8).

    Returns:
        (equity_log, monthly_log, closed_trades)
        equity_log:    [{date, equity, cash, n_pos, n_shorts, regime}]
        monthly_log:   [{year, month, return, equity}]
        closed_trades: list[ClosedTrade] (Long + Short)
    """
    broker      = BacktestBroker(initial_cash=initial_capital)
    risk_mgr    = MLRiskManager(portfolio_value=initial_capital, verbose=False)
    regime_filt = RegimeRiskFilter()

    # Regime-Lookup-Dict: date -> regime-name (schneller als DataFrame-Index-Suche)
    regime_lookup: dict = {}
    regime_prob_lookup: dict = {}
    if regime_df is not None and not regime_df.empty:
        for ts, row in regime_df.iterrows():
            d = ts.date() if hasattr(ts, "date") else pd.Timestamp(ts).date()
            regime_lookup[d]      = row.get("regime", "bull")
            regime_prob_lookup[d] = {
                "bull":     float(row.get("prob_bull",     0.25)),
                "bear":     float(row.get("prob_bear",     0.25)),
                "sideways": float(row.get("prob_sideways", 0.25)),
                "crash":    float(row.get("prob_crash",    0.25)),
            }

    # Short-Predictions Lookup: {date -> DataFrame}
    short_preds_by_date: dict = {}
    if short_preds_df is not None and not short_preds_df.empty:
        short_preds_df = short_preds_df.copy()
        short_preds_df["_date"] = pd.to_datetime(short_preds_df["date"]).dt.date
        for d, grp in short_preds_df.groupby("_date"):
            short_preds_by_date[d] = grp

    short_tracker    = ShortPositionTracker()
    short_closed:    list[ClosedTrade] = []
    short_realized   = 0.0     # kumulierter realisierter Short-P&L

    prev_day_prices: dict[str, float] = {}   # Phase 2.8.1: fuer Squeeze-Schutz

    all_dates = sorted(predictions_df["date"].dt.date.unique())
    equity_log:  list[dict] = []
    monthly_log: list[dict] = []

    current_month      = None
    month_start_equity = initial_capital

    if verbose:
        _safe_print(f"\n  [ML-BT] Simulation: {len(all_dates)} Handelstage")
        _safe_print(f"  [ML-BT] Startkapital: ${initial_capital:,.0f}")
        if regime_lookup:
            _safe_print(f"  [ML-BT] Regime-Filter: aktiv ({len(regime_lookup)} Tage)")
        if short_preds_by_date:
            _safe_print(f"  [ML-BT] Short-Modell: aktiv ({len(short_preds_by_date)} Tage)")

    for sim_date in all_dates:

        # Tages-Preise + Volumen zusammenstellen
        day_prices:  dict[str, float] = {}
        day_volumes: dict[str, float] = {}
        for symbol, bars in ticker_bars.items():
            price, vol = _get_price_and_volume(bars, sim_date)
            if price is not None:
                day_prices[symbol]  = price
                day_volumes[symbol] = vol

        sim_dt = _to_datetime(sim_date)

        # ── 0. Regime-Erkennung + Transition Handling ─────────────────────
        regime      = regime_lookup.get(sim_date, "bull")
        regime_probs = regime_prob_lookup.get(sim_date, {"bull": 0.25, "bear": 0.25,
                                                          "sideways": 0.25, "crash": 0.25})
        action = regime_filt.update(regime, sim_date)
        if action["close_all_longs"] and risk_mgr.positions:
            if verbose:
                _safe_print(
                    f"  [ML-BT] {sim_date} REGIME-EXIT "
                    f"({action['from_regime']} -> {action['to_regime']})"
                    f" -- schliesse {len(risk_mgr.positions)} Long-Positionen"
                )
            for sym in list(risk_mgr.positions.keys()):
                ep  = day_prices.get(sym)
                vol = day_volumes.get(sym, 100_000.0)
                if ep and broker.has_position(sym):
                    broker.close_position(sym, ep, vol, sim_dt, "REGIME_EXIT")
                    risk_mgr.close_position(sym)

        # Shorts bei Regime-Wechsel -> Bull schliessen
        if regime == "bull" and short_tracker.n_open() > 0:
            bull_exits = short_tracker.close_all(day_prices, reason="regime_to_bull")
            for ex in bull_exits:
                net_pnl, commission = short_tracker.compute_pnl(ex["symbol"], ex["price"])
                pos = short_tracker.positions[ex["symbol"]]
                short_realized += net_pnl
                outcome = "WIN" if net_pnl > 0 else "LOSS"
                short_closed.append(ClosedTrade(
                    symbol       = ex["symbol"],
                    sec_type     = "STK",
                    action       = "SHORT",
                    entry_price  = pos.entry_price,
                    exit_price   = ex["price"],
                    qty          = pos.qty,
                    pnl_usd      = net_pnl,
                    outcome      = outcome,
                    entry_date   = datetime.combine(pos.entry_date, datetime.min.time()),
                    exit_date    = sim_dt,
                    holding_days = (sim_date - pos.entry_date).days,
                    commission   = commission,
                    slippage_bps = 4.0,
                    exit_reason  = "REGIME_TO_BULL",
                    signal_id    = "",
                ))
                short_tracker.close_position(ex["symbol"])
                if verbose:
                    _safe_print(f"  [ML-BT] {sim_date} SHORT-EXIT {ex['symbol']:<8} "
                                f"regime_to_bull @ ${ex['price']:.2f} PnL=${net_pnl:+.2f}")

        # ── 1. ATR-Trailing/Stop Exits via MLRiskManager ──────────────────
        exit_signals = risk_mgr.check_exits(day_prices)
        for ex in exit_signals:
            s   = ex.symbol
            ep  = day_prices.get(s, ex.exit_price)
            vol = day_volumes.get(s, 100_000.0)
            if broker.has_position(s):
                broker.close_position(s, ep, vol, sim_dt, ex.reason.upper())
                risk_mgr.close_position(s)
                if verbose:
                    _safe_print(f"  [ML-BT] {sim_date} EXIT {s:<8} "
                                f"{ex.reason:<12} @ ${ep:.2f}")

        # ── 1b. Short Squeeze-Exit (Phase 2.8.1: >5% Tagesanstieg) ──────
        if prev_day_prices:
            squeeze_exits = short_tracker.check_squeeze_exits(day_prices, prev_day_prices)
            for ex in squeeze_exits:
                net_pnl, commission = short_tracker.compute_pnl(ex["symbol"], ex["price"])
                pos = short_tracker.positions[ex["symbol"]]
                short_realized += net_pnl
                outcome = "WIN" if net_pnl > 0 else "LOSS"
                short_closed.append(ClosedTrade(
                    symbol       = ex["symbol"],
                    sec_type     = "STK",
                    action       = "SHORT",
                    entry_price  = pos.entry_price,
                    exit_price   = ex["price"],
                    qty          = pos.qty,
                    pnl_usd      = net_pnl,
                    outcome      = outcome,
                    entry_date   = datetime.combine(pos.entry_date, datetime.min.time()),
                    exit_date    = sim_dt,
                    holding_days = (sim_date - pos.entry_date).days,
                    commission   = commission,
                    slippage_bps = 4.0,
                    exit_reason  = "SQUEEZE_EXIT",
                    signal_id    = "",
                ))
                short_tracker.close_position(ex["symbol"])
                if verbose:
                    _safe_print(f"  [ML-BT] {sim_date} SHORT-EXIT {ex['symbol']:<8} "
                                f"squeeze_exit  @ ${ex['price']:.2f} PnL=${net_pnl:+.2f}")

        # ── 1c. Short Stop-Loss / Time-Exit ──────────────────────────────
        short_exits = short_tracker.check_exits(day_prices, sim_date)
        for ex in short_exits:
            net_pnl, commission = short_tracker.compute_pnl(ex["symbol"], ex["price"])
            pos = short_tracker.positions[ex["symbol"]]
            short_realized += net_pnl
            outcome = "WIN" if net_pnl > 0 else "LOSS"
            short_closed.append(ClosedTrade(
                symbol       = ex["symbol"],
                sec_type     = "STK",
                action       = "SHORT",
                entry_price  = pos.entry_price,
                exit_price   = ex["price"],
                qty          = pos.qty,
                pnl_usd      = net_pnl,
                outcome      = outcome,
                entry_date   = datetime.combine(pos.entry_date, datetime.min.time()),
                exit_date    = sim_dt,
                holding_days = (sim_date - pos.entry_date).days,
                commission   = commission,
                slippage_bps = 4.0,
                exit_reason  = ex["reason"].upper(),
                signal_id    = "",
            ))
            short_tracker.close_position(ex["symbol"])
            if verbose:
                _safe_print(f"  [ML-BT] {sim_date} SHORT-EXIT {ex['symbol']:<8} "
                            f"{ex['reason']:<12} @ ${ex['price']:.2f} PnL=${net_pnl:+.2f}")

        # ── 2. Maximale Haltedauer ────────────────────────────────────────
        time_closed = broker.close_old_positions(
            MAX_HOLD_DAYS, sim_dt, day_prices, day_volumes
        )
        for t in time_closed:
            risk_mgr.close_position(t.symbol)
            if verbose:
                _safe_print(f"  [ML-BT] {sim_date} EXIT {t.symbol:<8} "
                            f"MAX_HOLD      @ ${t.exit_price:.2f}")

        # ── 3. ML-Signale auswerten ───────────────────────────────────────
        day_preds = predictions_df[predictions_df["date"].dt.date == sim_date]

        for _, row in day_preds.iterrows():
            symbol   = row["symbol"]
            score    = float(row["ensemble_score"])
            fold_idx = int(row.get("fold_idx", -1))

            # Per-Fold optimierter Threshold (Hard Floor 0.60)
            threshold = (
                model.get_threshold(fold_idx)
                if model is not None and fold_idx >= 0
                else SIGNAL_THRESHOLD
            )
            if score <= threshold:
                continue
            if broker.has_position(symbol):
                continue
            if symbol not in day_prices:
                continue

            price  = day_prices[symbol]
            volume = day_volumes.get(symbol, 100_000.0)
            if price <= 0:
                continue

            # ATR berechnen
            bars = ticker_bars.get(symbol)
            atr  = 0.0
            if bars is not None:
                idx  = bars.index.searchsorted(_bar_ts(bars, sim_date))
                hist = bars.iloc[max(0, idx - 50):idx]
                atr  = compute_atr(hist, period=14)
            if atr <= 0:
                atr = price * 0.02   # Fallback: 2% ATR

            # Return-Reihe fuer Korrelations-Check aktualisieren
            if bars is not None:
                idx  = bars.index.searchsorted(_bar_ts(bars, sim_date))
                hist = bars.iloc[max(0, idx - 70):idx]
                if len(hist) >= 10:
                    rets = hist["close"].pct_change().dropna()
                    # Index timezone-normalisieren fuer Korrelationsberechnung
                    if rets.index.tz is not None:
                        rets.index = rets.index.tz_convert(None)
                    risk_mgr.update_return_series(symbol, rets)

            # Portfolio-Wert aktualisieren
            risk_mgr.update_portfolio_value(broker.get_equity(day_prices))

            # Position Sizing via Kelly + ATR
            sizing = risk_mgr.compute_position_size(
                symbol=symbol,
                ensemble_score=score,
                price=price,
                atr=atr,
            )
            if sizing.blocked or sizing.qty <= 0:
                continue

            # Regime-Filter anwenden (Inverse ETFs: Sonderregel in Bear/Crash)
            sizing = regime_filt.apply_rules(
                regime=regime,
                score=score,
                sizing=sizing,
                n_open_longs=len(risk_mgr.positions),
                sim_date=sim_date,
                symbol=symbol,
            )
            if sizing.blocked or sizing.qty <= 0:
                continue

            # Magnitude-Kelly-Skalierung: predicted_magnitude / 1.5 ATR-Einheiten
            # > 1.0 = starkes Signal -> groessere Position; < 0 = kein Trade
            pred_mag = float(row.get("predicted_magnitude", 1.5))
            if not np.isnan(pred_mag) and pred_mag > 0:
                mag_scale = float(np.clip(pred_mag / 1.5, 0.5, 1.5))
                new_qty   = max(1, int(sizing.qty * mag_scale))
                if new_qty != sizing.qty:
                    sizing = PositionSizing(
                        symbol          = sizing.symbol,
                        qty             = new_qty,
                        capital_fraction = sizing.capital_fraction * mag_scale,
                        stop_price      = sizing.stop_price,
                        trail_trigger   = sizing.trail_trigger,
                        kelly_edge      = sizing.kelly_edge,
                        ensemble_score  = sizing.ensemble_score,
                    )

            # Order platzieren
            fill = broker.place_order(
                symbol       = symbol,
                action       = "BUY",
                qty          = sizing.qty,
                bar_close    = price,
                daily_volume = volume,
                sec_type     = "STK",
                timestamp    = sim_dt,
                stop_loss    = sizing.stop_price,
            )
            if fill is not None:
                risk_mgr.open_position(
                    symbol,
                    fill.fill_price,
                    int(fill.qty),
                    atr,
                    stop_price    = sizing.stop_price,
                    trail_trigger = sizing.trail_trigger,
                )
                if verbose:
                    _safe_print(f"  [ML-BT] {sim_date} BUY  {symbol:<8} "
                                f"qty={int(fill.qty):<4} @ ${fill.fill_price:.2f} "
                                f"score={score:.3f} mag={pred_mag:.2f} "
                                f"thr={threshold:.2f} stop=${sizing.stop_price:.2f}")

        # ── 3b. Short-Signale (nur in Bear/Crash) ────────────────────────
        if short_preds_by_date and short_model is not None:
            day_short = short_preds_by_date.get(sim_date)
            if day_short is not None and regime in ("bear", "crash"):
                for _, srow in day_short.iterrows():
                    symbol    = srow["symbol"]
                    s_score   = float(srow.get("short_ensemble_score", 0.0))
                    s_fold    = int(srow.get("fold_idx", -1))
                    s_thresh  = (
                        short_model.get_threshold(s_fold)
                        if s_fold >= 0 else 0.60
                    )
                    if s_score <= s_thresh:
                        continue
                    if symbol in short_tracker.positions:
                        continue
                    if symbol not in day_prices:
                        continue

                    price = day_prices[symbol]
                    if price <= 0:
                        continue

                    can, reason = short_tracker.can_open(
                        symbol,
                        regime,
                        prob_bear  = regime_probs.get("bear",  0.0),
                        prob_crash = regime_probs.get("crash", 0.0),
                    )
                    if not can:
                        continue

                    total_eq = broker.get_equity(day_prices) + short_realized + short_tracker.get_unrealized_pnl(day_prices)
                    qty      = short_tracker.compute_qty(price, total_eq)
                    if qty <= 0:
                        continue

                    short_tracker.open_short(symbol, price, qty, sim_date)
                    if verbose:
                        _safe_print(
                            f"  [ML-BT] {sim_date} SHORT {symbol:<8} "
                            f"qty={qty:<4} @ ${price:.2f} "
                            f"score={s_score:.3f} thr={s_thresh:.2f} "
                            f"stop=${price * ShortPositionTracker.STOP_MULT:.2f}"
                        )

        # Tagespreise fuer naechsten Tag speichern (Squeeze-Schutz)
        prev_day_prices = dict(day_prices)

        # ── 4. Equity erfassen ────────────────────────────────────────────
        short_unrealized = short_tracker.get_unrealized_pnl(day_prices)
        total_equity     = broker.get_equity(day_prices) + short_realized + short_unrealized
        equity_log.append({
            "date":     sim_date.isoformat(),
            "equity":   round(total_equity, 2),
            "cash":     round(broker.cash, 2),
            "n_pos":    broker.get_open_count(),
            "n_shorts": short_tracker.n_open(),
            "regime":   regime,
        })

        # ── 5. Monatswechsel ──────────────────────────────────────────────
        ym = (sim_date.year, sim_date.month)
        if ym != current_month:
            if current_month is not None:
                month_ret = (total_equity / month_start_equity - 1.0) * 100
                monthly_log.append({
                    "year":   current_month[0],
                    "month":  current_month[1],
                    "return": round(month_ret, 4),
                    "equity": round(total_equity, 2),
                })
            current_month      = ym
            month_start_equity = total_equity

    # Alle offenen Positionen am Schluss schliessen
    if all_dates:
        last_date = all_dates[-1]
        last_dt   = _to_datetime(last_date)
        final_prices  = {}
        final_volumes = {}
        for symbol, bars in ticker_bars.items():
            price, vol = _get_price_and_volume(bars, last_date)
            if price is not None:
                final_prices[symbol]  = price
                final_volumes[symbol] = vol
        broker.close_all_positions(final_prices, final_volumes, last_dt, "BACKTEST_END")

        # Offene Shorts ebenfalls schliessen
        if short_tracker.n_open() > 0:
            end_exits = short_tracker.close_all(final_prices, reason="backtest_end")
            for ex in end_exits:
                net_pnl, commission = short_tracker.compute_pnl(ex["symbol"], ex["price"])
                pos = short_tracker.positions[ex["symbol"]]
                short_realized += net_pnl
                outcome = "WIN" if net_pnl > 0 else "LOSS"
                short_closed.append(ClosedTrade(
                    symbol       = ex["symbol"],
                    sec_type     = "STK",
                    action       = "SHORT",
                    entry_price  = pos.entry_price,
                    exit_price   = ex["price"],
                    qty          = pos.qty,
                    pnl_usd      = net_pnl,
                    outcome      = outcome,
                    entry_date   = datetime.combine(pos.entry_date, datetime.min.time()),
                    exit_date    = last_dt,
                    holding_days = (last_date - pos.entry_date).days,
                    commission   = commission,
                    slippage_bps = 4.0,
                    exit_reason  = "BACKTEST_END",
                    signal_id    = "",
                ))
                short_tracker.close_position(ex["symbol"])

    all_trades = broker.closed_trades + short_closed
    return equity_log, monthly_log, all_trades


# ── Performance-Metriken ─────────────────────────────────────────────────────

def compute_metrics(
    equity_log:      list[dict],
    closed_trades:   list[ClosedTrade],
    initial_capital: float,
) -> dict:
    """Berechnet Sharpe, Sortino, Calmar, Max DD, Win Rate, Profit Factor."""
    if not equity_log:
        return {}

    eq = pd.Series(
        [e["equity"] for e in equity_log],
        index=pd.to_datetime([e["date"] for e in equity_log]),
    )

    total_return = (eq.iloc[-1] / initial_capital - 1.0) * 100
    n_years = max((eq.index[-1] - eq.index[0]).days / 365.25, 0.01)
    cagr    = ((eq.iloc[-1] / initial_capital) ** (1 / n_years) - 1) * 100

    daily_ret = eq.pct_change().dropna()
    sharpe  = float(daily_ret.mean() / daily_ret.std() * np.sqrt(252)) if daily_ret.std() > 0 else 0.0
    neg_ret = daily_ret[daily_ret < 0]
    sortino = float(daily_ret.mean() / neg_ret.std() * np.sqrt(252)) if len(neg_ret) > 1 and neg_ret.std() > 0 else 0.0

    roll_max = eq.cummax()
    drawdown = (eq - roll_max) / roll_max
    max_dd   = float(drawdown.min() * 100)
    calmar   = cagr / abs(max_dd) if max_dd != 0 else 0.0

    n_trades = len(closed_trades)
    wins     = [t for t in closed_trades if t.pnl_usd > 0]
    losses   = [t for t in closed_trades if t.pnl_usd <= 0]
    win_rate = len(wins) / n_trades * 100 if n_trades > 0 else 0.0
    avg_win  = float(np.mean([t.pnl_usd for t in wins]))   if wins   else 0.0
    avg_loss = float(np.mean([t.pnl_usd for t in losses])) if losses else 0.0
    gross_p  = sum(t.pnl_usd for t in wins)
    gross_l  = abs(sum(t.pnl_usd for t in losses))
    pf       = gross_p / gross_l if gross_l > 0 else float("inf")
    avg_hold = float(np.mean([t.holding_days for t in closed_trades])) if closed_trades else 0.0

    return {
        "total_return_pct": round(total_return, 2),
        "cagr_pct":         round(cagr, 2),
        "sharpe":           round(sharpe, 3),
        "sortino":          round(sortino, 3),
        "calmar":           round(calmar, 3),
        "max_drawdown_pct": round(max_dd, 2),
        "win_rate_pct":     round(win_rate, 2),
        "profit_factor":    round(pf, 3),
        "n_trades":         n_trades,
        "avg_win_usd":      round(avg_win, 2),
        "avg_loss_usd":     round(avg_loss, 2),
        "avg_hold_days":    round(avg_hold, 1),
        "final_equity":     round(float(eq.iloc[-1]), 2),
    }


# ── Trades serialisieren ─────────────────────────────────────────────────────

def trades_to_dicts(closed_trades: list[ClosedTrade]) -> list[dict]:
    rows = []
    for t in closed_trades:
        entry_dt = t.entry_date if isinstance(t.entry_date, datetime) else _to_datetime(t.entry_date)
        exit_dt  = t.exit_date  if isinstance(t.exit_date,  datetime) else _to_datetime(t.exit_date)
        # Short: P&L = entry - exit (inverted return)
        if t.action == "SHORT":
            ret_pct = (1.0 - t.exit_price / t.entry_price) * 100 if t.entry_price > 0 else 0.0
        else:
            ret_pct = (t.exit_price / t.entry_price - 1.0) * 100 if t.entry_price > 0 else 0.0
        rows.append({
            "symbol":      t.symbol,
            "entry_date":  entry_dt.date().isoformat(),
            "exit_date":   exit_dt.date().isoformat(),
            "qty":         t.qty,
            "entry_price": round(t.entry_price, 4),
            "exit_price":  round(t.exit_price,  4),
            "net_pnl":     round(t.pnl_usd, 4),
            "return_pct":  round(ret_pct, 4),
            "hold_days":   t.holding_days,
            "commission":  round(t.commission, 4),
            "slippage_bps": round(t.slippage_bps, 2),
            "outcome":     t.outcome,
            "exit_reason": t.exit_reason,
        })
    return rows


# ── Report + Charts ──────────────────────────────────────────────────────────

def _print_short_stats(closed_trades: list[ClosedTrade]) -> None:
    """Druckt Short-only Performance-Statistik."""
    shorts = [t for t in closed_trades if t.action == "SHORT"]
    if not shorts:
        _safe_print("\n  [Short] Keine Short-Trades in diesem Zeitraum.")
        return
    wins   = [t for t in shorts if t.pnl_usd > 0]
    losses = [t for t in shorts if t.pnl_usd <= 0]
    gp     = sum(t.pnl_usd for t in wins)
    gl     = abs(sum(t.pnl_usd for t in losses))
    pf     = gp / gl if gl > 0 else float("inf")
    wr     = len(wins) / len(shorts) * 100
    avg_w  = float(np.mean([t.pnl_usd for t in wins]))   if wins   else 0.0
    avg_l  = float(np.mean([t.pnl_usd for t in losses])) if losses else 0.0
    avg_h  = float(np.mean([t.holding_days for t in shorts]))
    total  = sum(t.pnl_usd for t in shorts)
    _safe_print("\n  [Short] Short-Only Performance:")
    _safe_print(f"  {'Anzahl Trades':<22} {len(shorts)}")
    _safe_print(f"  {'Win Rate':<22} {wr:.1f}%")
    _safe_print(f"  {'Profit Factor':<22} {pf:.3f}")
    _safe_print(f"  {'Total Short P&L':<22} ${total:+.2f}")
    _safe_print(f"  {'Avg Win':<22} ${avg_w:.2f}")
    _safe_print(f"  {'Avg Loss':<22} ${avg_l:.2f}")
    _safe_print(f"  {'Avg Hold Days':<22} {avg_h:.1f}")
    _safe_print("")


def _print_comparison(
    ml: dict, rb: Optional[dict], old_ml: Optional[dict] = None
) -> None:
    metrics = [
        ("Gesamtrendite",   "total_return_pct",  "%"),
        ("CAGR",            "cagr_pct",           "%"),
        ("Sharpe Ratio",    "sharpe",              ""),
        ("Sortino Ratio",   "sortino",             ""),
        ("Calmar Ratio",    "calmar",              ""),
        ("Max Drawdown",    "max_drawdown_pct",   "%"),
        ("Win Rate",        "win_rate_pct",        "%"),
        ("Profit Factor",   "profit_factor",       ""),
        ("Anzahl Trades",   "n_trades",            ""),
        ("Avg Win (USD)",   "avg_win_usd",       "$"),
        ("Avg Loss (USD)",  "avg_loss_usd",      "$"),
        ("Avg Hold (Tage)", "avg_hold_days",  "Tage"),
        ("End-Kapital",     "final_equity",      "$"),
    ]

    def _fmt(v, u):
        if isinstance(v, float):
            return f"{v:>9.2f} {u}"
        return f"{str(v):>9} {u}"

    if old_ml is not None:
        _safe_print("\n" + "=" * 84)
        _safe_print("  BACKTEST-VERGLEICH: ML v5.1 (gefiltert) vs. ML v5 (Long+Short) vs. Rule-Based")
        _safe_print("=" * 84)
        _safe_print(f"  {'Metrik':<22} {'ML v5.1 (gefiltert)':>18}  {'ML v5 (ungefiltert)':>18}  {'Rule-Based':>18}")
        _safe_print("  " + "-" * 78)
        for label, key, unit in metrics:
            _safe_print(
                f"  {label:<22} {_fmt(ml.get(key,'n/a'), unit):>20}  "
                f"{_fmt(old_ml.get(key,'n/a'), unit):>20}  "
                f"{_fmt(rb.get(key,'n/a') if rb else 'n/a', unit):>20}"
            )
        _safe_print("=" * 84 + "\n")
    else:
        _safe_print("\n" + "=" * 66)
        _safe_print("  BACKTEST-VERGLEICH: ML vs. Rule-Based")
        _safe_print("=" * 66)
        _safe_print(f"  {'Metrik':<22} {'ML-Modell':>18}  {'Rule-Based':>18}")
        _safe_print("  " + "-" * 60)
        for label, key, unit in metrics:
            _safe_print(
                f"  {label:<22} {_fmt(ml.get(key,'n/a'), unit):>20}  "
                f"{_fmt(rb.get(key,'n/a') if rb else 'n/a', unit):>20}"
            )
        _safe_print("=" * 66 + "\n")


def save_report(
    ml_metrics:     dict,
    rb_metrics:     Optional[dict],
    equity_log:     list[dict],
    monthly_log:    list[dict],
    closed_trades:  list[ClosedTrade],
    tickers:        list[str],
    start_date:     str,
    end_date:       str,
    old_ml_metrics: Optional[dict] = None,
    regime_stats:   Optional[dict] = None,
    regime_df:      Optional[pd.DataFrame] = None,
) -> None:
    # Alte Equity-Kurve sichern (fuer 3-Way Chart)
    if ML_EQUITY_CSV.exists():
        backup = RESULTS_DIR / "ml_equity_curve_v1.csv"
        try:
            import shutil
            shutil.copy2(ML_EQUITY_CSV, backup)
        except Exception:
            pass

    report = {
        "generated":          datetime.now().isoformat(),
        "start_date":         start_date,
        "end_date":           end_date,
        "tickers":            tickers,
        "ml_metrics":         ml_metrics,
        "rule_based_metrics": rb_metrics,
        "old_ml_metrics":     old_ml_metrics,
        "regime_stats":       regime_stats,
    }
    with open(ML_REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    pd.DataFrame(equity_log).to_csv(ML_EQUITY_CSV, index=False)
    pd.DataFrame(monthly_log).to_csv(ML_MONTHLY_CSV, index=False)
    pd.DataFrame(trades_to_dicts(closed_trades)).to_csv(ML_TRADES_CSV, index=False)

    lines = [
        "=" * 66,
        "  ML-BACKTEST REPORT",
        f"  Zeitraum: {start_date} bis {end_date}",
        f"  Ticker:   {len(tickers)}",
        "=" * 66,
    ]
    for k, v in ml_metrics.items():
        lines.append(f"  {k:<30} {v}")
    txt = "\n".join(lines)
    with open(ML_REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(txt)
    _safe_print(txt)

    _save_equity_chart(equity_log)
    _save_monthly_heatmap(monthly_log)
    _save_regime_chart(equity_log, regime_df, closed_trades)


def _save_equity_chart(equity_log: list[dict]) -> None:
    """Speichert Equity-Kurve + Drawdown-Overlay als PNG."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        import matplotlib.gridspec as gridspec

        ml_df = pd.DataFrame(equity_log)
        ml_df["date"] = pd.to_datetime(ml_df["date"])
        eq = ml_df["equity"].values
        peak = np.maximum.accumulate(eq)
        drawdown = (eq - peak) / peak * 100

        rb_df = _load_comparison_equity()

        fig = plt.figure(figsize=(14, 8), facecolor="#0d1117")
        gs  = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.08)
        ax1 = fig.add_subplot(gs[0])
        ax2 = fig.add_subplot(gs[1], sharex=ax1)
        for ax in [ax1, ax2]:
            ax.set_facecolor("#0d1117")
            ax.tick_params(colors="#888888")
            for spine in ["bottom", "left"]:
                ax.spines[spine].set_color("#333333")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.yaxis.grid(True, color="#1e2733", linewidth=0.5)

        # Equity: ML v2 (optimiert) + ML v1 (alt) + Rule-Based
        ax1.plot(ml_df["date"], ml_df["equity"],
                 color="#00ff88", linewidth=2.0, label="ML v2 (Optimiert)")
        v1_csv = RESULTS_DIR / "ml_equity_curve_v1.csv"
        if v1_csv.exists():
            try:
                v1_df = pd.read_csv(v1_csv, parse_dates=["date"])
                ax1.plot(v1_df["date"], v1_df["equity"],
                         color="#ffaa00", linewidth=1.4, alpha=0.8, linestyle="--",
                         label="ML v1 (Basis)")
            except Exception:
                pass
        if rb_df is not None and "equity" in rb_df.columns:
            ax1.plot(rb_df["date"], rb_df["equity"],
                     color="#ff6b6b", linewidth=1.2, alpha=0.7, label="Rule-Based")
        ax1.set_title("ML v2 vs. ML v1 vs. Rule-Based Equity Curve",
                      color="white", fontsize=14, pad=10)
        ax1.set_ylabel("Portfolio-Wert (USD)", color="#888888")
        ax1.legend(facecolor="#1e2733", labelcolor="white", framealpha=0.8)
        plt.setp(ax1.get_xticklabels(), visible=False)

        # Drawdown
        ax2.fill_between(ml_df["date"], drawdown, 0, color="#ff4444", alpha=0.5, label="ML Drawdown")
        ax2.set_ylabel("Drawdown %", color="#888888")
        ax2.set_xlabel("Datum", color="#888888")
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.xticks(rotation=45)

        plt.savefig(ML_CHART_PNG, dpi=150, bbox_inches="tight", facecolor="#0d1117")
        plt.close(fig)
        _safe_print(f"  [ML-BT] Chart gespeichert: {ML_CHART_PNG}")

    except ImportError:
        _safe_print("  [ML-BT] matplotlib nicht verfuegbar -> kein Chart")
    except Exception as e:
        _safe_print(f"  [ML-BT] Chart-Fehler: {e}")


def compute_regime_stats(
    equity_log:    list[dict],
    closed_trades: list[ClosedTrade],
) -> dict[str, dict]:
    """
    Berechnet Performance-Kennzahlen pro Markt-Regime.
    Tradet einen Trade dem Regime zu, das am Einstiegsdatum aktiv war.

    Returns:
        {regime_name: {sharpe, win_rate, profit_factor, n_trades, ...}}
    """
    if not equity_log:
        return {}

    eq_df = pd.DataFrame(equity_log)
    eq_df["date"] = pd.to_datetime(eq_df["date"]).dt.date

    if "regime" not in eq_df.columns:
        return {}

    regime_map: dict = {row["date"]: row["regime"] for _, row in eq_df.iterrows()}

    stats: dict[str, dict] = {}
    for regime in ["bull", "sideways", "bear", "crash"]:
        # Filtern: taegl. Returns im Regime
        regime_days = eq_df[eq_df["regime"] == regime]
        if len(regime_days) < 5:
            stats[regime] = {"n_days": 0, "n_trades": 0}
            continue

        eq_series = regime_days["equity"].values
        daily_ret = np.diff(eq_series) / eq_series[:-1]
        if len(daily_ret) < 2 or daily_ret.std() == 0:
            sharpe = 0.0
        else:
            sharpe = float(daily_ret.mean() / daily_ret.std() * np.sqrt(252))

        # Trades im Regime (nach Entry-Datum)
        regime_trades = [
            t for t in closed_trades
            if regime_map.get(
                t.entry_date.date() if hasattr(t.entry_date, "date") else t.entry_date
            ) == regime
        ]
        n_t  = len(regime_trades)
        wins = [t for t in regime_trades if t.pnl_usd > 0]
        losses = [t for t in regime_trades if t.pnl_usd <= 0]
        win_rate = len(wins) / n_t * 100 if n_t > 0 else 0.0
        gp = sum(t.pnl_usd for t in wins)
        gl = abs(sum(t.pnl_usd for t in losses))
        pf = gp / gl if gl > 0 else (float("inf") if gp > 0 else 0.0)

        stats[regime] = {
            "n_days":        len(regime_days),
            "n_trades":      n_t,
            "sharpe":        round(sharpe, 3),
            "win_rate_pct":  round(win_rate, 1),
            "profit_factor": round(pf, 3),
            "avg_win_usd":   round(float(np.mean([t.pnl_usd for t in wins])),   2) if wins   else 0.0,
            "avg_loss_usd":  round(float(np.mean([t.pnl_usd for t in losses])), 2) if losses else 0.0,
        }

    return stats


def _print_regime_stats(regime_stats: dict[str, dict]) -> None:
    if not regime_stats:
        return
    _safe_print("\n  [Regime] Performance nach Markt-Regime:")
    _safe_print(f"  {'Regime':<12} {'Tage':>6} {'Trades':>7} {'Sharpe':>8} "
                f"{'WinRate':>8} {'ProfFact':>9}")
    _safe_print("  " + "-" * 54)
    for regime in ["bull", "sideways", "bear", "crash"]:
        s = regime_stats.get(regime, {})
        if not s:
            continue
        _safe_print(
            f"  {regime:<12} {s.get('n_days',0):>6} "
            f"{s.get('n_trades',0):>7} "
            f"{s.get('sharpe',0):>8.3f} "
            f"{s.get('win_rate_pct',0):>7.1f}% "
            f"{s.get('profit_factor',0):>9.3f}"
        )
    _safe_print("")


def _save_regime_chart(
    equity_log:    list[dict],
    regime_df:     Optional[pd.DataFrame],
    closed_trades: Optional[list] = None,
) -> None:
    """Equity-Kurve mit Regime-Farb-Overlay + separater Regime-Wahrscheinlichkeits-Chart."""
    if not equity_log:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        import matplotlib.patches as mpatches
        import matplotlib.gridspec as gridspec

        eq_df = pd.DataFrame(equity_log)
        eq_df["date"] = pd.to_datetime(eq_df["date"])

        REGIME_COLORS = {
            "bull":     "#00cc66",
            "sideways": "#ffcc00",
            "bear":     "#ff6600",
            "crash":    "#cc0000",
        }

        fig = plt.figure(figsize=(16, 10), facecolor="#0d1117")
        gs  = gridspec.GridSpec(3, 1, height_ratios=[3, 1.2, 1], hspace=0.1)
        ax1 = fig.add_subplot(gs[0])
        ax2 = fig.add_subplot(gs[1], sharex=ax1)
        ax3 = fig.add_subplot(gs[2], sharex=ax1)

        for ax in [ax1, ax2, ax3]:
            ax.set_facecolor("#0d1117")
            ax.tick_params(colors="#888888", labelsize=8)
            for spine in ["bottom", "left"]:
                ax.spines[spine].set_color("#333333")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.yaxis.grid(True, color="#1e2733", linewidth=0.4)

        # Panel 1: Equity Kurve mit Regime-Farbhintergrund
        if "regime" in eq_df.columns:
            dates = eq_df["date"].values
            for i in range(len(eq_df) - 1):
                col = REGIME_COLORS.get(eq_df["regime"].iloc[i], "#333333")
                ax1.axvspan(dates[i], dates[i + 1], alpha=0.12, color=col, linewidth=0)

        ax1.plot(eq_df["date"], eq_df["equity"],
                 color="#00ff88", linewidth=1.8, label="ML v5.1 (gefiltert)")

        # Vergleichs-Kurven
        v3_csv = RESULTS_DIR / "ml_equity_curve_v1.csv"
        if v3_csv.exists():
            try:
                v3 = pd.read_csv(v3_csv, parse_dates=["date"])
                ax1.plot(v3["date"], v3["equity"],
                         color="#aaaaff", linewidth=1.2, alpha=0.6,
                         linestyle="--", label="ML v3 (kein Regime)")
            except Exception:
                pass

        rb_csv = RESULTS_DIR / "equity_curve.csv"
        if rb_csv.exists():
            try:
                rb = pd.read_csv(rb_csv, parse_dates=["date"])
                ax1.plot(rb["date"], rb["equity"],
                         color="#ff6b6b", linewidth=1.0, alpha=0.5, label="Rule-Based")
            except Exception:
                pass

        # Short-Trade-Marker auf der Equity-Kurve
        if closed_trades:
            eq_date_val = dict(zip(eq_df["date"].dt.date, eq_df["equity"]))
            for t in closed_trades:
                if getattr(t, "action", "") == "SHORT":
                    try:
                        edt = t.entry_date if isinstance(t.entry_date, datetime) else _to_datetime(t.entry_date)
                        eq_val = eq_date_val.get(edt.date(), None)
                        if eq_val is not None:
                            color = "#ff4444" if t.pnl_usd <= 0 else "#aaffaa"
                            ax1.scatter(edt, eq_val, color=color, s=15, zorder=5, alpha=0.8)
                    except Exception:
                        pass

        legend_patches = [mpatches.Patch(color=c, alpha=0.5, label=r.capitalize())
                          for r, c in REGIME_COLORS.items()]
        leg1 = ax1.legend(facecolor="#1e2733", labelcolor="white", framealpha=0.8, fontsize=8)
        ax1.add_artist(leg1)
        ax1.legend(handles=legend_patches, facecolor="#1e2733", labelcolor="white",
                   framealpha=0.8, fontsize=7, loc="lower right")
        ax1.set_title("ML v5.1 (Short-Filter + Inverse ETF) vs. ML v5 vs. Rule-Based",
                      color="white", fontsize=13, pad=8)
        ax1.set_ylabel("Portfolio (USD)", color="#888888", fontsize=9)
        plt.setp(ax1.get_xticklabels(), visible=False)

        # Panel 2: Regime-Wahrscheinlichkeiten (Stacked Area)
        if regime_df is not None and not regime_df.empty:
            rdf = regime_df.copy()
            rdf.index = pd.DatetimeIndex(rdf.index)
            # Auf Simulation-Zeitraum beschraenken
            rdf = rdf[(rdf.index >= eq_df["date"].min()) & (rdf.index <= eq_df["date"].max())]
            if not rdf.empty:
                ax2.stackplot(
                    rdf.index,
                    rdf["prob_bull"],
                    rdf["prob_sideways"],
                    rdf["prob_bear"],
                    rdf["prob_crash"],
                    colors=["#00cc66", "#ffcc00", "#ff6600", "#cc0000"],
                    alpha=0.75,
                    labels=["Bull", "Sideways", "Bear", "Crash"],
                )
                ax2.set_ylabel("Regime-Prob.", color="#888888", fontsize=8)
                ax2.set_ylim(0, 1)
                ax2.legend(facecolor="#1e2733", labelcolor="white",
                           fontsize=7, loc="upper left", ncol=4)
                plt.setp(ax2.get_xticklabels(), visible=False)

        # Panel 3: Drawdown
        eq = eq_df["equity"].values
        peak = np.maximum.accumulate(eq)
        dd   = (eq - peak) / peak * 100
        ax3.fill_between(eq_df["date"], dd, 0, color="#ff4444", alpha=0.5)
        ax3.set_ylabel("Drawdown %", color="#888888", fontsize=8)
        ax3.set_xlabel("Datum", color="#888888", fontsize=9)
        ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax3.xaxis.set_major_locator(mdates.YearLocator())
        plt.xticks(rotation=0)

        out = RESULTS_DIR / "ml_regime_chart.png"
        plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="#0d1117")
        plt.close(fig)
        _safe_print(f"  [ML-BT] Regime-Chart gespeichert: {out}")

    except ImportError:
        _safe_print("  [ML-BT] matplotlib nicht verfuegbar -> kein Chart")
    except Exception as e:
        _safe_print(f"  [ML-BT] Regime-Chart-Fehler: {e}")


def _save_monthly_heatmap(monthly_log: list[dict]) -> None:
    """Speichert monatliche Returns als Heatmap PNG."""
    if not monthly_log:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors

        df = pd.DataFrame(monthly_log)
        if df.empty or "year" not in df.columns:
            return

        pivot = df.pivot_table(values="return", index="year", columns="month", aggfunc="sum")
        pivot.columns = [
            ["Jan","Feb","Mrz","Apr","Mai","Jun","Jul","Aug","Sep","Okt","Nov","Dez"][m - 1]
            for m in pivot.columns
        ]

        fig, ax = plt.subplots(
            figsize=(max(8, len(pivot.columns) * 0.9), max(3, len(pivot) * 0.7)),
            facecolor="#0d1117"
        )
        ax.set_facecolor("#0d1117")

        vmax = max(abs(pivot.values[~np.isnan(pivot.values)]).max(), 1.0) if pivot.size > 0 else 5.0
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "rg", ["#cc2222", "#111111", "#22aa55"]
        )
        im = ax.imshow(pivot.values, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")

        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, color="#cccccc", fontsize=9)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index, color="#cccccc", fontsize=9)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

        for r in range(len(pivot.index)):
            for c in range(len(pivot.columns)):
                val = pivot.values[r, c]
                if not np.isnan(val):
                    ax.text(c, r, f"{val:+.1f}%", ha="center", va="center",
                            color="white", fontsize=8, fontweight="bold")

        plt.colorbar(im, ax=ax, label="Return %", shrink=0.8).ax.yaxis.label.set_color("#888888")
        ax.set_title("Monatliche Returns (%)", color="white", fontsize=13, pad=10)
        plt.tight_layout()

        out = RESULTS_DIR / "ml_monthly_returns.png"
        plt.savefig(out, dpi=130, bbox_inches="tight", facecolor="#0d1117")
        plt.close(fig)
        _safe_print(f"  [ML-BT] Heatmap gespeichert: {out}")

    except Exception as e:
        _safe_print(f"  [ML-BT] Heatmap-Fehler: {e}")


# ── Haupt-Funktion ───────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="ML-Backtest: WalkForwardModel + ATR-Stops"
    )
    parser.add_argument("--tickers", nargs="*",
                        help="Ticker-Liste. Default: DEFAULT_WATCHLIST")
    parser.add_argument("--tickers-file",
                        help="Datei mit Tickers (eine pro Zeile)")
    parser.add_argument("--start", default="2023-01-01",
                        help="Startdatum YYYY-MM-DD")
    parser.add_argument("--end", default=date.today().strftime("%Y-%m-%d"),
                        help="Enddatum YYYY-MM-DD")
    parser.add_argument("--capital", type=float, default=10_000.0,
                        help="Startkapital USD")
    parser.add_argument("--prefetch-only", action="store_true",
                        help="Nur Daten herunterladen")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    polygon_key = os.getenv("POLYGON_API_KEY", "")
    if not polygon_key:
        _safe_print("FEHLER: POLYGON_API_KEY nicht gesetzt.")
        sys.exit(1)

    # Ticker zusammenstellen
    tickers: list[str] = []
    if args.tickers_file:
        p = Path(args.tickers_file)
        if p.exists():
            tickers = [l.strip().upper() for l in p.read_text().splitlines()
                       if l.strip() and not l.startswith("#")]
    if args.tickers:
        tickers = [t.upper() for t in args.tickers]
    if not tickers:
        tickers = DEFAULT_WATCHLIST

    seen: set[str] = set()
    tickers = [t for t in tickers if not (t in seen or seen.add(t))]  # type: ignore[func-returns-value]

    # Phase 2.8.1: Inverse ETFs immer laden (als Bear/Crash-Hedge)
    for _inv in ["SH", "SQQQ"]:
        if _inv not in tickers:
            tickers.append(_inv)

    verbose = not args.quiet

    _safe_print("\n" + "=" * 66)
    _safe_print("  GAMEBREAKING ML-BACKTEST v5.1 (Phase 2.8.1 -- Short-Filter + Inverse ETF)")
    _safe_print(f"  Zeitraum:  {args.start} bis {args.end}")
    _safe_print(f"  Ticker:    {len(tickers)}")
    _safe_print(f"  Kapital:   ${args.capital:,.0f}")
    _safe_print(f"  Threshold: dynamisch per Fold (Floor: {SIGNAL_THRESHOLD})")
    _safe_print("=" * 66)

    # ── 1. Daten laden ───────────────────────────────────────────────────
    _safe_print("\n[1/7] Bars laden ...")
    ticker_bars, market_bars = load_all_bars(
        tickers, args.start, args.end, polygon_key, verbose
    )

    if args.prefetch_only:
        _safe_print("\n  --prefetch-only: Fertig. Daten gecacht.")
        return

    if not ticker_bars:
        _safe_print("FEHLER: Keine Bars geladen. API-Key und Netzwerk pruefen.")
        sys.exit(1)

    # ── 1b. Regime Detection ─────────────────────────────────────────────
    _safe_print("\n[2/7] Regime Detection (HMM) ...")
    regime_df: Optional[pd.DataFrame] = None
    try:
        rd = RegimeDetector(n_states=4, random_state=42)
        rd.fit(market_bars, ticker_bars, verbose=verbose)
        regime_df = rd.predict(market_bars, ticker_bars)
        rd.save("models/regime_detector.pkl")
        if verbose:
            regime_counts = regime_df["regime"].value_counts()
            _safe_print("  [Regime] Regime-Verteilung:")
            for r, cnt in regime_counts.items():
                pct = cnt / len(regime_df)
                _safe_print(f"           {r:<10}: {cnt:>5} Tage ({pct:.1%})")
    except Exception as e:
        _safe_print(f"  [Regime] WARN: Regime-Detektor fehlgeschlagen: {e}")
        _safe_print("  [Regime] -> Weiter ohne Regime-Filter")
        regime_df = None

    # ── 2. Feature Engineering ───────────────────────────────────────────
    _safe_print("\n[3/7] Feature Engineering ...")
    feature_df = build_features(ticker_bars, market_bars, regime_df=regime_df, verbose=verbose)

    if feature_df.empty:
        _safe_print("FEHLER: Keine Features generiert.")
        sys.exit(1)

    # ── 3. Walk-Forward Training (Long) ──────────────────────────────────
    _safe_print("\n[4/7] Walk-Forward ML Training (Long) ...")
    try:
        model, predictions_df = run_wf_training(feature_df, verbose=verbose)
    except ValueError as e:
        _safe_print(f"FEHLER beim Training: {e}")
        _safe_print("  -> Loesungen:")
        _safe_print("     1. Laengeren Zeitraum waehlen (--start 2022-01-01)")
        _safe_print("     2. Oder: --end auf heutiges Datum setzen (neueste Daten)")
        sys.exit(1)
    except Exception as e:
        _safe_print(f"FEHLER beim Training: {e}")
        traceback.print_exc()
        sys.exit(1)

    if predictions_df.empty:
        _safe_print("WARN: Keine Long-Predictions generiert.")
        _safe_print("  -> Zeitraum zu kurz? Mindestens 5 Monate Daten benoetigt.")
        sys.exit(0)

    model.print_fold_summary(predictions_df)

    # ── 3b. Short-Targets + Walk-Forward Training (Short) ────────────────
    _safe_print("\n[5/7] Walk-Forward ML Training (Short) ...")
    short_model:    Optional["WalkForwardModel"] = None
    short_preds_df: Optional[pd.DataFrame]       = None
    try:
        fe_short = FeatureEngineer()
        feature_df_short = fe_short.add_short_targets(feature_df.copy(), ticker_bars)
        short_model, short_preds_df = run_wf_training_short(
            feature_df_short, verbose=verbose
        )
        if short_model is not None and short_preds_df is not None and not short_preds_df.empty:
            short_model.print_fold_summary(short_preds_df)
            _safe_print(f"  [ML-Short] {len(short_preds_df)} Short-Predictions generiert.")
        else:
            _safe_print("  [ML-Short] Keine Short-Predictions -> uebersprungen.")
    except Exception as e:
        _safe_print(f"  [ML-Short] WARN: Short-Training fehlgeschlagen: {e}")
        short_model    = None
        short_preds_df = None

    # ── 4. Simulation ────────────────────────────────────────────────────
    _safe_print("\n[6/7] Tagesweise Simulation (Long + Short) ...")
    equity_log, monthly_log, closed_trades = run_simulation(
        predictions_df, ticker_bars, args.capital, verbose,
        model        = model,
        regime_df    = regime_df,
        short_model  = short_model,
        short_preds_df = short_preds_df,
    )

    # ── 5. Report ────────────────────────────────────────────────────────
    _safe_print("\n[7/7] Performance-Report ...")
    ml_metrics = compute_metrics(equity_log, closed_trades, args.capital)

    # Per-Regime Performance
    regime_stats = compute_regime_stats(equity_log, closed_trades)
    _print_regime_stats(regime_stats)
    _print_short_stats(closed_trades)

    rb_metrics: Optional[dict] = None
    rb_report = RESULTS_DIR / "report.json"
    if rb_report.exists():
        try:
            rb_raw = json.load(open(rb_report, encoding="utf-8"))
            # backtest_report.py speichert Metriken direkt als Top-Level-Objekt.
            # Schluessel-Normalisierung: sharpe_ratio -> sharpe etc.
            rb_metrics = {
                "total_return_pct": rb_raw.get("total_return_pct"),
                "cagr_pct":         rb_raw.get("cagr_pct"),
                "sharpe":           rb_raw.get("sharpe_ratio",  rb_raw.get("sharpe")),
                "sortino":          rb_raw.get("sortino_ratio", rb_raw.get("sortino")),
                "calmar":           rb_raw.get("calmar_ratio",  rb_raw.get("calmar")),
                "max_drawdown_pct": rb_raw.get("max_drawdown_pct"),
                "win_rate_pct":     rb_raw.get("win_rate_pct"),
                "profit_factor":    rb_raw.get("profit_factor"),
                "n_trades":         rb_raw.get("n_trades"),
                "avg_win_usd":      rb_raw.get("avg_win_usd"),
                "avg_loss_usd":     rb_raw.get("avg_loss_usd"),
                "avg_hold_days":    rb_raw.get("avg_hold_days"),
                "final_equity":     rb_raw.get("final_equity"),
            }
        except Exception:
            pass

    # Alte ML-Ergebnisse laden (v1) fuer 3-Way Vergleich
    old_ml_metrics: Optional[dict] = None
    old_ml_report = RESULTS_DIR / "ml_report.json"
    if old_ml_report.exists():
        try:
            old_raw = json.load(open(old_ml_report, encoding="utf-8"))
            old_ml_metrics = old_raw.get("ml_metrics")
        except Exception:
            pass

    _print_comparison(ml_metrics, rb_metrics, old_ml_metrics)

    save_report(
        ml_metrics     = ml_metrics,
        rb_metrics     = rb_metrics,
        old_ml_metrics = old_ml_metrics,
        regime_stats   = regime_stats,
        regime_df      = regime_df,
        equity_log     = equity_log,
        monthly_log    = monthly_log,
        closed_trades  = closed_trades,
        tickers       = tickers,
        start_date    = args.start,
        end_date      = args.end,
    )

    _safe_print(f"\n  Ergebnisse in: {RESULTS_DIR}/")
    _safe_print(f"  JSON:  {ML_REPORT_JSON.name}")
    _safe_print(f"  Chart: {ML_CHART_PNG.name}")
    _safe_print(f"  CSV:   {ML_TRADES_CSV.name}\n")


if __name__ == "__main__":
    main()
