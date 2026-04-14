#!/usr/bin/env python3
"""
voting_comparison.py  --  Voting-Threshold Vergleich (1/3 vs 2/3 vs 3/3)
=========================================================================
Trainiert das LightGBM Intraday-Modell EINMAL, dann werden die gespeicherten
long_votes / short_votes genutzt um drei Voting-Modi nachtraeglich anzuwenden:

  1/3 (Majority-Low):  Signal wenn >= 1 Modell zustimmt  -> mehr Trades, niedrigere Praezision
  2/3 (Standard):      Signal wenn >= 2 Modelle zustimmen -> aktuelles Produktions-Setting
  3/3 (Consensus):     Signal wenn alle 3 Modelle zustimmen -> wenige Trades, hoechste Praezision

Die Ergebnisse werden als Vergleichstabelle ausgegeben.

Benoetigt: intraday_signal_model.py im gleichen Verzeichnis
Aendert keinerlei bestehende Dateien.

Usage:
  python voting_comparison.py
  python voting_comparison.py --start 2024-01-01 --capital 10000
"""

from __future__ import annotations

import sys
import warnings
from typing import Dict, List

import numpy as np
import pandas as pd

# ── Imports aus intraday_signal_model.py ─────────────────────────────────────

try:
    from intraday_signal_model import (
        IntradayWalkForwardModel,
        load_and_prepare_data,
        run_backtest,
        compute_position_size,
        _safe_print,
        REGIME_MULTIPLIER,
    )
except ImportError as e:
    print(f"FEHLER: intraday_signal_model.py nicht gefunden oder unvollstaendig: {e}")
    sys.exit(1)

# ── Konfiguration ─────────────────────────────────────────────────────────────

TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMD", "TSLA", "AMZN", "GOOGL", "META",
    "XOM", "WMT", "UNH",
    "BTC-USD", "ETH-USD", "SOL-USD", "ADA-USD", "XRP-USD",
]
START_DATE  = "2024-01-01"
BAR_MINUTES = 15
CAPITAL     = 10_000.0

VOTING_MODES = [
    (1, "1/3  (Majority-Low)"),
    (2, "2/3  (Standard)    "),
    (3, "3/3  (Consensus)   "),
]

# ── Hilfsfunktionen ───────────────────────────────────────────────────────────

def _regime_str_to_dict(regime: str) -> Dict[str, float]:
    """
    Konvertiert dominanten Regime-String in Probability-Dict.
    Wird fuer compute_position_size benoetigt wenn Signale neu abgeleitet werden.
    """
    valid = {"bull", "bear", "sideways", "crash"}
    probs = {"bull": 0.0, "bear": 0.0, "sideways": 0.0, "crash": 0.0}
    r = str(regime).lower()
    if r in valid:
        probs[r] = 1.0
    else:
        probs["sideways"] = 1.0
    return probs


def apply_voting_threshold(
    predictions_raw: pd.DataFrame,
    threshold: int,
) -> pd.DataFrame:
    """
    Wendet einen neuen Voting-Threshold auf die gespeicherten Rohprobs an.

    Die Predictions-DataFrame aus fit_predict() enthaelt:
      - long_votes  (0-3): Anzahl Long-Modelle ueber Threshold
      - short_votes (0-3): Anzahl Short-Modelle ueber Threshold
      - confidence:        Avg-Prob der zustimmenden Modelle (unveraendert)
      - regime:            Dominant-Regime-String

    Neu abgeleitet:
      - signal:            LONG / SHORT / NEUTRAL basierend auf threshold
      - position_size_pct: Neuberechnung via compute_position_size

    Aendert die Original-DataFrame NICHT (copy).
    """
    df = predictions_raw.copy()

    long_votes  = df["long_votes"].values.astype(int)
    short_votes = df["short_votes"].values.astype(int)
    confidence  = df["confidence"].values.astype(float)
    symbols     = df["symbol"].values
    regimes     = df.get("regime", pd.Series(["sideways"] * len(df))).values

    # Signal aus Votes ableiten
    signals = np.where(
        long_votes  >= threshold, "LONG",
        np.where(short_votes >= threshold, "SHORT", "NEUTRAL"),
    )

    # Confidence fuer neu aktivierte Signale (die bei threshold=2 NEUTRAL waren):
    # Nutze direkt die gespeicherte Confidence -- sie repraesentiert die Modell-
    # Wahrscheinlichkeit unabhaengig vom Voting-Threshold.
    # Fuer NEUTRAL-Zeilen ist confidence=0; wir setzen 0.5 als Fallback damit
    # compute_position_size eine sinnvolle Groesse zurueckgibt.
    effective_conf = np.where(
        confidence > 0.0,
        confidence,
        np.where(signals != "NEUTRAL", 0.62, 0.0),  # konservativer Fallback
    )

    # Positionsgroessen neu berechnen
    pos_sizes = np.array([
        compute_position_size(
            signal       = signals[i],
            confidence   = float(effective_conf[i]),
            regime_probs = _regime_str_to_dict(regimes[i]),
            symbol       = str(symbols[i]),
        )
        for i in range(len(signals))
    ])

    df["signal"]           = signals
    df["position_size_pct"] = pos_sizes
    return df


def format_table_row(
    label:  str,
    metrics: Dict,
    is_header: bool = False,
) -> str:
    """Formatiert eine Tabellenzeile."""
    if is_header:
        return (
            f"  {'Voting-Modus':<22}  {'Sharpe':>8}  {'Return':>9}  "
            f"{'Drawdown':>10}  {'WinRate':>8}  {'PF':>6}  {'Trades':>7}"
        )
    return (
        f"  {label:<22}  "
        f"{metrics['sharpe_ratio']:>+8.3f}  "
        f"{metrics['total_return_pct']:>+8.2f}%  "
        f"{metrics['max_drawdown_pct']:>+9.2f}%  "
        f"{metrics['win_rate']*100:>7.1f}%  "
        f"{metrics['profit_factor']:>6.3f}  "
        f"{metrics['n_trades']:>7}"
    )


# ── Haupt-Logik ───────────────────────────────────────────────────────────────

def main():
    import argparse
    from datetime import date

    parser = argparse.ArgumentParser(
        description="Voting-Threshold Vergleich: 1/3 vs 2/3 vs 3/3"
    )
    parser.add_argument("--start",   default=START_DATE)
    parser.add_argument("--end",     default=date.today().strftime("%Y-%m-%d"))
    parser.add_argument("--capital", type=float, default=CAPITAL)
    parser.add_argument(
        "--tickers", nargs="*", default=TICKERS,
        help="Ticker-Liste (Default: 16 Ticker)"
    )
    args = parser.parse_args()

    _safe_print(f"\n{'='*70}")
    _safe_print(f"  Voting-Threshold Vergleich  --  1/3 vs 2/3 vs 3/3")
    _safe_print(f"  Ticker:  {args.tickers}")
    _safe_print(f"  Periode: {args.start} - {args.end}")
    _safe_print(f"  Kapital: {args.capital:.0f}")
    _safe_print(f"{'='*70}\n")

    # ── Schritt 1: Daten einmalig laden ──────────────────────────────────────
    _safe_print("[Voting] Schritt 1/3: Lade Daten ...")
    feature_df = load_and_prepare_data(
        tickers     = args.tickers,
        start       = args.start,
        end         = args.end,
        bar_minutes = BAR_MINUTES,
    )

    if feature_df.empty:
        _safe_print("FEHLER: Keine Daten geladen. API-Keys pruefen.")
        sys.exit(1)

    # ── Schritt 2: Modell einmalig trainieren ────────────────────────────────
    _safe_print("\n[Voting] Schritt 2/3: Walk-Forward Training (einmalig) ...")
    model = IntradayWalkForwardModel(
        n_train_months  = 9,
        n_val_months    = 2,
        bar_minutes     = BAR_MINUTES,
        verbose         = True,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        predictions_raw = model.fit_predict(feature_df)

    if predictions_raw.empty:
        _safe_print("FEHLER: fit_predict gab leeres DataFrame zurueck.")
        sys.exit(1)

    # Sicherstellen dass long_votes / short_votes vorhanden sind
    if "long_votes" not in predictions_raw.columns:
        _safe_print("FEHLER: 'long_votes' fehlt in Predictions -- "
                    "intraday_signal_model.py zu alt?")
        sys.exit(1)

    vote_dist = predictions_raw["long_votes"].value_counts().sort_index()
    _safe_print(f"\n[Voting] Long-Vote-Verteilung (gesamt):")
    for votes, count in vote_dist.items():
        _safe_print(f"  {votes}/3 Stimmen: {count:>8} Bars")

    # ── Schritt 3: Backtest fuer jeden Voting-Modus ──────────────────────────
    _safe_print("\n[Voting] Schritt 3/3: Backtest fuer 3 Voting-Modi ...")

    results: Dict[int, Dict] = {}

    for threshold, label in VOTING_MODES:
        _safe_print(f"\n  -- Voting-Modus: {label.strip()} (threshold={threshold}) --")

        preds_adjusted = apply_voting_threshold(predictions_raw, threshold)

        n_long    = int((preds_adjusted["signal"] == "LONG").sum())
        n_short   = int((preds_adjusted["signal"] == "SHORT").sum())
        n_neutral = int((preds_adjusted["signal"] == "NEUTRAL").sum())
        _safe_print(f"     Signale: {n_long}L / {n_short}S / {n_neutral}N")

        metrics = run_backtest(
            predictions  = preds_adjusted,
            feature_df   = feature_df,
            capital      = args.capital,
            bar_minutes  = BAR_MINUTES,
            save_results = False,   # nicht ueberschreiben
        )

        results[threshold] = metrics

    # ── Ergebnis-Tabelle ─────────────────────────────────────────────────────
    _safe_print(f"\n\n{'='*70}")
    _safe_print(f"  VOTING-VERGLEICH -- ERGEBNISTABELLE")
    _safe_print(f"{'='*70}")
    _safe_print(format_table_row("", {}, is_header=True))
    _safe_print(f"  {'-'*66}")

    for threshold, label in VOTING_MODES:
        m = results[threshold]
        marker = "  <-- Produktion" if threshold == 2 else ""
        _safe_print(format_table_row(label, m) + marker)

    _safe_print(f"{'='*70}")

    # Delta-Zeilen: 1/3 vs 2/3 und 3/3 vs 2/3
    base = results[2]
    _safe_print(f"\n  Delta gegenueber 2/3 (Produktion):")
    for threshold, label in [(1, "1/3"), (3, "3/3")]:
        m = results[threshold]
        d_sharpe = m["sharpe_ratio"]     - base["sharpe_ratio"]
        d_ret    = m["total_return_pct"] - base["total_return_pct"]
        d_dd     = m["max_drawdown_pct"] - base["max_drawdown_pct"]
        d_wr     = (m["win_rate"] - base["win_rate"]) * 100
        d_pf     = m["profit_factor"]    - base["profit_factor"]
        d_tr     = m["n_trades"]         - base["n_trades"]
        _safe_print(
            f"  {label}:  Sharpe {d_sharpe:+.3f}  "
            f"Return {d_ret:+.2f}%  "
            f"DD {d_dd:+.2f}%  "
            f"WinRate {d_wr:+.1f}pp  "
            f"PF {d_pf:+.3f}  "
            f"Trades {d_tr:+d}"
        )

    _safe_print(f"\n  Endkapital:")
    for threshold, label in VOTING_MODES:
        m = results[threshold]
        _safe_print(f"  {label.strip():<22}  {m['final_equity']:>10.2f} EUR  "
                    f"({m['total_return_pct']:+.2f}%)")

    _safe_print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
