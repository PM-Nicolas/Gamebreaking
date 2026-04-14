#!/usr/bin/env python3
"""
robustness_check.py  --  Robustness-Check fuer intraday_signal_model.py
========================================================================
Fuehrt vier Robustheitstests durch:

  1. Parameter-Sensitivitaet: Threshold-Offsets (-0.05 / -0.02 / 0 / +0.02 / +0.05)
  2. Zeitraum-Stabilitaet:   H1 (Jan-Sep 2024) vs. H2 (Okt 2024 - Marz 2026)
  3. Ticker-Abhaengigkeit:   Leave-One-Out fuer jeden Ticker
  4. Gesamt-Bewertung:       ROBUST / FRAGIL / OVERFITTING

Laufzeit: ~15-30 Minuten (4 Modell-Trainings + 9 Backtest-Laeufe)

Aufruf:
  python robustness_check.py
  python robustness_check.py --start 2024-01-01 --tickers AAPL TSLA NVDA AMD
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import time
import warnings
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Projekt-Import ─────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from intraday_signal_model import (
    IntradayWalkForwardModel,
    load_and_prepare_data,
    run_backtest,
    compute_position_size,
    _extract_dominant_regime,
    _extract_regime_probs,
    THRESHOLD_FLOOR,
    THRESHOLD_CEILING,
)

# ── Konstanten ─────────────────────────────────────────────────────────────────

DEFAULT_TICKERS = ["AAPL", "TSLA", "NVDA", "AMD"]
DEFAULT_START   = "2024-01-01"
DEFAULT_END     = date.today().strftime("%Y-%m-%d")
BAR_MINUTES     = 15
CAPITAL         = 10_000.0
RESULTS_DIR     = Path("backtest_results")
RESULTS_DIR.mkdir(exist_ok=True)

# Threshold-Offsets fuer Sensitivitaets-Test (Test 1)
THRESHOLD_OFFSETS = [-0.05, -0.02, 0.0, +0.02, +0.05]

# Erweiterte Offsets fuer Hochaufloesung-Scan (Test 4)
# Ziel: Win Rate 35-45% ohne Sharpe < 1.5
HIGH_THRESHOLD_OFFSETS = [+0.08, +0.10, +0.12, +0.15, +0.20]
SWEETSPOT_WR_MIN   = 0.35   # Ziel-Fenster untere Grenze
SWEETSPOT_WR_MAX   = 0.45   # Ziel-Fenster obere Grenze
SWEETSPOT_MIN_SHARPE = 1.5  # Mindest-Sharpe im Ziel-Fenster

# Zeitraum-Split
H1_END   = "2024-09-30"
H2_START = "2024-10-01"

# Robustheit-Schwellenwerte fuer Bewertung
ROBUST_MIN_SHARPE         = 0.5    # Alle Runs >= 0.5 Sharpe
FRAGILE_SHARPE_RANGE      = 2.5    # Max - Min Sharpe ueber alle Varianten
FRAGILE_HALFPERIOD_DIFF   = 2.0    # |H1 Sharpe - H2 Sharpe|
FRAGILE_TICKER_IMPACT     = 2.0    # Max Sharpe-Aenderung durch Ticker-Entfernung
OVERFIT_HALFPERIOD_RATIO  = 3.0    # H1/H2 oder H2/H1 Sharpe-Ratio
FRAGILE_MIN_WINRATE       = 0.15   # Win Rate unter 15% = fragil (Intraday: WR oft 20-30%)


# ── Hilfsfunktionen ─────────────────────────────────────────────────────────────

def _print_sep(char: str = "=", width: int = 70) -> None:
    print(char * width)


def _print_header(title: str, width: int = 70) -> None:
    _print_sep()
    pad = max(0, (width - len(title) - 2) // 2)
    print(f"{'=' * pad} {title} {'=' * pad}")
    _print_sep()


def _fmt(val, fmt: str = ".3f", na: str = "N/A") -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return na
    return format(val, fmt)


def _run_label(label: str, start_time: float) -> None:
    elapsed = time.time() - start_time
    print(f"\n  [{elapsed:5.1f}s] {label}")


def rederive_signals(
    predictions:   pd.DataFrame,
    model:         IntradayWalkForwardModel,
    threshold_offset: float,
    feature_df:    pd.DataFrame,
) -> pd.DataFrame:
    """
    Leitet Signale aus gespeicherten Wahrscheinlichkeiten neu ab,
    mit einem globalen Offset auf alle optimierten Thresholds.

    threshold_offset > 0  =>  strengere Filter  (weniger, aber sicherere Trades)
    threshold_offset < 0  =>  lockerere Filter  (mehr Trades, aber mehr Rauschen)
    """
    pred = predictions.copy()
    n    = len(pred)

    long_probs  = [
        pred.get("prob_4bar",  pd.Series(0.5, index=pred.index)).values,
        pred.get("prob_26bar", pd.Series(0.5, index=pred.index)).values,
        pred.get("prob_78bar", pd.Series(0.5, index=pred.index)).values,
    ]
    short_probs = [
        pred.get("short_prob_4bar",  pd.Series(0.5, index=pred.index)).values,
        pred.get("short_prob_26bar", pd.Series(0.5, index=pred.index)).values,
        pred.get("short_prob_78bar", pd.Series(0.5, index=pred.index)).values,
    ]

    new_signals    = np.full(n, "NEUTRAL", dtype=object)
    new_confidence = np.zeros(n)
    new_long_votes  = np.zeros(n, dtype=int)
    new_short_votes = np.zeros(n, dtype=int)
    new_pos_sizes  = np.zeros(n)

    fold_ids = pred.get("fold_idx", pd.Series(0, index=pred.index)).values
    unique_folds = np.unique(fold_ids)

    for fold_idx in unique_folds:
        fold_mask = fold_ids == fold_idx
        base_thresholds = model.optimal_thresholds.get(
            int(fold_idx), {"long": THRESHOLD_FLOOR, "short": THRESHOLD_FLOOR}
        )
        long_thr  = float(np.clip(
            base_thresholds["long"]  + threshold_offset,
            THRESHOLD_FLOOR, THRESHOLD_CEILING
        ))
        short_thr = float(np.clip(
            base_thresholds["short"] + threshold_offset,
            THRESHOLD_FLOOR, THRESHOLD_CEILING
        ))

        fold_indices = np.where(fold_mask)[0]

        for idx in fold_indices:
            lv = sum(1 for p in long_probs  if p[idx] > long_thr)
            sv = sum(1 for p in short_probs if p[idx] > short_thr)

            new_long_votes[idx]  = lv
            new_short_votes[idx] = sv

            if lv >= 2:
                conf_votes = [p[idx] for p in long_probs  if p[idx] > long_thr]
                new_signals[idx]    = "LONG"
                new_confidence[idx] = float(np.mean(conf_votes))
            elif sv >= 2:
                conf_votes = [p[idx] for p in short_probs if p[idx] > short_thr]
                new_signals[idx]    = "SHORT"
                new_confidence[idx] = float(np.mean(conf_votes))

    # Regime-Probs neu berechnen
    regime_probs_list = _extract_regime_probs(feature_df.loc[
        feature_df.index.isin(pred.index)
    ] if len(feature_df) == len(pred) else feature_df.iloc[:n])

    for i in range(n):
        new_pos_sizes[i] = compute_position_size(
            signal=str(new_signals[i]),
            confidence=float(new_confidence[i]),
            regime_probs=regime_probs_list[i] if i < len(regime_probs_list) else {},
        )

    pred["signal"]          = new_signals
    pred["confidence"]      = new_confidence
    pred["long_votes"]      = new_long_votes
    pred["short_votes"]     = new_short_votes
    pred["position_size_pct"] = new_pos_sizes
    return pred


def filter_predictions_by_date(
    predictions: pd.DataFrame,
    feature_df:  pd.DataFrame,
    start:       Optional[str] = None,
    end:         Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Filtert predictions und feature_df auf einen Datumsberereich."""
    pred = predictions.copy()
    feat = feature_df.copy()

    pred["timestamp"] = pd.to_datetime(pred["timestamp"])
    feat["timestamp"] = pd.to_datetime(feat["timestamp"])

    if start:
        s = pd.Timestamp(start)
        pred = pred[pred["timestamp"] >= s]
        feat = feat[feat["timestamp"] >= s]
    if end:
        e = pd.Timestamp(end) + pd.Timedelta(days=1)
        pred = pred[pred["timestamp"] < e]
        feat = feat[feat["timestamp"] < e]

    return pred.reset_index(drop=True), feat.reset_index(drop=True)


def metrics_summary(m: Dict) -> str:
    """Kompakte Einzeiler-Zusammenfassung eines Metrik-Dicts."""
    if not m:
        return "N/A (keine Trades)"
    return (
        f"Sharpe={_fmt(m.get('sharpe_ratio'), '+.2f')}  "
        f"Ret={_fmt(m.get('total_return_pct'), '+.1f')}%  "
        f"DD={_fmt(m.get('max_drawdown_pct'), '.1f')}%  "
        f"WR={_fmt(m.get('win_rate'), '.1%')}  "
        f"PF={_fmt(m.get('profit_factor'), '.2f')}  "
        f"N={m.get('n_trades', 0)}"
    )


# ── Robustness Tests ────────────────────────────────────────────────────────────

def test_threshold_sensitivity(
    base_predictions: pd.DataFrame,
    base_feature_df:  pd.DataFrame,
    model:            IntradayWalkForwardModel,
    capital:          float,
) -> List[Dict]:
    """
    Test 1: Laeuft den Backtest 5x mit verschiedenen Threshold-Offsets.
    Trainiert das Modell einmal, aendert nur die Entscheidungsschwellen.
    """
    print("\n" + "-" * 70)
    print("  TEST 1: PARAMETER-SENSITIVITAET  (Threshold-Offsets)")
    print("-" * 70)

    results = []
    for offset in THRESHOLD_OFFSETS:
        label = f"Offset {'+/-0.00' if offset == 0 else f'{offset:+.2f}'}"
        t0 = time.time()

        pred_modified = rederive_signals(
            predictions=base_predictions.copy(),
            model=model,
            threshold_offset=offset,
            feature_df=base_feature_df,
        )

        n_long    = (pred_modified["signal"] == "LONG").sum()
        n_short   = (pred_modified["signal"] == "SHORT").sum()
        n_neutral = (pred_modified["signal"] == "NEUTRAL").sum()

        metrics = run_backtest(
            predictions=pred_modified,
            feature_df=base_feature_df,
            capital=capital,
            bar_minutes=BAR_MINUTES,
            save_results=False,
        )
        elapsed = time.time() - t0

        row = {
            "label":       label,
            "offset":      offset,
            "n_long":      int(n_long),
            "n_short":     int(n_short),
            "n_neutral":   int(n_neutral),
            **metrics,
        }
        results.append(row)

        flag = "  <-- Basis" if offset == 0.0 else ""
        print(
            f"  {label}  "
            f"Signals={n_long+n_short:5d}  "
            f"{metrics_summary(metrics)}{flag}  [{elapsed:.1f}s]"
        )

    return results


def test_high_threshold_scan(
    base_predictions: pd.DataFrame,
    base_feature_df:  pd.DataFrame,
    model:            IntradayWalkForwardModel,
    capital:          float,
) -> List[Dict]:
    """
    Test 4: Hochaufloesung-Threshold-Scan mit Offsets +0.08 bis +0.20.

    Ziel: Win Rate 35-45% erreichen ohne dass Sharpe unter 1.5 faellt.
    Jeder Offset begrenzt Signal-Ausgabe auf nur sehr konfidente Bars.

    Gibt eine Liste von Ergebnis-Dicts zurueck, jedes mit:
      offset, n_signals, sharpe_ratio, total_return_pct, win_rate,
      profit_factor, n_trades, in_sweetspot (bool)
    """
    print("\n" + "-" * 70)
    print("  TEST 4: HOCHAUFLOESENDER THRESHOLD-SCAN")
    print(f"  Ziel: Win Rate {SWEETSPOT_WR_MIN:.0%}-{SWEETSPOT_WR_MAX:.0%} "
          f"bei Sharpe >= {SWEETSPOT_MIN_SHARPE:.1f}")
    print(f"  Offsets: {HIGH_THRESHOLD_OFFSETS}")
    print("-" * 70)

    # Alle Offsets: bisherige + neue (vollstaendiges Bild)
    all_offsets = THRESHOLD_OFFSETS + HIGH_THRESHOLD_OFFSETS
    results = []

    for offset in all_offsets:
        t0 = time.time()

        pred_modified = rederive_signals(
            predictions=base_predictions.copy(),
            model=model,
            threshold_offset=offset,
            feature_df=base_feature_df,
        )

        n_long    = int((pred_modified["signal"] == "LONG").sum())
        n_short   = int((pred_modified["signal"] == "SHORT").sum())
        n_signals = n_long + n_short

        metrics = run_backtest(
            predictions=pred_modified,
            feature_df=base_feature_df,
            capital=capital,
            bar_minutes=BAR_MINUTES,
            save_results=False,
        )
        elapsed = time.time() - t0

        wr      = metrics.get("win_rate", np.nan)
        sharpe  = metrics.get("sharpe_ratio", np.nan)
        in_sw   = (
            not np.isnan(wr) and not np.isnan(sharpe)
            and SWEETSPOT_WR_MIN <= wr <= SWEETSPOT_WR_MAX
            and sharpe >= SWEETSPOT_MIN_SHARPE
        )

        row = {
            "offset":            offset,
            "n_long":            n_long,
            "n_short":           n_short,
            "n_signals":         n_signals,
            "in_sweetspot":      in_sw,
            **metrics,
        }
        results.append(row)

        # Inline-Annotation
        tag = ""
        if in_sw:
            tag = "  <== SWEET SPOT"
        elif not np.isnan(wr) and wr >= SWEETSPOT_WR_MIN and not np.isnan(sharpe) and sharpe < SWEETSPOT_MIN_SHARPE:
            tag = "  [WR ok, Sharpe zu niedrig]"
        elif not np.isnan(wr) and wr > SWEETSPOT_WR_MAX:
            tag = "  [WR zu hoch -> zu wenig Trades]"
        elif offset == 0.0:
            tag = "  <-- Basis"

        print(
            f"  Offset {offset:+.2f}  "
            f"Sig={n_signals:5d}  "
            f"Sharpe={_fmt(sharpe, '+.3f')}  "
            f"Ret={_fmt(metrics.get('total_return_pct'), '+.1f')}%  "
            f"WR={_fmt(wr, '.1%')}  "
            f"PF={_fmt(metrics.get('profit_factor'), '.2f')}  "
            f"N={metrics.get('n_trades', 0)}"
            f"{tag}  [{elapsed:.1f}s]"
        )

    # Sweet-Spot-Analyse
    sweet_spots = [r for r in results if r.get("in_sweetspot")]
    print()
    if sweet_spots:
        # Bester Sweet-Spot nach Sharpe
        best = max(sweet_spots, key=lambda r: r.get("sharpe_ratio", -999))
        print(f"  SWEET SPOT gefunden: Offset {best['offset']:+.2f}")
        print(f"    Sharpe={_fmt(best.get('sharpe_ratio'), '+.3f')}  "
              f"Win Rate={_fmt(best.get('win_rate'), '.1%')}  "
              f"PF={_fmt(best.get('profit_factor'), '.2f')}  "
              f"Trades={best.get('n_trades', 0)}")
    else:
        # Naechster Kandidat: beste WR ohne Sharpe-Verletzung
        above_sharpe = [r for r in results
                        if not np.isnan(r.get("sharpe_ratio", np.nan))
                        and r.get("sharpe_ratio", 0) >= SWEETSPOT_MIN_SHARPE]
        if above_sharpe:
            closest = min(
                above_sharpe,
                key=lambda r: abs(r.get("win_rate", 0) - (SWEETSPOT_WR_MIN + SWEETSPOT_WR_MAX) / 2)
            )
            wr_cl = closest.get("win_rate", 0)
            print(f"  Kein Sweet Spot im Ziel-Fenster ({SWEETSPOT_WR_MIN:.0%}-{SWEETSPOT_WR_MAX:.0%}).")
            print(f"  Naechster Kandidat: Offset {closest['offset']:+.2f}  "
                  f"WR={_fmt(wr_cl, '.1%')}  "
                  f"Sharpe={_fmt(closest.get('sharpe_ratio'), '+.3f')}")
            if wr_cl < SWEETSPOT_WR_MIN:
                diff = SWEETSPOT_WR_MIN - wr_cl
                print(f"  -> Win Rate liegt {diff:.1%} unter dem Ziel-Fenster. "
                      "Noch hoeherer Offset noetig.")
            else:
                diff = wr_cl - SWEETSPOT_WR_MAX
                print(f"  -> Win Rate liegt {diff:.1%} ueber dem Ziel-Fenster. "
                      "Trades werden zu selten.")
        else:
            print(f"  Alle Offsets liefern Sharpe < {SWEETSPOT_MIN_SHARPE:.1f}. "
                  "Modell nicht robust genug fuer diese Filterstaerke.")

    return results


def test_period_stability(
    base_predictions: pd.DataFrame,
    base_feature_df:  pd.DataFrame,
    capital:          float,
) -> Tuple[Dict, Dict]:
    """
    Test 2: Teilt den OOS-Zeitraum in zwei Haelften und vergleicht Performance.
    Splitpunkt wird dynamisch als Mitte des tatsaechlichen Prediction-Zeitraums
    berechnet, da Walk-Forward-Training die ersten N Monate als Training nutzt
    und keine OOS-Predictions in diesem Zeitraum generiert.
    """
    # Tatsaechlichen OOS-Zeitraum bestimmen
    pred_ts = pd.to_datetime(base_predictions["timestamp"])
    oos_start = pred_ts.min()
    oos_end   = pred_ts.max()
    mid_ts    = oos_start + (oos_end - oos_start) / 2

    h1_start_str = oos_start.strftime("%Y-%m-%d")
    h1_end_str   = (mid_ts - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    h2_start_str = mid_ts.strftime("%Y-%m-%d")
    h2_end_str   = oos_end.strftime("%Y-%m-%d")

    print("\n" + "-" * 70)
    print(f"  TEST 2: ZEITRAUM-STABILITAET")
    print(f"  OOS-Zeitraum: {h1_start_str} - {h2_end_str}")
    print(f"  H1: {h1_start_str} - {h1_end_str}")
    print(f"  H2: {h2_start_str} - {h2_end_str}")
    print("-" * 70)

    # H1
    t0 = time.time()
    pred_h1, feat_h1 = filter_predictions_by_date(
        base_predictions, base_feature_df,
        start=h1_start_str, end=h1_end_str,
    )
    m_h1 = run_backtest(
        predictions=pred_h1,
        feature_df=feat_h1,
        capital=capital,
        bar_minutes=BAR_MINUTES,
        save_results=False,
    )
    print(f"  H1 ({h1_start_str} - {h1_end_str}):  {metrics_summary(m_h1)}  [{time.time()-t0:.1f}s]")

    # H2
    t0 = time.time()
    pred_h2, feat_h2 = filter_predictions_by_date(
        base_predictions, base_feature_df,
        start=h2_start_str, end=h2_end_str,
    )
    m_h2 = run_backtest(
        predictions=pred_h2,
        feature_df=feat_h2,
        capital=capital,
        bar_minutes=BAR_MINUTES,
        save_results=False,
    )
    print(f"  H2 ({h2_start_str} - {h2_end_str}):  {metrics_summary(m_h2)}  [{time.time()-t0:.1f}s]")

    # Labels fuer spaetere Tabelle zurueckgeben
    m_h1["_label"] = f"H1 {h1_start_str}-{h1_end_str}"
    m_h2["_label"] = f"H2 {h2_start_str}-{h2_end_str}"

    return m_h1, m_h2


def test_ticker_dependency(
    tickers:     List[str],
    start:       str,
    end:         str,
    capital:     float,
) -> List[Tuple[str, Dict]]:
    """
    Test 3: Trainiert und backtested jeweils mit einem Ticker weniger.
    Zeigt wie stark die Performance an einem einzelnen Ticker haengt.
    """
    print("\n" + "-" * 70)
    print("  TEST 3: TICKER-ABHAENGIGKEIT  (Leave-One-Out)")
    print("-" * 70)

    results = []
    for removed in tickers:
        subset = [t for t in tickers if t != removed]
        label  = f"ohne {removed}"
        t0     = time.time()
        print(f"\n  Trainiere  [{', '.join(subset)}] ...")

        try:
            feat_df = load_and_prepare_data(
                tickers=subset,
                start=start,
                end=end,
                bar_minutes=BAR_MINUTES,
            )

            if feat_df.empty:
                print(f"  FEHLER: Keine Daten fuer {subset}")
                results.append((label, {}))
                continue

            mdl = IntradayWalkForwardModel(
                n_train_months=9,
                n_val_months=2,
                bar_minutes=BAR_MINUTES,
                verbose=False,
            )
            preds = mdl.fit_predict(feat_df)

            metrics = run_backtest(
                predictions=preds,
                feature_df=feat_df,
                capital=capital,
                bar_minutes=BAR_MINUTES,
                save_results=False,
            )
            elapsed = time.time() - t0
            results.append((label, metrics))
            print(f"  {label:10s}  {metrics_summary(metrics)}  [{elapsed:.1f}s]")

        except Exception as e:
            print(f"  FEHLER bei {label}: {e}")
            results.append((label, {}))

    return results


# ── Bewertungslogik ─────────────────────────────────────────────────────────────

def evaluate_robustness(
    base_metrics:       Dict,
    threshold_results:  List[Dict],
    h1_metrics:         Dict,
    h2_metrics:         Dict,
    loo_results:        List[Tuple[str, Dict]],
    base_tickers:       List[str],
) -> Tuple[str, List[str]]:
    """
    Bewertet Gesamtrobustheit basierend auf allen Tests.

    Returns:
        (urteil: str, begruendungen: List[str])
    """
    issues    = []
    warnings_ = []

    # ── Test 1: Threshold-Sensitivitaet ─────────────────────────────────
    sharpes_thr = [
        r.get("sharpe_ratio", np.nan)
        for r in threshold_results
        if r.get("sharpe_ratio") is not None and not np.isnan(r.get("sharpe_ratio", np.nan))
    ]
    if len(sharpes_thr) >= 2:
        thr_range = max(sharpes_thr) - min(sharpes_thr)
        thr_min   = min(sharpes_thr)
        if thr_range > FRAGILE_SHARPE_RANGE:
            issues.append(
                f"[THR] Threshold-Sensitivitaet HOCH: Sharpe-Spanne {thr_range:.2f} "
                f"(>{FRAGILE_SHARPE_RANGE:.1f} = fragil)"
            )
        elif thr_range > 1.5:
            warnings_.append(
                f"[THR] Threshold-Sensitivitaet MAESSIG: Sharpe-Spanne {thr_range:.2f}"
            )
        if thr_min < 0:
            issues.append(
                f"[THR] Bei extremem Threshold negativer Sharpe ({thr_min:.2f}) -- "
                "Modell nicht robust gegenueber Kalibrierungsfehlern"
            )

    # Negative Sharpe bei -0.05 offset?
    for r in threshold_results:
        if r.get("offset", 999) == -0.05:
            if r.get("sharpe_ratio", 0) < 0:
                issues.append(
                    f"[THR] Lockerster Threshold (offset=-0.05) liefert negativen Sharpe -- "
                    "Signale bei niedrigem Threshold nicht profitabel"
                )

    # ── Test 2: Zeitraum-Stabilitaet ─────────────────────────────────────
    s_h1 = h1_metrics.get("sharpe_ratio", np.nan) if h1_metrics else np.nan
    s_h2 = h2_metrics.get("sharpe_ratio", np.nan) if h2_metrics else np.nan

    if not np.isnan(s_h1) and not np.isnan(s_h2):
        period_diff = abs(s_h1 - s_h2)
        if period_diff > FRAGILE_HALFPERIOD_DIFF:
            issues.append(
                f"[PERIOD] Zeitraum-Instabilitaet: H1 Sharpe={s_h1:.2f} vs "
                f"H2 Sharpe={s_h2:.2f} (Diff={period_diff:.2f})"
            )
        elif period_diff > 1.0:
            warnings_.append(
                f"[PERIOD] Maessige Zeitraum-Asymmetrie: H1={s_h1:.2f}, H2={s_h2:.2f}"
            )

        # Overfitting-Signal: eine Periode sehr gut, andere sehr schlecht
        if s_h1 > 0 and s_h2 < 0:
            ratio = abs(s_h1 / max(abs(s_h2), 0.01))
            if ratio > OVERFIT_HALFPERIOD_RATIO:
                issues.append(
                    f"[OVERFIT] H1 profitabel (Sharpe {s_h1:.2f}) aber H2 negativ "
                    f"({s_h2:.2f}) -- OVERFITTING-Verdacht"
                )
        elif s_h2 > 0 and s_h1 < 0:
            issues.append(
                f"[OVERFIT] H2 profitabel (Sharpe {s_h2:.2f}) aber H1 negativ "
                f"({s_h1:.2f}) -- Regime-Wandel oder Overfitting"
            )

        if s_h1 < 0 and s_h2 < 0:
            issues.append(
                f"[PERIOD] Beide Haelften negativ: H1={s_h1:.2f}, H2={s_h2:.2f}"
            )

    # ── Test 3: Ticker-Abhaengigkeit ──────────────────────────────────────
    base_sharpe = base_metrics.get("sharpe_ratio", np.nan) if base_metrics else np.nan
    if not np.isnan(base_sharpe):
        for label, m in loo_results:
            if not m:
                continue
            s = m.get("sharpe_ratio", np.nan)
            if np.isnan(s):
                continue
            delta = abs(base_sharpe - s)
            if delta > FRAGILE_TICKER_IMPACT:
                issues.append(
                    f"[TICKER] Entfernen von {label.replace('ohne ', '')} "
                    f"aendert Sharpe um {delta:.2f} "
                    f"({base_sharpe:.2f} -> {s:.2f}) -- TICKER-ABHAENGIGKEIT"
                )
            elif delta > 1.0:
                warnings_.append(
                    f"[TICKER] {label}: Sharpe-Aenderung {delta:.2f} "
                    f"({base_sharpe:.2f} -> {s:.2f}) -- maessige Abhaengigkeit"
                )

    # ── Gesamtbewertung ───────────────────────────────────────────────────
    base_s = base_metrics.get("sharpe_ratio", 0) if base_metrics else 0
    base_wr = base_metrics.get("win_rate", 0) if base_metrics else 0
    base_pf = base_metrics.get("profit_factor", 0) if base_metrics else 0

    overfitting_signals = sum(1 for i in issues if "[OVERFIT]" in i)
    fragil_signals      = sum(1 for i in issues if any(t in i for t in ["[THR]", "[PERIOD]", "[TICKER]"]))

    # Bewertungsmatrix
    if overfitting_signals >= 1:
        verdict = "OVERFITTING"
    elif len(issues) >= 3 or (len(issues) >= 2 and base_s < 0.5):
        verdict = "FRAGIL"
    elif len(issues) >= 1 or len(warnings_) >= 3:
        verdict = "MAESSIG ROBUST"
    elif base_s >= 1.0 and base_wr >= FRAGILE_MIN_WINRATE and base_pf >= 1.5:
        if len(warnings_) == 0:
            verdict = "ROBUST"
        else:
            verdict = "WEITGEHEND ROBUST"
    else:
        verdict = "FRAGIL"

    findings = issues + warnings_
    if not findings:
        findings = ["Keine signifikanten Schwachstellen gefunden."]

    return verdict, findings


# ── Ausgabe-Tabellen ────────────────────────────────────────────────────────────

def print_threshold_table(results: List[Dict]) -> None:
    """Formatierte Tabelle fuer Threshold-Sensitivitaet."""
    print("\n  Threshold-Sensitivitaet:")
    header = (
        f"  {'Offset':>10} | {'Signale':>8} | "
        f"{'Sharpe':>8} | {'Return':>8} | "
        f"{'Max-DD':>8} | {'WinRate':>8} | "
        f"{'PF':>6} | {'Trades':>7}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    for r in results:
        off   = r.get("offset", 0)
        n_sig = r.get("n_long", 0) + r.get("n_short", 0)
        sha   = r.get("sharpe_ratio", np.nan)
        ret   = r.get("total_return_pct", np.nan)
        dd    = r.get("max_drawdown_pct", np.nan)
        wr    = r.get("win_rate", np.nan)
        pf    = r.get("profit_factor", np.nan)
        n     = r.get("n_trades", 0)
        mark  = " <-- Basis" if off == 0.0 else ""

        print(
            f"  {off:>+10.2f} | {n_sig:>8d} | "
            f"{_fmt(sha, '+.3f'):>8} | {_fmt(ret, '+.1f'):>8} | "
            f"{_fmt(dd, '.1f'):>8} | {_fmt(wr, '.1%'):>8} | "
            f"{_fmt(pf, '.2f'):>6} | {n:>7}{mark}"
        )


def print_high_threshold_table(results: List[Dict]) -> None:
    """Formatierte Tabelle fuer den Hochaufloesung-Threshold-Scan."""
    print("\n  Hochaufloesung-Threshold-Scan (Test 4):")
    print(f"  Ziel-Fenster: WR {SWEETSPOT_WR_MIN:.0%}-{SWEETSPOT_WR_MAX:.0%}  "
          f"Mindest-Sharpe: {SWEETSPOT_MIN_SHARPE:.1f}")
    header = (
        f"  {'Offset':>8} | {'Signale':>8} | "
        f"{'Sharpe':>8} | {'Return':>8} | "
        f"{'WinRate':>8} | {'PF':>6} | {'Trades':>7} | Bewertung"
    )
    print(header)
    print("  " + "-" * (len(header)))

    for r in results:
        off    = r.get("offset", 0)
        n_sig  = r.get("n_signals", r.get("n_long", 0) + r.get("n_short", 0))
        sha    = r.get("sharpe_ratio", np.nan)
        ret    = r.get("total_return_pct", np.nan)
        wr     = r.get("win_rate", np.nan)
        pf     = r.get("profit_factor", np.nan)
        n      = r.get("n_trades", 0)
        in_sw  = r.get("in_sweetspot", False)

        # Bewertungs-Tag
        if in_sw:
            tag = "[SWEET SPOT]"
        elif off == 0.0:
            tag = "[Basis]"
        elif not np.isnan(sha) and sha < SWEETSPOT_MIN_SHARPE:
            tag = "[Sharpe zu niedrig]"
        elif not np.isnan(wr) and wr > SWEETSPOT_WR_MAX:
            tag = "[WR ueber Ziel]"
        elif not np.isnan(wr) and wr >= SWEETSPOT_WR_MIN:
            tag = "[WR im Ziel]"
        else:
            tag = ""

        # Trennlinie zwischen alten und neuen Offsets
        if off == HIGH_THRESHOLD_OFFSETS[0]:
            print("  " + "." * (len(header) - 2))

        print(
            f"  {off:>+8.2f} | {n_sig:>8d} | "
            f"{_fmt(sha, '+.3f'):>8} | {_fmt(ret, '+.1f'):>8} | "
            f"{_fmt(wr, '.1%'):>8} | {_fmt(pf, '.2f'):>6} | {n:>7} | {tag}"
        )


def print_period_table(h1: Dict, h2: Dict) -> None:
    """Formatierte Tabelle fuer Zeitraum-Stabilitaet."""
    print("\n  Zeitraum-Stabilitaet:")
    header = (
        f"  {'Periode':>22} | "
        f"{'Sharpe':>8} | {'Return':>8} | "
        f"{'Max-DD':>8} | {'WinRate':>8} | "
        f"{'PF':>6} | {'Trades':>7}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    for label, m in [(f"H1 {DEFAULT_START}-{H1_END}", h1),
                     (f"H2 {H2_START}-{DEFAULT_END}", h2)]:
        if not m:
            print(f"  {label:>22} | {'N/A':>8}")
            continue
        print(
            f"  {label:>22} | "
            f"{_fmt(m.get('sharpe_ratio'), '+.3f'):>8} | "
            f"{_fmt(m.get('total_return_pct'), '+.1f'):>8} | "
            f"{_fmt(m.get('max_drawdown_pct'), '.1f'):>8} | "
            f"{_fmt(m.get('win_rate'), '.1%'):>8} | "
            f"{_fmt(m.get('profit_factor'), '.2f'):>6} | "
            f"{m.get('n_trades', 0):>7}"
        )


def print_ticker_table(
    loo_results:    List[Tuple[str, Dict]],
    base_metrics:   Dict,
    all_tickers:    List[str],
) -> None:
    """Formatierte Tabelle fuer Ticker-Abhaengigkeit."""
    print("\n  Ticker-Abhaengigkeit (Leave-One-Out):")
    header = (
        f"  {'Konfiguration':>20} | "
        f"{'Sharpe':>8} | {'Return':>8} | "
        f"{'Max-DD':>8} | {'WinRate':>8} | "
        f"{'PF':>6} | {'Trades':>7} | {'DeltaSharpe':>11}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    base_s = base_metrics.get("sharpe_ratio", 0) if base_metrics else 0

    # Basis-Zeile
    bm = base_metrics or {}
    print(
        f"  {'Alle Ticker':>20} | "
        f"{_fmt(bm.get('sharpe_ratio'), '+.3f'):>8} | "
        f"{_fmt(bm.get('total_return_pct'), '+.1f'):>8} | "
        f"{_fmt(bm.get('max_drawdown_pct'), '.1f'):>8} | "
        f"{_fmt(bm.get('win_rate'), '.1%'):>8} | "
        f"{_fmt(bm.get('profit_factor'), '.2f'):>6} | "
        f"{bm.get('n_trades', 0):>7} | "
        f"{'--':>11}"
    )

    for label, m in loo_results:
        if not m:
            print(f"  {label:>20} | {'N/A':>8}")
            continue
        s     = m.get("sharpe_ratio", np.nan)
        delta = s - base_s if not np.isnan(s) else np.nan
        print(
            f"  {label:>20} | "
            f"{_fmt(s, '+.3f'):>8} | "
            f"{_fmt(m.get('total_return_pct'), '+.1f'):>8} | "
            f"{_fmt(m.get('max_drawdown_pct'), '.1f'):>8} | "
            f"{_fmt(m.get('win_rate'), '.1%'):>8} | "
            f"{_fmt(m.get('profit_factor'), '.2f'):>6} | "
            f"{m.get('n_trades', 0):>7} | "
            f"{_fmt(delta, '+.3f'):>11}"
        )


def print_summary_table(
    base_metrics:      Dict,
    threshold_results: List[Dict],
    h1_metrics:        Dict,
    h2_metrics:        Dict,
    loo_results:       List[Tuple[str, Dict]],
    verdict:           str,
    findings:          List[str],
) -> None:
    """Druckt die finale Zusammenfassungs-Tabelle."""
    _print_header("ROBUSTNESS-CHECK ZUSAMMENFASSUNG")

    # Alle Sharpe-Werte sammeln
    all_sharpes = []
    if base_metrics:
        all_sharpes.append(("Basis (alle)", base_metrics.get("sharpe_ratio", np.nan)))
    for r in threshold_results:
        all_sharpes.append((r["label"], r.get("sharpe_ratio", np.nan)))
    if h1_metrics:
        all_sharpes.append(("H1", h1_metrics.get("sharpe_ratio", np.nan)))
    if h2_metrics:
        all_sharpes.append(("H2", h2_metrics.get("sharpe_ratio", np.nan)))
    for label, m in loo_results:
        if m:
            all_sharpes.append((label, m.get("sharpe_ratio", np.nan)))

    print("\n  Alle Sharpe-Werte im Ueberblick:")
    print(f"  {'Konfiguration':<28} {'Sharpe':>8}")
    print("  " + "-" * 38)
    for label, s in all_sharpes:
        marker = ""
        if not np.isnan(s):
            if s >= 2.0:   marker = "  *** stark"
            elif s >= 1.0: marker = "  ** gut"
            elif s >= 0.5: marker = "  * akzeptabel"
            elif s < 0:    marker = "  !!! negativ"
        print(f"  {label:<28} {_fmt(s, '+.3f'):>8}{marker}")

    # Sharpe-Stabilitaet
    valid_sharpes = [s for _, s in all_sharpes if not np.isnan(s)]
    if valid_sharpes:
        print(f"\n  Sharpe-Statistik: Min={min(valid_sharpes):+.3f}  "
              f"Max={max(valid_sharpes):+.3f}  "
              f"Mean={np.mean(valid_sharpes):+.3f}  "
              f"Std={np.std(valid_sharpes):.3f}")

    # Urteil
    print("\n" + "-" * 70)
    verdict_map = {
        "ROBUST":            "[OK]   ROBUST",
        "WEITGEHEND ROBUST": "[~]    WEITGEHEND ROBUST",
        "MAESSIG ROBUST":    "[?]    MAESSIG ROBUST",
        "FRAGIL":            "[WARN] FRAGIL",
        "OVERFITTING":       "[!!!]  OVERFITTING",
    }
    urteil_str = verdict_map.get(verdict, verdict)
    print(f"\n  GESAMTURTEIL:  {urteil_str}")
    print()
    print("  Begruendungen:")
    for i, f in enumerate(findings, 1):
        print(f"    {i:>2}. {f}")
    print()
    _print_sep()


def save_results_json(
    base_metrics:      Dict,
    threshold_results: List[Dict],
    h1_metrics:        Dict,
    h2_metrics:        Dict,
    loo_results:       List[Tuple[str, Dict]],
    verdict:           str,
    findings:          List[str],
    high_thr_results:  Optional[List[Dict]] = None,
) -> None:
    """Speichert alle Ergebnisse als JSON."""
    import json

    def _make_serializable(obj):
        if isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float64)):
            return None if np.isnan(obj) else float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: _make_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_make_serializable(x) for x in obj]
        if isinstance(obj, tuple):
            return [_make_serializable(x) for x in obj]
        return obj

    # Sweet-Spot-Zusammenfassung fuer JSON
    sweet_spots = [r for r in (high_thr_results or []) if r.get("in_sweetspot")]
    best_sweet = (
        max(sweet_spots, key=lambda r: r.get("sharpe_ratio", -999))
        if sweet_spots else None
    )

    report = {
        "run_date":           date.today().isoformat(),
        "verdict":            verdict,
        "findings":           findings,
        "base_metrics":       _make_serializable(base_metrics),
        "threshold_results":  _make_serializable(threshold_results),
        "h1_metrics":         _make_serializable(h1_metrics),
        "h2_metrics":         _make_serializable(h2_metrics),
        "loo_results": [
            {"label": l, "metrics": _make_serializable(m)}
            for l, m in loo_results
        ],
        "high_threshold_scan": _make_serializable(high_thr_results or []),
        "sweet_spot": _make_serializable(best_sweet),
        "sweet_spot_config": {
            "wr_min":    SWEETSPOT_WR_MIN,
            "wr_max":    SWEETSPOT_WR_MAX,
            "min_sharpe": SWEETSPOT_MIN_SHARPE,
        },
    }

    out = RESULTS_DIR / "robustness_report.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n  Ergebnisse gespeichert: {out}")


# ── Entry Point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Robustness-Check fuer LightGBM Intraday Signal-Modell"
    )
    parser.add_argument("--tickers", nargs="*", default=DEFAULT_TICKERS)
    parser.add_argument("--start",   default=DEFAULT_START)
    parser.add_argument("--end",     default=DEFAULT_END)
    parser.add_argument("--capital", type=float, default=CAPITAL)
    parser.add_argument(
        "--skip-loo", action="store_true",
        help="Ticker-Abhaengigkeits-Test ueberspringen (spart ~60% Zeit)"
    )
    args = parser.parse_args()

    total_start = time.time()

    _print_header("ROBUSTNESS-CHECK  --  LightGBM Intraday Signal-Modell")
    print(f"\n  Tickers:  {args.tickers}")
    print(f"  Periode:  {args.start} - {args.end}")
    print(f"  Kapital:  {args.capital:.0f}")
    print(f"  H1-Ende:  {H1_END}   H2-Start: {H2_START}")
    print(f"  LOO-Test: {'UEBERSPRUNGEN (--skip-loo)' if args.skip_loo else 'AKTIV'}")
    print()

    # ── Schritt 1: Daten einmal laden ─────────────────────────────────────
    print("  [1/5] Lade Basisdaten ...")
    t0 = time.time()
    base_feature_df = load_and_prepare_data(
        tickers=args.tickers,
        start=args.start,
        end=args.end,
        bar_minutes=BAR_MINUTES,
    )

    if base_feature_df.empty:
        print("  FEHLER: Keine Daten geladen. Bitte API-Keys pruefen.")
        sys.exit(1)

    print(f"  Daten geladen: {len(base_feature_df)} Bars  [{time.time()-t0:.1f}s]")

    # ── Schritt 2: Basis-Modell trainieren ────────────────────────────────
    print("\n  [2/5] Trainiere Basis-Modell ...")
    t0 = time.time()
    base_model = IntradayWalkForwardModel(
        n_train_months=9,
        n_val_months=2,
        bar_minutes=BAR_MINUTES,
        verbose=False,
    )
    base_predictions = base_model.fit_predict(base_feature_df)
    print(f"  Basis-Training: {len(base_predictions)} Predictions  [{time.time()-t0:.1f}s]")

    # Basis-Backtest
    print("\n  [3/5] Basis-Backtest ...")
    t0 = time.time()
    base_metrics = run_backtest(
        predictions=base_predictions,
        feature_df=base_feature_df,
        capital=args.capital,
        bar_minutes=BAR_MINUTES,
        save_results=False,
    )
    print(f"  Basis: {metrics_summary(base_metrics)}  [{time.time()-t0:.1f}s]")

    # ── Test 1: Threshold-Sensitivitaet ────────────────────────────────────
    print("\n  [4/5] Robustness-Tests ...")
    threshold_results = test_threshold_sensitivity(
        base_predictions=base_predictions,
        base_feature_df=base_feature_df,
        model=base_model,
        capital=args.capital,
    )

    # ── Test 2: Zeitraum-Stabilitaet ───────────────────────────────────────
    h1_metrics, h2_metrics = test_period_stability(
        base_predictions=base_predictions,
        base_feature_df=base_feature_df,
        capital=args.capital,
    )

    # ── Test 3: Ticker-Abhaengigkeit ───────────────────────────────────────
    loo_results: List[Tuple[str, Dict]] = []
    if not args.skip_loo:
        print("\n  [5/6] Ticker-Abhaengigkeits-Test ...")
        loo_results = test_ticker_dependency(
            tickers=args.tickers,
            start=args.start,
            end=args.end,
            capital=args.capital,
        )
    else:
        print("\n  [5/6] Ticker-Abhaengigkeits-Test: UEBERSPRUNGEN")

    # ── Test 4: Hochaufloesung-Threshold-Scan ─────────────────────────────
    print("\n  [6/6] Hochaufloesung-Threshold-Scan ...")
    high_thr_results = test_high_threshold_scan(
        base_predictions=base_predictions,
        base_feature_df=base_feature_df,
        model=base_model,
        capital=args.capital,
    )

    # ── Detailtabellen ─────────────────────────────────────────────────────
    _print_header("DETAIL-ERGEBNISSE")
    print_threshold_table(threshold_results)
    print_period_table(h1_metrics, h2_metrics)
    if loo_results:
        print_ticker_table(loo_results, base_metrics, args.tickers)
    print_high_threshold_table(high_thr_results)

    # ── Bewertung ──────────────────────────────────────────────────────────
    verdict, findings = evaluate_robustness(
        base_metrics=base_metrics,
        threshold_results=threshold_results,
        h1_metrics=h1_metrics,
        h2_metrics=h2_metrics,
        loo_results=loo_results,
        base_tickers=args.tickers,
    )

    # ── Zusammenfassung ────────────────────────────────────────────────────
    print_summary_table(
        base_metrics=base_metrics,
        threshold_results=threshold_results,
        h1_metrics=h1_metrics,
        h2_metrics=h2_metrics,
        loo_results=loo_results,
        verdict=verdict,
        findings=findings,
    )

    # ── Ergebnisse speichern ───────────────────────────────────────────────
    save_results_json(
        base_metrics=base_metrics,
        threshold_results=threshold_results,
        h1_metrics=h1_metrics,
        h2_metrics=h2_metrics,
        loo_results=loo_results,
        verdict=verdict,
        findings=findings,
        high_thr_results=high_thr_results,
    )

    total_elapsed = time.time() - total_start
    print(f"\n  Gesamtlaufzeit: {total_elapsed/60:.1f} Minuten")


if __name__ == "__main__":
    main()
