#!/usr/bin/env python3
"""
auto_retrain.py  --  Automatisches monatliches RL Re-Training
=============================================================
Stufe 4: Auto Re-Training (Champion-Challenger Prinzip)

Ablauf:
  1. Laedt die letzten 3 Jahre Marktdaten (Polygon / Yahoo)
  2. Trainiert neuen PPO-Agenten (500k Timesteps, 3 Seeds)
  3. Validiert auf den letzten 3 Monaten
  4. Uebernimmt neue Policy NUR wenn Val-Sharpe > aktuelle Val-Sharpe
  5. Archiviert altes Modell in models/archive/
  6. Loggt alles in logs/retrain_history.json

Windows Task Scheduler (erster Samstag jedes Monats, 02:00 Uhr):
  schtasks /create /tn "Gamebreaking_RL_Retrain" /tr "python C:\\Gamebreaking\\auto_retrain.py" /sc monthly /d SAT /mo first /st 02:00

Aufruf:
  python auto_retrain.py                    # Standard Re-Training
  python auto_retrain.py --force            # Erzwinge Uebernahme
  python auto_retrain.py --dry-run          # Nur trainieren, nicht uebernehmen
  python auto_retrain.py --scheduler-setup  # Windows Task Scheduler einrichten
"""

from __future__ import annotations

import os
import sys
import json
import shutil
import argparse
import traceback
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import numpy as np
import pandas as pd

from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, str(Path(__file__).parent))

from backtest_ml import (
    load_all_bars, build_features, _safe_print, RESULTS_DIR, DEFAULT_WATCHLIST,
)
from regime_detector import RegimeDetector
from rl_agent import (
    WalkForwardRL, _eval_sharpe, MODELS_DIR, LOGS_DIR,
    DEFAULT_N_TIMESTEPS, TRAIN_YEARS,
)
from trading_env import MultiTickerTradingEnv

# ── Konfiguration ────────────────────────────────────────────────────────────

RETRAIN_TIMESTEPS   = 500_000
RETRAIN_SEEDS       = 3
VAL_MONTHS          = 3        # Validierung auf letzte 3 Monate
ARCHIVE_DIR         = MODELS_DIR / "archive"
RETRAIN_LOG         = LOGS_DIR / "retrain_history.json"

ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)


# ── Retrain-History ──────────────────────────────────────────────────────────

def _load_history() -> List[Dict]:
    if RETRAIN_LOG.exists():
        try:
            return json.loads(RETRAIN_LOG.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def _save_history(history: List[Dict]) -> None:
    RETRAIN_LOG.write_text(
        json.dumps(history, indent=2, default=str), encoding="utf-8"
    )


# ── Champion Val-Sharpe laden ────────────────────────────────────────────────

def _get_champion_sharpe() -> float:
    """Liest die Val-Sharpe des aktuellen Produktionsmodells aus dem letzten Report."""
    report_path = RESULTS_DIR / "rl_report.json"
    if not report_path.exists():
        return -np.inf

    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        folds = report.get("fold_reports", [])
        if not folds:
            return -np.inf
        # Letzter Fold = aktuellstes Modell
        return float(folds[-1].get("val_sharpe", -np.inf))
    except Exception:
        return -np.inf


# ── Modelle archivieren ─────────────────────────────────────────────────────

def _archive_current_models(timestamp: str) -> Path:
    """Verschiebt aktuelle Modelle in Archive-Unterordner."""
    archive_sub = ARCHIVE_DIR / timestamp
    archive_sub.mkdir(parents=True, exist_ok=True)

    for f in MODELS_DIR.glob("rl_agent_fold_*.zip"):
        shutil.copy2(f, archive_sub / f.name)
    for f in MODELS_DIR.glob("rl_vecnorm_fold_*.pkl"):
        shutil.copy2(f, archive_sub / f.name)

    _safe_print(f"  [Archive] Modelle gesichert in {archive_sub}")
    return archive_sub


# ── Haupt-Retraining ────────────────────────────────────────────────────────

def retrain(
    force:   bool = False,
    dry_run: bool = False,
    verbose: bool = True,
) -> Dict:
    """
    Fuehrt ein komplettes RL Re-Training durch.

    Returns: Ergebnis-Dict mit champion_sharpe, challenger_sharpe, adopted
    """
    polygon_key = os.getenv("POLYGON_API_KEY", "")
    if not polygon_key:
        _safe_print("FEHLER: POLYGON_API_KEY nicht gesetzt.")
        sys.exit(1)

    now = datetime.now()
    timestamp = now.strftime("%Y%m%d_%H%M%S")

    # Zeitraum: letzte 3 Jahre + 3 Monate Validation
    end_date = date.today()
    start_date = date(end_date.year - TRAIN_YEARS, end_date.month, 1)
    val_start = end_date - timedelta(days=VAL_MONTHS * 30)

    _safe_print("\n" + "=" * 66)
    _safe_print("  GAMEBREAKING RL AUTO-RETRAIN (Stufe 4)")
    _safe_print(f"  Zeitpunkt:  {now.strftime('%Y-%m-%d %H:%M:%S')}")
    _safe_print(f"  Trainings-Zeitraum: {start_date} bis {end_date}")
    _safe_print(f"  Validation: {val_start} bis {end_date}")
    _safe_print(f"  Timesteps: {RETRAIN_TIMESTEPS:,}  |  Seeds: {RETRAIN_SEEDS}")
    _safe_print("=" * 66)

    # Champion-Sharpe
    champion_sharpe = _get_champion_sharpe()
    _safe_print(f"\n  Champion Val-Sharpe: {champion_sharpe:.3f}")

    # Tickers
    tickers = list(DEFAULT_WATCHLIST)
    for inv in ["SH", "SQQQ"]:
        if inv not in tickers:
            tickers.append(inv)

    # 1. Daten laden
    _safe_print("\n[1/4] Bars laden ...")
    ticker_bars, market_bars = load_all_bars(
        tickers, str(start_date), str(end_date), polygon_key, verbose
    )
    if not ticker_bars:
        _safe_print("FEHLER: Keine Bars geladen.")
        return {"error": "no_bars"}

    # 2. Regime Detection
    _safe_print("\n[2/4] Regime Detection ...")
    regime_df = None
    try:
        rd = RegimeDetector(n_states=4, random_state=42)
        rd.fit(market_bars, ticker_bars, verbose=verbose)
        regime_df = rd.predict(market_bars, ticker_bars)
    except Exception as e:
        _safe_print(f"  WARN: {e}")

    # 3. Feature Engineering
    _safe_print("\n[3/4] Feature Engineering ...")
    feature_df = build_features(ticker_bars, market_bars, regime_df=regime_df,
                                 verbose=verbose)
    if feature_df.empty:
        _safe_print("FEHLER: Keine Features.")
        return {"error": "no_features"}

    # 4. RL Training
    _safe_print("\n[4/4] RL Walk-Forward Training (Challenger) ...")
    available_tickers = [t for t in tickers if t in ticker_bars]

    start_year = start_date.year
    end_year = end_date.year

    wf_rl = WalkForwardRL(
        tickers         = available_tickers,
        feature_df      = feature_df,
        ticker_bars     = ticker_bars,
        start_year      = start_year,
        end_year        = end_year,
        initial_capital = 10_000.0,
        n_timesteps     = RETRAIN_TIMESTEPS,
        n_seeds         = RETRAIN_SEEDS,
        verbose         = verbose,
    )

    try:
        report = wf_rl.run()
    except Exception as e:
        _safe_print(f"FEHLER beim Training: {e}")
        traceback.print_exc()
        return {"error": str(e)}

    # Challenger Val-Sharpe: Durchschnitt der letzten 2 Folds
    fold_reports = report.get("fold_reports", [])
    if len(fold_reports) >= 2:
        challenger_sharpe = np.mean([
            fr["val_sharpe"] for fr in fold_reports[-2:]
        ])
    elif fold_reports:
        challenger_sharpe = fold_reports[-1]["val_sharpe"]
    else:
        challenger_sharpe = -np.inf

    _safe_print(f"\n  Champion  Val-Sharpe: {champion_sharpe:.3f}")
    _safe_print(f"  Challenger Val-Sharpe: {challenger_sharpe:.3f}")

    # Champion-Challenger Entscheidung
    adopted = False
    if dry_run:
        _safe_print("  [DRY-RUN] Keine Uebernahme.")
    elif force:
        _safe_print("  [FORCE] Uebernahme erzwungen.")
        adopted = True
    elif challenger_sharpe > champion_sharpe:
        _safe_print("  ✓ Challenger BESSER -> Uebernahme!")
        adopted = True
    else:
        _safe_print("  ✗ Champion bleibt aktiv (Challenger nicht besser).")

    if adopted:
        _archive_current_models(timestamp)
        # Neue Modelle sind bereits in models/ gespeichert durch WalkForwardRL.run()
        _safe_print("  Neue Policy ist jetzt aktiv.")
    elif not dry_run and challenger_sharpe <= champion_sharpe:
        # Challenger-Modelle wieder entfernen, alte wiederherstellen
        # (WalkForwardRL.run() hat sie ueberschrieben)
        # Letztes Archiv wiederherstellen falls vorhanden
        _safe_print("  Stelle Champion-Modelle wieder her ...")
        _archive_current_models(f"{timestamp}_rejected")
        # Finde das letzte gute Archiv
        archives = sorted([
            d for d in ARCHIVE_DIR.iterdir()
            if d.is_dir() and not d.name.endswith("_rejected")
        ])
        if archives:
            last_good = archives[-1]
            for f in last_good.glob("*.zip"):
                shutil.copy2(f, MODELS_DIR / f.name)
            for f in last_good.glob("*.pkl"):
                shutil.copy2(f, MODELS_DIR / f.name)
            _safe_print(f"  Champion wiederhergestellt aus {last_good.name}")

    # Log-Eintrag
    result = {
        "timestamp":         now.isoformat(),
        "train_period":      f"{start_date} bis {end_date}",
        "val_period":        f"{val_start} bis {end_date}",
        "champion_sharpe":   round(float(champion_sharpe), 3),
        "challenger_sharpe": round(float(challenger_sharpe), 3),
        "adopted":           adopted,
        "n_folds":           len(fold_reports),
        "fold_sharpes":      [fr["val_sharpe"] for fr in fold_reports],
        "force":             force,
        "dry_run":           dry_run,
    }

    history = _load_history()
    history.append(result)
    _save_history(history)

    _safe_print(f"\n  Log gespeichert: {RETRAIN_LOG}")
    _safe_print("=" * 66 + "\n")

    return result


# ── Windows Task Scheduler Setup ─────────────────────────────────────────────

def setup_scheduler() -> None:
    """Generiert und zeigt den Windows Task Scheduler Befehl."""
    script_path = Path(__file__).resolve()
    python_path = sys.executable

    cmd = (
        f'schtasks /create /tn "Gamebreaking_RL_Retrain" '
        f'/tr "{python_path} {script_path}" '
        f'/sc monthly /d SAT /mo first /st 02:00 '
        f'/rl HIGHEST /f'
    )

    _safe_print("\n" + "=" * 66)
    _safe_print("  WINDOWS TASK SCHEDULER SETUP")
    _safe_print("=" * 66)
    _safe_print("\n  Folgenden Befehl als Administrator ausfuehren:\n")
    _safe_print(f"  {cmd}")
    _safe_print("\n  Task-Name: Gamebreaking_RL_Retrain")
    _safe_print("  Zeitplan:  Erster Samstag jedes Monats, 02:00 Uhr")
    _safe_print(f"  Skript:    {script_path}")
    _safe_print(f"  Python:    {python_path}")
    _safe_print("\n  Zum Entfernen:")
    _safe_print('  schtasks /delete /tn "Gamebreaking_RL_Retrain" /f')
    _safe_print("\n  Status pruefen:")
    _safe_print('  schtasks /query /tn "Gamebreaking_RL_Retrain"')
    _safe_print("=" * 66 + "\n")


# ── CLI ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gamebreaking RL Auto-Retrain (Stufe 4)"
    )
    parser.add_argument("--force", action="store_true",
                        help="Erzwinge Uebernahme der neuen Policy")
    parser.add_argument("--dry-run", action="store_true",
                        help="Nur trainieren, nicht uebernehmen")
    parser.add_argument("--scheduler-setup", action="store_true",
                        help="Windows Task Scheduler Befehl anzeigen")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if args.scheduler_setup:
        setup_scheduler()
        return

    result = retrain(
        force   = args.force,
        dry_run = args.dry_run,
        verbose = not args.quiet,
    )

    if result.get("adopted"):
        _safe_print("  ERGEBNIS: Neue Policy uebernommen.")
    elif result.get("error"):
        _safe_print(f"  ERGEBNIS: Fehler - {result['error']}")
    else:
        _safe_print("  ERGEBNIS: Champion bleibt aktiv.")


if __name__ == "__main__":
    main()
