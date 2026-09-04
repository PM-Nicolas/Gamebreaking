#!/usr/bin/env python3
"""
rl_seed_ensemble.py -- Seed-Auswahl vs. Median-Seed vs. Ensemble pro Fold
=========================================================================
Liest backtest_results/rl_fold_<k>_seed<j>_oos.json (Env-Equity je Seed) und
rl_report_folds_<k>.json (welcher Seed per In-Sample-Validation gewaehlt wurde)
und vergleicht je Fold den OOS-Sharpe (Env-Sim, ohne Harness-Kosten):

  * gewaehlter Seed (Val-bester)      -- was das System tatsaechlich nutzt
  * Median ueber die Seeds            -- "typischer" Seed
  * bester / schlechtester Seed       -- Streuung
  * Ensemble = Kapital gleich auf alle Seeds verteilt (Mittel der Tagesrenditen)
  * SPY B&H im gleichen Fenster (yfinance)

Usage: python rl_seed_ensemble.py
Output: backtest_results/rl_seed_ensemble.json + Konsole
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

import honest_eval as he

RESULTS_DIR = Path("backtest_results")


def _sharpe(r: pd.Series) -> float:
    r = r.dropna()
    return float(r.mean() / r.std() * np.sqrt(252)) if len(r) > 2 and r.std() > 0 else 0.0


def main() -> None:
    folds: Dict[int, Dict[int, pd.Series]] = {}
    for fp in RESULTS_DIR.glob("rl_fold_*_seed*_oos.json"):
        m = re.match(r"rl_fold_(-?\d+)_seed(\d+)_oos\.json", fp.name)
        if not m:
            continue
        k, j = int(m.group(1)), int(m.group(2))
        d = json.load(open(fp, encoding="utf-8"))
        idx = pd.to_datetime([e["date"] for e in d["log"]])
        folds.setdefault(k, {})[j] = pd.Series([float(e["equity"]) for e in d["log"]], index=idx)

    rows: List[Dict] = []
    for k in sorted(folds):
        seeds = folds[k]
        rets = pd.DataFrame({j: eq.pct_change() for j, eq in seeds.items()}).dropna(how="all")
        sh = {j: _sharpe(rets[j]) for j in rets.columns}
        ens_r = rets.mean(axis=1)
        chosen = None
        rp = RESULTS_DIR / f"rl_report_folds_{k}.json"
        if rp.exists():
            fr = next((f for f in json.load(open(rp, encoding="utf-8"))["fold_reports"] if f["fold"] == k), {})
            so = [d for d in fr.get("seed_oos", []) if isinstance(d.get("val_sharpe"), (int, float))]
            if so:
                chosen = max(so, key=lambda d: d["val_sharpe"])["seed_idx"]
        t0, t1 = rets.index[0], rets.index[-1]
        spy = he.load_daily(["SPY"], (t0 - pd.Timedelta(days=5)).strftime("%Y-%m-%d"),
                            (t1 + pd.Timedelta(days=1)).strftime("%Y-%m-%d"), refresh=False)["SPY"]["close"]
        spy_r = spy.pct_change().reindex(rets.index).dropna()
        vals = list(sh.values())
        rows.append({
            "fold": k, "test_year": t0.year, "n_seeds": len(sh),
            "chosen_seed": chosen, "chosen_sharpe": round(sh[chosen], 2) if chosen in sh else None,
            "chosen_rank": (sorted(vals, reverse=True).index(sh[chosen]) + 1) if chosen in sh else None,
            "median_sharpe": round(float(np.median(vals)), 2),
            "min_sharpe": round(min(vals), 2), "max_sharpe": round(max(vals), 2),
            "ensemble_sharpe": round(_sharpe(ens_r), 2),
            "ensemble_ret_pct": round(float((1 + ens_r).prod() - 1) * 100, 1),
            "spy_sharpe": round(_sharpe(spy_r), 2),
            "spy_ret_pct": round(float((1 + spy_r).prod() - 1) * 100, 1),
            "n_seeds_beat_spy": int(sum(v > _sharpe(spy_r) for v in vals)),
        })

    he._p(f"{'Fold':>4} {'Jahr':>4} | {'gewaehlt':>8} {'Rang':>4} | {'Median':>6} {'Min':>6} {'Max':>6} | "
          f"{'Ensemble':>8} {'Ens ret':>7} | {'SPY':>5} {'SPY ret':>7} | {'Seeds>SPY':>9}")
    for r in rows:
        he._p(f"{r['fold']:>4} {r['test_year']:>4} | {str(r['chosen_sharpe']):>8} {str(r['chosen_rank']):>4} | "
              f"{r['median_sharpe']:6.2f} {r['min_sharpe']:6.2f} {r['max_sharpe']:6.2f} | "
              f"{r['ensemble_sharpe']:8.2f} {r['ensemble_ret_pct']:6.1f}% | {r['spy_sharpe']:5.2f} {r['spy_ret_pct']:6.1f}% | "
              f"{r['n_seeds_beat_spy']:>4}/{r['n_seeds']}")
    if rows:
        ch = [r["chosen_sharpe"] for r in rows if r["chosen_sharpe"] is not None]
        he._p(f"\nMedian ueber Folds: gewaehlt {np.median(ch):.2f} | Median-Seed "
              f"{np.median([r['median_sharpe'] for r in rows]):.2f} | Ensemble "
              f"{np.median([r['ensemble_sharpe'] for r in rows]):.2f} | SPY {np.median([r['spy_sharpe'] for r in rows]):.2f}")
        he._p(f"Rang des gewaehlten Seeds (1=bester OOS): {[r['chosen_rank'] for r in rows]}  "
              f"(Zufall: mittlerer Rang {(rows[0]['n_seeds'] + 1) / 2:.1f})")
        he._p(f"Folds, in denen Ensemble > SPY: {sum(r['ensemble_sharpe'] > r['spy_sharpe'] for r in rows)}/{len(rows)}; "
              f"gewaehlter Seed > SPY: {sum((r['chosen_sharpe'] or -9) > r['spy_sharpe'] for r in rows)}/{len(rows)}")
    with open(RESULTS_DIR / "rl_seed_ensemble.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
