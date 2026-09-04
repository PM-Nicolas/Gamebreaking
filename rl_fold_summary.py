#!/usr/bin/env python3
"""
rl_fold_summary.py -- Gesamttabelle aller bewerteten RL-Folds
==============================================================
Liest backtest_results/rl_honest_eval_fold_<k>.json (Harness-Bewertung) und
backtest_results/rl_report_folds_<k>.json (Val-Sharpe, OOS pro Seed) und
druckt/speichert eine Uebersicht plus die Entscheidungsregel:

  * >= 3 Folds bestehen alle 6 Checks
  * kein Fold mit Harness-Sharpe (Lag 1) < 0
  * Fold 2022 (Fold 4) nicht schlechter als Universum-EW (Sharpe)

Usage: python rl_fold_summary.py [--min-pass 3]
Output: backtest_results/rl_fold_summary.json + .md
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np

RESULTS_DIR = Path("backtest_results")


def load_folds() -> List[Dict]:
    rows = []
    for fp in RESULTS_DIR.glob("rl_honest_eval_fold_*.json"):
        m = re.match(r"rl_honest_eval_fold_(-?\d+)\.json", fp.name)
        if not m:
            continue
        k = int(m.group(1))
        ev = json.load(open(fp, encoding="utf-8"))
        res = ev["results"]
        uni_key = next((n for n in res if n.startswith("Universum")), None)
        rl1 = res.get("RL Harness (Lag 1, Kosten)", {})
        rl0 = res.get("RL Harness (Lag 0, Kosten)", {})
        rl2 = res.get("RL Harness (Lag 2, Kosten)", {})
        spy = res.get("SPY Buy&Hold", {})
        uni = res.get(uni_key, {}) if uni_key else {}
        row = {
            "fold": k, "test_start": ev["test_start"], "test_end": ev["test_end"],
            "test_year": int(ev["test_start"][:4]), "n_days": ev["n_days"],
            "rl_ret": rl1.get("total_return_pct"), "rl_sharpe": rl1.get("sharpe"),
            "rl_mdd": rl1.get("max_dd_pct"), "rl_beta": rl1.get("beta_spy"),
            "rl_sharpe_lag0": rl0.get("sharpe"), "rl_sharpe_lag2": rl2.get("sharpe"),
            "spy_ret": spy.get("total_return_pct"), "spy_sharpe": spy.get("sharpe"),
            "spy_mdd": spy.get("max_dd_pct"),
            "uni_ret": uni.get("total_return_pct"), "uni_sharpe": uni.get("sharpe"),
            "uni_mdd": uni.get("max_dd_pct"),
            "p_gt_spy": ev.get("bootstrap_vs_spy", ev.get("bootstrap", {})).get("p_sharpe_gt_spy"),
            "p_gt_uni": ev.get("bootstrap_vs_universe", {}).get("p_sharpe_gt_spy"),
            "slip25_vs_uni": ev["cost_shocks"].get("slip 25bps", {}).get("sharpe_vs_uni"),
            "checks_passed": int(sum(bool(v) for v in ev["checks"].values())),
            "checks_total": len(ev["checks"]), "passed": bool(ev["passed"]),
            "turnover_x": ev.get("turnover_x"), "generated": ev.get("generated"),
        }
        rp = RESULTS_DIR / f"rl_report_folds_{k}.json"
        if rp.exists():
            rep = json.load(open(rp, encoding="utf-8"))
            fr = next((f for f in rep.get("fold_reports", []) if f["fold"] == k), {})
            row["val_sharpe"] = fr.get("val_sharpe")
            row["oos_sharpe_env"] = fr.get("oos_sharpe")
            so = fr.get("seed_oos") or []
            if so:
                oos = [d["oos_sharpe"] for d in so]
                vals = [d["val_sharpe"] for d in so if isinstance(d.get("val_sharpe"), (int, float))]
                row["seed_oos_min"] = round(min(oos), 2)
                row["seed_oos_med"] = round(float(np.median(oos)), 2)
                row["seed_oos_max"] = round(max(oos), 2)
                row["seed_oos_n_pos"] = int(sum(o > 0 for o in oos))
                row["seed_n"] = len(oos)
                if len(vals) == len(oos) and len(oos) >= 3:
                    row["val_oos_spearman"] = round(float(np.corrcoef(
                        np.argsort(np.argsort(vals)), np.argsort(np.argsort(oos)))[0, 1]), 2)
                best = max(so, key=lambda d: (d.get("val_sharpe") if isinstance(d.get("val_sharpe"), (int, float)) else -9))
                row["best_val_seed_oos_rank"] = int(sorted(oos, reverse=True).index(best["oos_sharpe"]) + 1)
        rows.append(row)
    return sorted(rows, key=lambda r: r["fold"])


def fmt(v, w=6, d=2):
    if v is None:
        return " " * (w - 3) + "n/a"
    return f"{v:{w}.{d}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-pass", type=int, default=3)
    args = ap.parse_args()
    rows = load_folds()
    if not rows:
        print("Keine rl_honest_eval_fold_*.json gefunden.")
        return

    lines = []
    lines.append(f"{'Fold':>4} {'Jahr':>4} {'Tage':>4} | {'RL ret':>7} {'Shp':>5} {'MDD':>6} {'Beta':>5} | "
                 f"{'SPY ret':>7} {'Shp':>5} | {'Uni ret':>7} {'Shp':>5} {'MDD':>6} | "
                 f"{'P>SPY':>5} {'P>Uni':>5} {'s25':>5} | {'Chk':>3} | {'Val':>5} {'SeedOOS min/med/max':>19} {'+':>2} {'rk':>2}")
    for r in rows:
        so = (f"{fmt(r.get('seed_oos_min'),5)}/{fmt(r.get('seed_oos_med'),5)}/{fmt(r.get('seed_oos_max'),5)}"
              if r.get("seed_n") else " " * 17 + "--")
        lines.append(
            f"{r['fold']:>4} {r['test_year']:>4} {r['n_days']:>4} | {fmt(r['rl_ret'],7,1)} {fmt(r['rl_sharpe'],5)} "
            f"{fmt(r['rl_mdd'],6,1)} {fmt(r['rl_beta'],5)} | {fmt(r['spy_ret'],7,1)} {fmt(r['spy_sharpe'],5)} | "
            f"{fmt(r['uni_ret'],7,1)} {fmt(r['uni_sharpe'],5)} {fmt(r['uni_mdd'],6,1)} | "
            f"{fmt(r['p_gt_spy'],5)} {fmt(r['p_gt_uni'],5)} {fmt(r['slip25_vs_uni'],5)} | "
            f"{r['checks_passed']}/{r['checks_total']} | {fmt(r.get('val_sharpe'),5)} {so:>19} "
            f"{str(r.get('seed_oos_n_pos', '-')):>2} {str(r.get('best_val_seed_oos_rank', '-')):>2}")

    # Aggregat
    n = len(rows)
    n_pass = sum(r["passed"] for r in rows)
    n_neg = sum(1 for r in rows if (r["rl_sharpe"] or 0) < 0)
    n_beat_spy = sum(1 for r in rows if (r["rl_sharpe"] or -9) > (r["spy_sharpe"] or 9))
    n_beat_uni = sum(1 for r in rows if (r["rl_sharpe"] or -9) > (r["uni_sharpe"] or 9))
    f2022 = next((r for r in rows if r["test_year"] == 2022), None)
    rule = {
        "n_folds": n, "n_passed": n_pass, "n_negative_sharpe": n_neg,
        "n_beat_spy_sharpe": n_beat_spy, "n_beat_universe_sharpe": n_beat_uni,
        "fold_2022_evaluated": f2022 is not None,
        "fold_2022_not_worse_than_universe": (f2022 is not None and
                                             (f2022["rl_sharpe"] or -9) >= (f2022["uni_sharpe"] or 9)),
        "median_rl_sharpe": round(float(np.median([r["rl_sharpe"] for r in rows if r["rl_sharpe"] is not None])), 2),
        "median_spy_sharpe": round(float(np.median([r["spy_sharpe"] for r in rows if r["spy_sharpe"] is not None])), 2),
        "median_uni_sharpe": round(float(np.median([r["uni_sharpe"] for r in rows if r["uni_sharpe"] is not None])), 2),
    }
    rule["decision_ok"] = (n_pass >= args.min_pass and n_neg == 0 and rule["fold_2022_not_worse_than_universe"])

    lines.append("")
    lines.append(f"Folds: {n}  bestanden: {n_pass}  Sharpe<0: {n_neg}  Sharpe>SPY: {n_beat_spy}/{n}  "
                 f"Sharpe>Universum: {n_beat_uni}/{n}")
    lines.append(f"Median Sharpe RL / SPY / Universum: {rule['median_rl_sharpe']} / {rule['median_spy_sharpe']} / {rule['median_uni_sharpe']}")
    lines.append(f"Regel (>= {args.min_pass} bestanden, keiner < 0, 2022 >= Universum): "
                 f"{'ERFUELLT' if rule['decision_ok'] else 'NICHT erfuellt'}"
                 + ("" if f2022 else "  [Fold 2022 noch nicht bewertet]"))
    lines.append("Spalten: P>SPY/P>Uni = Bootstrap-Wahrscheinlichkeit; s25 = Sharpe-Diff zu Universum bei 25 bps; "
                 "Chk = bestandene Checks; Val = In-Sample-Val-Sharpe des gewaehlten Seeds; "
                 "SeedOOS = OOS-Sharpe (Env) aller Seeds; + = Seeds mit OOS>0; rk = OOS-Rang des Val-besten Seeds")
    out = "\n".join(lines)
    print(out)
    with open(RESULTS_DIR / "rl_fold_summary.json", "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "rule": rule}, f, indent=2, default=str)
    with open(RESULTS_DIR / "rl_fold_summary.md", "w", encoding="utf-8") as f:
        f.write("```\n" + out + "\n```\n")


if __name__ == "__main__":
    main()
