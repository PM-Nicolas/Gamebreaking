#!/usr/bin/env python3
"""
rl_honest_eval.py -- RL-Fold durch das ehrliche Kosten-Harness jagen
=====================================================================

Nimmt die Out-of-Sample-Simulation eines RL-Folds (rl_agent.py --folds N,
schreibt backtest_results/rl_fold_N_oos.json mit Equity + Tagesgewichten,
VecNormalize aktiv) und bewertet sie mit den Regeln von honest_eval.py:

  * Signal (Zielgewicht) am Close von Tag t, Ausfuehrung am Close von t+1
    (die Env fuellt am selben Close -> das hier ist die strengere Variante)
  * 4 bps Slippage + $0.005/Aktie (min $1) pro Seite, Cash zum T-Bill,
    Short/Hebel kostet T-Bill + 1.5 %
  * Benchmark: SPY Buy&Hold und der aktuelle Core (QQQ SMA200 band2%) im
    identischen Fenster, identische Kosten

Nur an Aktionstagen wird ein Zielgewicht gesetzt (Drift-Erkennung), an
allen anderen Tagen "hold" (simulate(..., hold_nan=True)), damit die
Preisdrift der Positionen nicht als taegliches Rebalancing verbucht wird.

Robustheit:
  * Kosten-Schocks: Slippage 10/25/50 bps, Lag 2/3 Tage
  * Signifikanz: stationaerer Block-Bootstrap der gemeinsamen Tagesrenditen
    (RL-Harness, SPY) -> P(Sharpe_RL > Sharpe_SPY), Konfidenzintervall der
    Sharpe-Differenz. (Ein Jahres-Shuffle wie in stress_test.py ist bei einem
    1-Jahres-OOS-Fenster nicht sinnvoll: Permutation aendert Mittelwert/Std
    der Tagesrenditen nicht.)

Usage:
  python rl_honest_eval.py --fold 7
  python rl_honest_eval.py --fold 7 --oos-json pfad.json --n-boot 5000
Output: backtest_results/rl_honest_eval_fold_N.json, Konsole
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import honest_eval as he

RESULTS_DIR = he.RESULTS_DIR
ACTION_TOL  = 0.02      # |w_t - w_drift_t| > 2 %-Punkte  ->  Aktionstag
BLOCK_MEAN  = 21        # Bootstrap: mittlere Blocklaenge (Handelstage)


# ── Input ────────────────────────────────────────────────────────────────────

def load_oos(fold: int, path: Optional[str] = None) -> Tuple[Dict, pd.Series, pd.DataFrame]:
    fp = Path(path) if path else RESULTS_DIR / f"rl_fold_{fold}_oos.json"
    if not fp.exists():
        raise FileNotFoundError(f"{fp} fehlt -- erst rl_agent.py --folds {fold} laufen lassen")
    d = json.load(open(fp, encoding="utf-8"))
    log = d["log"]
    idx = pd.to_datetime([e["date"] for e in log])
    env_eq = pd.Series([float(e["equity"]) for e in log], index=idx, name="env_equity")
    w = pd.DataFrame([e.get("weights", {}) for e in log], index=idx).fillna(0.0)
    for t in d.get("tickers", []):
        if t not in w.columns:
            w[t] = 0.0
    w = w[sorted(w.columns)]
    return d, env_eq, w


# ── Aktionstage: Gewicht nur setzen, wenn es sich nicht nur durch Drift bewegt ─

def action_weights(w: pd.DataFrame, close: pd.DataFrame, env_eq: pd.Series,
                   tol: float = ACTION_TOL) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Gibt (target_w, n_actions_per_day) zurueck. target_w ist NaN an Tagen ohne
    Aktion (hold) und traegt das Env-Gewicht nach Aktion an Aktionstagen.
    Drift-Gewicht: w_{t-1} * (1+r_t) * eq_{t-1}/eq_t.
    """
    px  = close.reindex(w.index).ffill()
    ret = px.pct_change().fillna(0.0)
    eq_ratio = (env_eq.shift(1) / env_eq).fillna(1.0)
    w_drift = w.shift(1).fillna(0.0) * (1.0 + ret[w.columns]) * eq_ratio.values[:, None]
    diff = (w - w_drift).abs()
    act  = diff > tol
    act.iloc[0] = True                                    # erster Tag: initialisieren
    tgt = w.where(act)                                    # NaN = hold
    return tgt, act.sum(axis=1)


# ── Bootstrap der Sharpe-Differenz ──────────────────────────────────────────

def _sharpe(ex: np.ndarray) -> float:
    s = ex.std()
    return float(ex.mean() / s * np.sqrt(he.TRADING_DAYS)) if s > 0 else 0.0


def bootstrap_sharpe_diff(r_a: pd.Series, r_b: pd.Series, rf: pd.Series,
                          n: int = 2000, seed: int = 42) -> Dict:
    """Stationaerer Block-Bootstrap (Politis/Romano) der gemeinsamen Tagesrenditen."""
    df = pd.concat([r_a, r_b, rf.reindex(r_a.index).fillna(0.0)], axis=1).dropna()
    a = (df.iloc[:, 0] - df.iloc[:, 2]).values
    b = (df.iloc[:, 1] - df.iloc[:, 2]).values
    T = len(a)
    rng = np.random.default_rng(seed)
    p_new = 1.0 / BLOCK_MEAN
    diffs = np.empty(n)
    sa = np.empty(n)
    for k in range(n):
        idx = np.empty(T, dtype=int)
        i = rng.integers(T)
        for t in range(T):
            if t == 0 or rng.random() < p_new:
                i = rng.integers(T)
            idx[t] = i
            i = (i + 1) % T
        s_a, s_b = _sharpe(a[idx]), _sharpe(b[idx])
        diffs[k] = s_a - s_b
        sa[k] = s_a
    return {
        "n": n, "days": T,
        "sharpe_diff_obs": round(_sharpe(a) - _sharpe(b), 3),
        "sharpe_diff_p5":  round(float(np.percentile(diffs, 5)), 3),
        "sharpe_diff_p50": round(float(np.percentile(diffs, 50)), 3),
        "sharpe_diff_p95": round(float(np.percentile(diffs, 95)), 3),
        "p_sharpe_gt_spy": round(float(np.mean(diffs > 0)), 3),
        "p_sharpe_rl_positive": round(float(np.mean(sa > 0)), 3),
    }


# ── Hauptlauf ────────────────────────────────────────────────────────────────

def evaluate(fold: int, oos_json: Optional[str], n_boot: int, capital: float) -> Dict:
    meta, env_eq, w = load_oos(fold, oos_json)
    syms = list(w.columns)
    t0, t1 = env_eq.index[0], env_eq.index[-1]
    he._p(f"\nRL Fold {fold}: {t0.date()} .. {t1.date()}  Ticker={syms}  "
          f"VecNormalize={'ja' if meta.get('vecnorm') else 'NEIN'}")

    # Preise (yfinance, adjustiert) mit Warmup fuer SMA200 des Core-Vergleichs
    warm = (t0 - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
    end  = (t1 + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    bars = he.load_daily(sorted(set(syms + ["SPY", "QQQ"])), warm, end, refresh=True)
    missing = [s for s in syms if s not in bars]
    if missing:
        raise RuntimeError(f"Keine Preisdaten fuer {missing}")
    close = pd.DataFrame({s: bars[s]["close"] for s in bars}).sort_index()
    close = close[close.index <= t1]
    rf    = he.risk_free_daily(close.index, end)
    ev    = close.index >= t0

    # RL-Zielgewichte nur an Aktionstagen
    tgt, n_act = action_weights(w, close, env_eq)
    n_action_days = int((n_act > 0).sum())

    def run(target: pd.DataFrame, hold_nan: bool, slip: float = 4.0, lag: int = 1) -> pd.Series:
        old = he.SLIPPAGE_BPS
        he.SLIPPAGE_BPS = slip
        try:
            sim = he.simulate(target, close, rf, capital, lag=lag, hold_nan=hold_nan)
        finally:
            he.SLIPPAGE_BPS = old
        eq = sim["equity"][ev]
        return eq / eq.iloc[0] * capital, sim

    curves: Dict[str, pd.Series] = {}
    curves["RL Env-Sim (Close-Fill, ohne Lag)"] = env_eq / env_eq.iloc[0] * capital
    rl0_eq, _ = run(tgt, True, lag=0)
    curves["RL Harness (Lag 0, Kosten)"] = rl0_eq
    rl_eq, rl_sim = run(tgt, True)
    curves["RL Harness (Lag 1, Kosten)"] = rl_eq
    rl2_eq, _ = run(tgt, True, lag=2)
    curves["RL Harness (Lag 2, Kosten)"] = rl2_eq
    spy_eq, _ = run(he.strat_buy_hold(close, "SPY"), False)
    curves["SPY Buy&Hold"] = spy_eq
    # Fairer Massstab: gleichgewichtetes Buy&Hold des Agenten-Universums
    # (ohne Inverse-ETFs SH/SQQQ) -- misst, was "einfach long sein" in genau
    # diesen Namen gebracht haette.
    uni = [s for s in syms if s not in ("SH", "SQQQ")]
    ew  = pd.DataFrame(1.0 / len(uni), index=close.index, columns=uni)
    uni_eq, _ = run(ew, False)
    UNI = f"Universum EW Buy&Hold ({len(uni)} Namen)"
    curves[UNI] = uni_eq
    core_eq, _ = run(he.strat_sma_filter(close, "QQQ", 200, band=0.02), False)
    curves["QQQ SMA200 band2% (Core)"] = core_eq
    qqq_eq, _ = run(he.strat_buy_hold(close, "QQQ"), False)
    curves["QQQ Buy&Hold"] = qqq_eq

    results = {}
    for name, eq in curves.items():
        m = he.metrics(eq, rf, spy_eq)
        results[name] = m
        he._p(f"  {name:36s} Ret {m['total_return_pct']:6.1f}%  Sharpe {m['sharpe']:5.2f}  "
              f"MaxDD {m['max_dd_pct']:6.1f}%  Beta {m.get('beta_spy', float('nan')):5.2f}")

    turnover = float(rl_sim["turnover"][ev].sum())
    costs    = float(rl_sim["costs"][ev].sum())
    he._p(f"  RL Harness: Aktionstage {n_action_days}/{int(ev.sum())}, "
          f"Turnover {turnover:.1f}x Equity, Kosten ${costs:.0f} "
          f"({costs / capital * 100:.1f} % des Startkapitals)")

    # Kosten-Schocks
    shocks = {}
    for label, slip, lag in [("base 4bps lag1", 4.0, 1), ("slip 10bps", 10.0, 1),
                             ("slip 25bps", 25.0, 1), ("slip 50bps", 50.0, 1),
                             ("lag 2", 4.0, 2), ("lag 3", 4.0, 3), ("slip 25bps + lag 2", 25.0, 2)]:
        eq, _ = run(tgt, True, slip, lag)
        m = he.metrics(eq, rf)
        b = results["SPY Buy&Hold"]
        shocks[label] = {"total_return_pct": m["total_return_pct"], "sharpe": m["sharpe"],
                         "max_dd_pct": m["max_dd_pct"],
                         "sharpe_vs_spy": round(m["sharpe"] - b["sharpe"], 2),
                         "sharpe_vs_uni": round(m["sharpe"] - results[UNI]["sharpe"], 2)}
    he._p("\n  Kosten-Schocks (RL Harness):  Return % / Sharpe / Sharpe-SPY / Sharpe-Universum")
    for label, s in shocks.items():
        he._p(f"    {label:22s} {s['total_return_pct']:6.1f} / {s['sharpe']:5.2f} / "
              f"{s['sharpe_vs_spy']:+5.2f} / {s['sharpe_vs_uni']:+5.2f}")

    # Bootstrap-Signifikanz (RL Harness vs SPY)
    rl_r = rl_eq.pct_change().dropna()
    boot = bootstrap_sharpe_diff(rl_r, spy_eq.pct_change().dropna(), rf, n=n_boot)
    boot_uni = bootstrap_sharpe_diff(rl_r, uni_eq.pct_change().dropna(), rf, n=n_boot, seed=43)
    he._p(f"\n  Bootstrap (n={boot['n']}, Blocklaenge ~{BLOCK_MEAN} Tage, {boot['days']} Tage):")
    for lbl, b_ in (("SPY", boot), ("Universum-EW", boot_uni)):
        he._p(f"    vs {lbl:13s} Sharpe-Diff beobachtet {b_['sharpe_diff_obs']:+.2f}, "
              f"90 %-Intervall [{b_['sharpe_diff_p5']:+.2f}, {b_['sharpe_diff_p95']:+.2f}], "
              f"P(RL besser) = {b_['p_sharpe_gt_spy']:.0%}")
    he._p(f"    P(Sharpe_RL > 0) = {boot['p_sharpe_rl_positive']:.0%}")

    # Verdikt (verschaerft 2026-09-03 nach Fold-7-Diagnose):
    #  * Harness-Sharpe > SPY UND > Universum-EW bei Lag 0, 1 UND 2
    #    (der Ausfuehrungstag darf das Ergebnis nicht entscheiden)
    #  * robust gegen 25 bps Slippage (vs Universum)
    #  * Bootstrap P(RL > SPY) > 80 % UND P(RL > Universum) > 80 %
    spy_m, uni_m = results["SPY Buy&Hold"], results[UNI]
    bar = max(spy_m["sharpe"], uni_m["sharpe"])
    checks = {
        "sharpe_gt_benchmarks_lag0": results["RL Harness (Lag 0, Kosten)"]["sharpe"] > bar,
        "sharpe_gt_benchmarks_lag1": results["RL Harness (Lag 1, Kosten)"]["sharpe"] > bar,
        "sharpe_gt_benchmarks_lag2": results["RL Harness (Lag 2, Kosten)"]["sharpe"] > bar,
        "robust_slip25_vs_universe": shocks["slip 25bps"]["sharpe_vs_uni"] > 0,
        "bootstrap_p_gt_spy_80":     boot["p_sharpe_gt_spy"] > 0.80,
        "bootstrap_p_gt_uni_80":     boot_uni["p_sharpe_gt_spy"] > 0.80,
    }
    passed = all(checks.values())
    he._p(f"\n  Checks: {checks}")
    he._p(f"  VERDIKT Fold {fold}: {'BESTANDEN -> volles Retrain rechtfertigbar' if passed else 'NICHT bestanden -> Core bleibt'}")

    out = {
        "fold": fold, "generated": date.today().isoformat(),
        "test_start": str(t0.date()), "test_end": str(t1.date()),
        "tickers": syms, "vecnorm": bool(meta.get("vecnorm")),
        "n_days": int(ev.sum()), "n_action_days": n_action_days,
        "turnover_x": round(turnover, 2), "costs_usd": round(costs, 2),
        "universe": uni,
        "results": results, "cost_shocks": shocks, "bootstrap_vs_spy": boot,
        "bootstrap_vs_universe": boot_uni,
        "checks": checks, "passed": passed,
    }
    fp = RESULTS_DIR / f"rl_honest_eval_fold_{fold}.json"
    with open(fp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=str)
    pd.DataFrame(curves).to_csv(RESULTS_DIR / f"rl_honest_eval_fold_{fold}_equity.csv")
    he._p(f"\nGespeichert: {fp}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--oos-json", default=None, help="Pfad zur rl_fold_N_oos.json (Default: backtest_results)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--capital", type=float, default=10_000.0)
    args = ap.parse_args()
    evaluate(args.fold, args.oos_json, args.n_boot, args.capital)


if __name__ == "__main__":
    main()
