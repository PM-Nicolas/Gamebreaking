#!/usr/bin/env python3
"""
stress_test.py — Adversarialer Robustheitstest fuer Daily-Strategien
====================================================================
Baut auf honest_eval.py auf. Jede Strategie muss nicht nur die eine Historie
ueberleben, die tatsaechlich passiert ist, sondern viele umgestellte
Varianten davon. Bewertet wird immer gegen SPY Buy&Hold in derselben
synthetischen Welt.

Modi:
  bootstrap   Stationaerer Block-Bootstrap (Politis/Romano) der gemeinsamen
              Tagesrenditen von SPY und QQQ (mittlere Blocklaenge 63 Tage).
              Erhaelt Vol-Cluster und Korrelation, wuerfelt Abfolge und
              Zusammensetzung der Regime neu.
  shuffle     Historie in 252-Tage-Bloecke (~Jahre) geschnitten und permutiert.
              Jedes echte Jahr kommt genau einmal vor — testet reine
              Pfadabhaengigkeit (Ein-/Ausstiegs-Timing des Trendfilters).
  costs       Deterministische Kosten-Schocks auf der echten Historie:
              Slippage 4 -> 10 / 25 / 50 bps, Lag 1 -> 2 / 3 Tage.

Aufruf:
  python stress_test.py --n 1000 --start 2010-01-01
  python stress_test.py --n 200 --modes bootstrap --workers 4

Output: backtest_results/stress_test.json, Konsole.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import honest_eval as he

RESULTS_DIR = he.RESULTS_DIR
SYMS = ["SPY", "QQQ"]
BLOCK_MEAN = 63        # Bootstrap: mittlere Blocklaenge (Handelstage)
YEAR_BLOCK = 252       # Shuffle: Blocklaenge

# Strategie-Shortlist (Namen wie in honest_eval / live_core_trader)
STRATS: Dict[str, callable] = {
    "SPY Buy&Hold":              lambda c: he.strat_buy_hold(c, "SPY"),
    "QQQ Buy&Hold":              lambda c: he.strat_buy_hold(c, "QQQ"),
    "QQQ SMA200":                lambda c: he.strat_sma_filter(c, "QQQ", 200),
    "QQQ SMA200 band2%":         lambda c: he.strat_sma_filter(c, "QQQ", 200, band=0.02),
    "QQQ VolTarget20 max2x":     lambda c: he.strat_vol_target(c, "QQQ", 0.20, 2.0),
    "SPY SMA200 band2%":         lambda c: he.strat_sma_filter(c, "SPY", 200, band=0.02),
    "SPY SMA200 monthly band2%": lambda c: he.strat_sma_filter(c, "SPY", 200, band=0.02, monthly=True),
}
BENCH = "SPY Buy&Hold"

# ── Daten (im Worker per Modul-Global gecacht) ───────────────────────────────
_G: Dict = {}


def _load(start: str, end: str) -> None:
    warm = (pd.Timestamp(start) - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
    bars = he.load_daily(SYMS + ["^IRX"], warm, end, refresh=False)
    close = pd.DataFrame({s: bars[s]["close"] for s in SYMS}).sort_index().dropna()
    _G["close"] = close
    _G["rf"] = he.risk_free_daily(close.index, end)
    _G["eval_idx"] = close.index >= pd.Timestamp(start)
    _G["logret"] = np.log(close).diff().fillna(0.0).values     # (T, n)


def _init_worker(start: str, end: str) -> None:
    _load(start, end)


# ── Synthetische Historien ───────────────────────────────────────────────────
def _rebuild(logret: np.ndarray) -> pd.DataFrame:
    close = _G["close"]
    p0 = close.iloc[0].values
    px = p0 * np.exp(np.cumsum(logret, axis=0))
    return pd.DataFrame(px, index=close.index, columns=close.columns)


def synth_bootstrap(rng: np.random.Generator) -> pd.DataFrame:
    lr = _G["logret"]
    T = len(lr)
    idx = np.empty(T, dtype=int)
    i = rng.integers(T)
    p_new = 1.0 / BLOCK_MEAN
    for t in range(T):
        if t == 0 or rng.random() < p_new:
            i = rng.integers(T)
        idx[t] = i
        i = (i + 1) % T
    return _rebuild(lr[idx])


def synth_shuffle(rng: np.random.Generator) -> pd.DataFrame:
    lr = _G["logret"]
    T = len(lr)
    n_blocks = T // YEAR_BLOCK
    blocks = [lr[k * YEAR_BLOCK:(k + 1) * YEAR_BLOCK] for k in range(n_blocks)]
    tail = lr[n_blocks * YEAR_BLOCK:]
    order = rng.permutation(n_blocks)
    out = np.concatenate([blocks[k] for k in order] + ([tail] if len(tail) else []))
    return _rebuild(out)


# ── Ein Szenario auswerten ───────────────────────────────────────────────────
def _score(close: pd.DataFrame, slippage_bps: Optional[float] = None,
           lag: int = 1) -> Dict[str, Dict]:
    old = he.SLIPPAGE_BPS
    if slippage_bps is not None:
        he.SLIPPAGE_BPS = slippage_bps
    try:
        rf, ev = _G["rf"], _G["eval_idx"]
        curves = {}
        for name, fn in STRATS.items():
            eq = he.simulate(fn(close), close, rf, 10_000.0, lag=lag)["equity"][ev]
            curves[name] = eq / eq.iloc[0] * 10_000.0
        out = {}
        b = he.metrics(curves[BENCH], rf)
        for name, eq in curves.items():
            m = he.metrics(eq, rf)
            out[name] = {
                "cagr": m["cagr_pct"], "sharpe": m["sharpe"], "mdd": m["max_dd_pct"],
                "cagr_vs_spy": round(m["cagr_pct"] - b["cagr_pct"], 2),
                "sharpe_vs_spy": round(m["sharpe"] - b["sharpe"], 2),
                "worst_year": m["worst_year_pct"],
            }
        return out
    finally:
        he.SLIPPAGE_BPS = old


def run_scenario(args) -> Dict:
    mode, seed = args
    rng = np.random.default_rng(seed)
    if mode == "bootstrap":
        close = synth_bootstrap(rng)
    elif mode == "shuffle":
        close = synth_shuffle(rng)
    else:
        raise ValueError(mode)
    return {"mode": mode, "seed": seed, "scores": _score(close)}


# ── Aggregation ──────────────────────────────────────────────────────────────
def summarize(rows: List[Dict]) -> Dict[str, Dict]:
    out = {}
    for name in STRATS:
        v = {k: np.array([r["scores"][name][k] for r in rows], dtype=float)
             for k in ("cagr", "sharpe", "mdd", "cagr_vs_spy", "sharpe_vs_spy", "worst_year")}
        q = lambda a, p: round(float(np.nanpercentile(a, p)), 2)
        out[name] = {
            "n": len(rows),
            "cagr_p5": q(v["cagr"], 5), "cagr_med": q(v["cagr"], 50), "cagr_p95": q(v["cagr"], 95),
            "sharpe_p5": q(v["sharpe"], 5), "sharpe_med": q(v["sharpe"], 50), "sharpe_p95": q(v["sharpe"], 95),
            "mdd_p5": q(v["mdd"], 5), "mdd_med": q(v["mdd"], 50),
            "p_beat_spy_cagr":   round(float(np.mean(v["cagr_vs_spy"] > 0)), 3),
            "p_beat_spy_sharpe": round(float(np.mean(v["sharpe_vs_spy"] > 0)), 3),
            "p_mdd_worse_30":    round(float(np.mean(v["mdd"] < -30)), 3),
            "p_mdd_worse_50":    round(float(np.mean(v["mdd"] < -50)), 3),
            "p_cagr_negative":   round(float(np.mean(v["cagr"] < 0)), 3),
        }
    return out


def print_table(title: str, summ: Dict[str, Dict]) -> None:
    he._p(f"\n{title}")
    he._p(f"{'Strategie':28s} {'CAGR p5/med/p95':>18s} {'Sharpe p5/med/p95':>20s} "
          f"{'MaxDD p5/med':>14s} {'P>SPY CAGR':>10s} {'P>SPY Shp':>10s} {'P DD<-30':>9s} {'P DD<-50':>9s}")
    for name, s in summ.items():
        he._p(f"{name:28s} {s['cagr_p5']:5.1f}/{s['cagr_med']:5.1f}/{s['cagr_p95']:5.1f} "
              f"  {s['sharpe_p5']:5.2f}/{s['sharpe_med']:5.2f}/{s['sharpe_p95']:5.2f} "
              f"  {s['mdd_p5']:6.1f}/{s['mdd_med']:6.1f} "
              f"{s['p_beat_spy_cagr']:10.0%} {s['p_beat_spy_sharpe']:10.0%} "
              f"{s['p_mdd_worse_30']:9.0%} {s['p_mdd_worse_50']:9.0%}")


def cost_shocks() -> Dict[str, Dict]:
    close = _G["close"]
    grid = [("base 4bps lag1", 4.0, 1), ("slip 10bps", 10.0, 1), ("slip 25bps", 25.0, 1),
            ("slip 50bps", 50.0, 1), ("lag 2", 4.0, 2), ("lag 3", 4.0, 3), ("slip 25bps + lag 2", 25.0, 2)]
    out = {}
    for label, slip, lag in grid:
        out[label] = _score(close, slippage_bps=slip, lag=lag)
    return out


def print_costs(res: Dict[str, Dict]) -> None:
    he._p("\nKosten-Schocks (echte Historie), CAGR % / Sharpe:")
    labels = list(res)
    he._p(f"{'Strategie':28s}" + "".join(f"{l[:14]:>16s}" for l in labels))
    for name in STRATS:
        he._p(f"{name:28s}" + "".join(
            f"{res[l][name]['cagr']:7.1f}/{res[l][name]['sharpe']:5.2f}   " for l in labels))


# ── Main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default=date.today().strftime("%Y-%m-%d"))
    ap.add_argument("--n", type=int, default=1000, help="Szenarien pro Zufallsmodus")
    ap.add_argument("--modes", nargs="*", default=["bootstrap", "shuffle", "costs"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    _load(args.start, args.end)
    he._p(f"Stress-Test {args.start}..{args.end}: {len(_G['close'])} Tage, "
          f"{len(STRATS)} Strategien, n={args.n}, workers={args.workers}")

    report = {"generated": pd.Timestamp.now().isoformat(), "start": args.start, "end": args.end,
              "n": args.n, "block_mean": BLOCK_MEAN, "year_block": YEAR_BLOCK, "strategies": list(STRATS)}

    # Referenz: echte Historie
    report["actual"] = _score(_G["close"])

    random_modes = [m for m in args.modes if m in ("bootstrap", "shuffle")]
    if random_modes:
        jobs = [(m, args.seed * 100_000 + i) for m in random_modes for i in range(args.n)]
        rows: List[Dict] = []
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                                 initargs=(args.start, args.end)) as ex:
            futs = [ex.submit(run_scenario, j) for j in jobs]
            for k, f in enumerate(as_completed(futs), 1):
                rows.append(f.result())
                if k % 100 == 0 or k == len(jobs):
                    he._p(f"  {k}/{len(jobs)} Szenarien ({time.time()-t0:.0f}s)")
        for m in random_modes:
            summ = summarize([r for r in rows if r["mode"] == m])
            report[m] = summ
            title = {"bootstrap": f"Block-Bootstrap (n={args.n}, Blocklaenge ~{BLOCK_MEAN} Tage)",
                     "shuffle":   f"Regime-Shuffle (n={args.n}, {YEAR_BLOCK}-Tage-Bloecke permutiert)"}[m]
            print_table(title, summ)

    if "costs" in args.modes:
        res = cost_shocks()
        report["costs"] = res
        print_costs(res)

    RESULTS_DIR.mkdir(exist_ok=True)
    fp = RESULTS_DIR / "stress_test.json"
    fp.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    he._p(f"\nGespeichert: {fp}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
