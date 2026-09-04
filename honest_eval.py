#!/usr/bin/env python3
"""
honest_eval.py -- Ehrliche Daily-Evaluation gegen den S&P 500
==============================================================

Regeln dieses Harness (bewusst konservativ):
  * Signale werden am Close von Tag t berechnet, ausgefuehrt am Close von Tag t+1
    (1 Tag Lag -> kein Lookahead, keine "Close-Signal + Close-Fill"-Illusion).
  * Kosten: 4 bps Slippage + $0.005/Aktie Kommission (min $1) pro Seite
    (identisch zu backtest_broker.py).
  * Cash verzinst sich zum 13-Wochen-T-Bill (^IRX). Hebel ueber 1.0 kostet
    T-Bill + 1.5 % p.a. (IBKR-aehnlicher Margin-Satz).
  * Sharpe = Ueberrendite ueber T-Bill, annualisiert mit 252.
  * Benchmark ist immer SPY Buy-and-Hold mit denselben Kosten-Regeln.

Datenquelle: yfinance (auto_adjust=True), gecacht als
data_cache/daily/<SYM>.parquet und inkrementell aktualisiert.

Usage:
  python honest_eval.py                      # alle Strategien, Standard-Zeitraum
  python honest_eval.py --start 2010-01-01   # laengerer Zeitraum wo Daten da sind
  python honest_eval.py --sensitivity        # zusaetzlich Parameter-Grid
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

DAILY_CACHE = Path("data_cache/daily")
RESULTS_DIR = Path("backtest_results")

SLIPPAGE_BPS        = 4.0
COMMISSION_PER_SH   = 0.005
MIN_COMMISSION      = 1.0
MARGIN_SPREAD       = 0.015      # ueber T-Bill
TRADING_DAYS        = 252


def _p(msg: str) -> None:
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        print(msg.encode("ascii", "replace").decode(), flush=True)


# ══════════════════════════════════════════════════════════════════════════════
#  Daten
# ══════════════════════════════════════════════════════════════════════════════

def _download(sym: str, start: str, end: str) -> pd.DataFrame:
    import yfinance as yf
    df = yf.download(sym, start=start, end=end, auto_adjust=True,
                     progress=False, threads=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df.columns = [str(c).lower() for c in df.columns]
    df = df[["open", "high", "low", "close", "volume"]].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "date"
    return df.dropna(subset=["close"])


def load_daily(symbols: List[str], start: str, end: str,
               refresh: bool = True) -> Dict[str, pd.DataFrame]:
    """Laedt/aktualisiert Tagesbars pro Symbol; ein Parquet pro Symbol."""
    DAILY_CACHE.mkdir(parents=True, exist_ok=True)
    out: Dict[str, pd.DataFrame] = {}
    end_ts = pd.Timestamp(end)
    for sym in symbols:
        fp = DAILY_CACHE / f"{sym.replace('^', '_')}.parquet"
        df = pd.read_parquet(fp) if fp.exists() else pd.DataFrame()
        need_start = None
        if df.empty:
            need_start = "2005-01-01"
        else:
            if refresh and df.index.max() < end_ts - pd.Timedelta(days=4):
                need_start = (df.index.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            if df.index.min() > pd.Timestamp(start) + pd.Timedelta(days=10) and len(df) < 4000:
                # Cache beginnt spaeter als gewuenscht: nur neu laden wenn es
                # nicht schon ein Komplett-Download war
                need_start = "2005-01-01"
                df = pd.DataFrame()
        if need_start is not None:
            try:
                new = _download(sym, need_start, (end_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
            except Exception as e:      # Netzfehler -> mit Cache weiterarbeiten
                _p(f"  [WARN] {sym}: Download fehlgeschlagen ({e})")
                new = pd.DataFrame()
            if not new.empty:
                df = pd.concat([df, new]) if not df.empty else new
                df = df[~df.index.duplicated(keep="last")].sort_index()
                df.to_parquet(fp)
        if df.empty:
            _p(f"  [WARN] {sym}: keine Daten")
            continue
        out[sym] = df.loc[(df.index >= pd.Timestamp(start)) & (df.index <= end_ts)]
    return out


def risk_free_daily(index: pd.DatetimeIndex, end: str) -> pd.Series:
    """Taegliche risikofreie Rate aus ^IRX (13-Wochen T-Bill, in % p.a.)."""
    irx = load_daily(["^IRX"], "2005-01-01", end).get("^IRX")
    if irx is None or irx.empty:
        return pd.Series(0.0, index=index)
    r = (irx["close"].clip(lower=0) / 100.0).reindex(index).ffill().fillna(0.0)
    return r / TRADING_DAYS


# ══════════════════════════════════════════════════════════════════════════════
#  Portfolio-Simulator
# ══════════════════════════════════════════════════════════════════════════════

def simulate(target_w: pd.DataFrame, close: pd.DataFrame, rf_daily: pd.Series,
             capital: float = 10_000.0, lag: int = 1,
             exec_px: Optional[pd.DataFrame] = None,
             hold_nan: bool = False) -> Dict:
    """
    target_w: DataFrame (date x symbol) Zielgewichte (Anteil am Equity),
              berechnet am Close von date. Ausfuehrung an Tag date+lag.
    close:    DataFrame (date x symbol) Schlusskurse (Bewertung).
    exec_px:  optional DataFrame (date x symbol) Ausfuehrungspreise am Tag
              date+lag (z. B. Open); None = Ausfuehrung zum Close.
    hold_nan: True -> NaN in target_w heisst "Position unveraendert lassen"
              (kein Trade), statt "Gewicht 0". Fuer Strategien, die nur an
              Aktionstagen ein Zielgewicht setzen (z. B. RL-Agent), damit
              Preisdrift nicht als taegliches Rebalancing verbucht wird.
              Default False = bisheriges Verhalten (NaN -> 0).
    """
    syms  = [s for s in target_w.columns if s in close.columns]
    w_tgt = target_w[syms].reindex(close.index).shift(lag)
    if not hold_nan:
        w_tgt = w_tgt.fillna(0.0)
    px    = close[syms].ffill()
    ex    = exec_px[syms].reindex(close.index).ffill() if exec_px is not None else px
    ex    = ex.where(ex.notna(), px)
    n     = len(px)
    equity   = np.zeros(n)
    turnover = np.zeros(n)
    costs    = np.zeros(n)
    cash     = capital
    shares   = np.zeros(len(syms))
    px_v     = px.values
    ex_v     = ex.values
    w_v      = w_tgt.values
    rf_v     = rf_daily.reindex(close.index).fillna(0.0).values

    for i in range(n):
        p = px_v[i]
        p_ok = np.where(np.isnan(p), 0.0, p)
        e = ex_v[i]
        e_ok = np.where(np.isnan(e) | (e <= 0), p_ok, e)
        pos_val = float(np.sum(shares * e_ok))   # Bewertung zum Ausfuehrungspreis
        # Zinsen: Cash verzinst, Margin kostet
        if cash >= 0:
            cash += cash * rf_v[i]
        else:
            cash += cash * (rf_v[i] + MARGIN_SPREAD / TRADING_DAYS)
        eq = cash + pos_val
        if eq <= 0:
            equity[i:] = 0.0
            break
        # Rebalance auf Zielgewichte (zum Ausfuehrungspreis e_ok)
        w_i     = w_v[i]
        hold    = np.isnan(w_i)                       # nur relevant bei hold_nan
        tgt_val = np.where(e_ok > 0, np.nan_to_num(w_i) * eq, 0.0)
        tgt_sh  = np.where(e_ok > 0, tgt_val / np.where(e_ok > 0, e_ok, 1.0), 0.0)
        tgt_sh  = np.floor(np.abs(tgt_sh)) * np.sign(tgt_sh)
        if hold_nan:
            tgt_sh = np.where(hold, shares, tgt_sh)
        d_sh    = tgt_sh - shares
        trade_notional = np.abs(d_sh) * e_ok
        traded = trade_notional > 0
        if traded.any():
            slip = trade_notional[traded].sum() * SLIPPAGE_BPS / 10_000
            comm = np.maximum(MIN_COMMISSION, np.abs(d_sh[traded]) * COMMISSION_PER_SH).sum()
            c = slip + comm
            cash -= float((d_sh * e_ok).sum()) + c
            shares = tgt_sh
            costs[i] = c
            turnover[i] = trade_notional.sum() / eq
        equity[i] = cash + float(np.sum(shares * p_ok))

    return {"equity": pd.Series(equity, index=close.index),
            "turnover": pd.Series(turnover, index=close.index),
            "costs": pd.Series(costs, index=close.index), "weights": w_tgt}


# ══════════════════════════════════════════════════════════════════════════════
#  Metriken
# ══════════════════════════════════════════════════════════════════════════════

def metrics(equity: pd.Series, rf_daily: pd.Series, bench: Optional[pd.Series] = None) -> Dict:
    eq = equity[equity > 0].dropna()
    if len(eq) < 30:
        return {"cagr_pct": float("nan")}
    rets = eq.pct_change().dropna()
    rf   = rf_daily.reindex(rets.index).fillna(0.0)
    ex   = rets - rf
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1 if years > 0 else float("nan")
    vol  = rets.std() * np.sqrt(TRADING_DAYS)
    sharpe = ex.mean() / ex.std() * np.sqrt(TRADING_DAYS) if ex.std() > 0 else 0.0
    downside = ex[ex < 0].std() * np.sqrt(TRADING_DAYS)
    sortino = ex.mean() * TRADING_DAYS / downside if downside > 0 else 0.0
    dd = eq / eq.cummax() - 1
    mdd = float(dd.min())
    calmar = cagr / abs(mdd) if mdd < 0 else float("nan")
    yearly = eq.resample("YE").last()
    first = pd.Series([eq.iloc[0]], index=[eq.index[0] - pd.Timedelta(days=1)])
    yearly = pd.concat([first, yearly]).pct_change().dropna()
    per_year = {str(ts.year): round(float(v) * 100, 1) for ts, v in yearly.items()}
    out = {
        "start": str(eq.index[0].date()), "end": str(eq.index[-1].date()),
        "years": round(years, 2), "final_equity": round(float(eq.iloc[-1]), 2),
        "total_return_pct": round((eq.iloc[-1] / eq.iloc[0] - 1) * 100, 1),
        "cagr_pct": round(cagr * 100, 2), "vol_pct": round(vol * 100, 1),
        "sharpe": round(float(sharpe), 2), "sortino": round(float(sortino), 2),
        "max_dd_pct": round(mdd * 100, 1),
        "calmar": round(calmar, 2) if calmar == calmar else None,
        "worst_year_pct": round(min(per_year.values()), 1) if per_year else None,
        "per_year": per_year,
    }
    if bench is not None:
        b = bench.reindex(eq.index).pct_change().dropna()
        a = rets.reindex(b.index).fillna(0.0)
        cov = np.cov(a, b)
        beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else float("nan")
        out["beta_spy"] = round(float(beta), 2)
        bb = bench.reindex(eq.index).dropna()
        b_cagr = (bb.iloc[-1] / bb.iloc[0]) ** (1 / years) - 1
        out["cagr_vs_spy_pct"] = round((cagr - b_cagr) * 100, 2)
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  Strategien  (jede gibt Zielgewichte date x symbol zurueck)
# ══════════════════════════════════════════════════════════════════════════════

def _sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def strat_buy_hold(close: pd.DataFrame, sym: str = "SPY", lev: float = 1.0) -> pd.DataFrame:
    w = pd.DataFrame(0.0, index=close.index, columns=[sym])
    w[sym] = lev
    return w


def _sma_signal(px: pd.Series, n: int, band: float = 0.0,
                monthly: bool = False) -> pd.Series:
    """1 wenn px > SMA(n)*(1+band), 0 wenn px < SMA(n)*(1-band), sonst Zustand
    halten (Hysterese). monthly=True: Zustand nur am letzten Handelstag des
    Monats neu bestimmen."""
    ratio = (px / _sma(px, n) - 1).values
    mm = _monthly_mask(px.index).values if monthly else None
    sig = np.zeros(len(px)); state = 0.0
    for i in range(len(px)):
        if np.isnan(ratio[i]):
            continue
        if monthly and not mm[i]:
            sig[i] = state
            continue
        if state == 0.0 and ratio[i] > band:
            state = 1.0
        elif state == 1.0 and ratio[i] < -band:
            state = 0.0
        sig[i] = state
    return pd.Series(sig, index=px.index)


def strat_sma_filter(close: pd.DataFrame, sym: str = "SPY", n: int = 200,
                     trade_sym: Optional[str] = None, lev: float = 1.0,
                     band: float = 0.0, monthly: bool = False) -> pd.DataFrame:
    """Long trade_sym wenn sym > SMA(n), sonst Cash. band = Hysterese-Band,
    monthly = Signal nur monatlich pruefen."""
    trade_sym = trade_sym or sym
    sig = _sma_signal(close[sym], n, band, monthly)
    w = pd.DataFrame(0.0, index=close.index, columns=[trade_sym])
    w[trade_sym] = sig * lev
    return w


def strat_vol_target(close: pd.DataFrame, sym: str = "SPY", target_vol: float = 0.15,
                     max_lev: float = 2.0, lookback: int = 20, sma_n: int = 200,
                     band: float = 0.0) -> pd.DataFrame:
    """Vol-Targeting mit Trend-Gate: w = target/realized, gecappt; 0 unter SMA."""
    r = close[sym].pct_change()
    rv = r.rolling(lookback).std() * np.sqrt(TRADING_DAYS)
    lev = (target_vol / rv).clip(upper=max_lev).fillna(0.0)
    gate = _sma_signal(close[sym], sma_n, band)
    w = pd.DataFrame(0.0, index=close.index, columns=[sym])
    w[sym] = (lev * gate).round(2)
    return w


def _monthly_mask(index: pd.DatetimeIndex) -> pd.Series:
    """True am letzten Handelstag jedes Monats."""
    m = pd.Series(index.to_period("M"), index=index)
    return m != m.shift(-1)


def strat_dual_momentum(close: pd.DataFrame, risky=("SPY", "EFA"),
                        safe: str = "AGG", cash_proxy: str = "BIL",
                        lookback: int = 252) -> pd.DataFrame:
    """Antonacci GEM: monatlich bestes 12M-Momentum aus risky, nur wenn > T-Bill, sonst safe."""
    risky = [s for s in risky if s in close.columns]
    mom = close.pct_change(lookback)
    w = pd.DataFrame(0.0, index=close.index, columns=list(risky) + [safe])
    rebal = _monthly_mask(close.index)
    cur = None
    for i, ts in enumerate(close.index):
        if rebal.iloc[i]:
            row = mom.loc[ts, risky].dropna()
            if len(row) == 0:
                cur = None
            else:
                best = row.idxmax()
                thr = 0.0
                if cash_proxy in mom.columns and not np.isnan(mom.loc[ts, cash_proxy]):
                    thr = float(mom.loc[ts, cash_proxy])
                cur = best if row[best] > thr else safe
        if cur is not None:
            w.loc[ts, cur] = 1.0
    return w


def strat_sector_momentum(close: pd.DataFrame, universe: List[str], top_n: int = 3,
                          lookback: int = 126, skip: int = 21, gate_sym: str = "SPY",
                          sma_n: int = 200, vol_target: Optional[float] = None) -> pd.DataFrame:
    """Monatlich Top-N nach (lookback-skip)-Momentum, gleichgewichtet, SPY-SMA-Gate."""
    uni = [s for s in universe if s in close.columns]
    mom = close[uni].shift(skip).pct_change(lookback - skip)
    gate = (close[gate_sym] > _sma(close[gate_sym], sma_n))
    rebal = _monthly_mask(close.index)
    w = pd.DataFrame(0.0, index=close.index, columns=uni)
    cur: List[str] = []
    for i, ts in enumerate(close.index):
        if rebal.iloc[i]:
            row = mom.loc[ts].dropna()
            row = row[row > 0]
            cur = list(row.sort_values(ascending=False).index[:top_n])
        if cur and gate.iloc[i]:
            w.loc[ts, cur] = 1.0 / len(cur)
    if vol_target:
        port_r = (w.shift(1) * close[uni].pct_change()).sum(axis=1)
        rv = port_r.rolling(20).std() * np.sqrt(TRADING_DAYS)
        scale = (vol_target / rv).clip(upper=1.5).fillna(1.0)
        w = w.mul(scale, axis=0)
    return w


def strat_combo(*ws: pd.DataFrame, weights: Optional[List[float]] = None) -> pd.DataFrame:
    weights = weights or [1.0 / len(ws)] * len(ws)
    cols = sorted(set().union(*[set(w.columns) for w in ws]))
    out = pd.DataFrame(0.0, index=ws[0].index, columns=cols)
    for w, k in zip(ws, weights):
        out[w.columns] = out[w.columns].add(w * k, fill_value=0.0)
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  Runner
# ══════════════════════════════════════════════════════════════════════════════

SECTORS = ["XLK", "XLV", "XLY", "XLI", "XLF", "XLE", "XLP", "XLU", "XLB", "XLRE", "XLC"]
ASSETS  = ["QQQ", "IWM", "EFA", "EEM", "GLD", "TLT", "IEF"]
UNIVERSE = ["SPY", "QQQ", "TQQQ", "SSO", "EFA", "AGG", "BIL", "SHY"] + SECTORS + ASSETS


def build_strategies(close: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    S: Dict[str, pd.DataFrame] = {}
    S["SPY Buy&Hold"]              = strat_buy_hold(close, "SPY")
    S["QQQ Buy&Hold"]              = strat_buy_hold(close, "QQQ")
    S["SPY SMA200"]                = strat_sma_filter(close, "SPY", 200)
    S["QQQ SMA200"]                = strat_sma_filter(close, "QQQ", 200)
    S["SPY SMA200 band2%"]         = strat_sma_filter(close, "SPY", 200, band=0.02)
    S["QQQ SMA200 band2%"]         = strat_sma_filter(close, "QQQ", 200, band=0.02)
    S["SPY SMA200 monthly band2%"] = strat_sma_filter(close, "SPY", 200, band=0.02, monthly=True)
    S["QQQ VolTarget20 band2%"]    = strat_vol_target(close, "QQQ", 0.20, 2.0, band=0.02)
    S["SSO if SPY>SMA200"]         = strat_sma_filter(close, "SPY", 200, trade_sym="SSO")
    S["TQQQ if QQQ>SMA200"]        = strat_sma_filter(close, "QQQ", 200, trade_sym="TQQQ")
    S["SPY VolTarget15 max2x"]     = strat_vol_target(close, "SPY", 0.15, 2.0)
    S["QQQ VolTarget20 max2x"]     = strat_vol_target(close, "QQQ", 0.20, 2.0)
    S["Dual Momentum GEM"]         = strat_dual_momentum(close)
    S["Sector Mom Top3 gated"]     = strat_sector_momentum(close, SECTORS, 3)
    S["Asset Mom Top3 gated"]      = strat_sector_momentum(close, SECTORS + ASSETS, 3)
    S["Sector Mom Top3 VT15"]      = strat_sector_momentum(close, SECTORS, 3, vol_target=0.15)
    S["Combo: QQQ-VT + SectorMom"] = strat_combo(S["QQQ VolTarget20 max2x"], S["Sector Mom Top3 gated"])
    S["Combo: SPY-VT + GEM"]       = strat_combo(S["SPY VolTarget15 max2x"], S["Dual Momentum GEM"])
    return S


def _short(m: Dict) -> Dict:
    return {k: m.get(k) for k in ("cagr_pct", "sharpe", "max_dd_pct")}


def sensitivity(close: pd.DataFrame, rf: pd.Series, capital: float, eval_idx,
                exec_px: Optional[pd.DataFrame] = None) -> List[Dict]:
    rows = []

    def run(name, w):
        eq = simulate(w, close, rf, capital, exec_px=exec_px)["equity"][eval_idx]
        rows.append({"strategy": name, **_short(metrics(eq / eq.iloc[0] * capital, rf))})

    for n in (100, 150, 200, 250):
        for sym in ("SPY", "QQQ"):
            run(f"{sym} SMA{n}", strat_sma_filter(close, sym, n))
    for band in (0.01, 0.02, 0.03, 0.05):
        for sym in ("SPY", "QQQ"):
            run(f"{sym} SMA200 band{int(band*100)}%", strat_sma_filter(close, sym, 200, band=band))
            run(f"{sym} SMA200 mon band{int(band*100)}%", strat_sma_filter(close, sym, 200, band=band, monthly=True))
    for tv in (0.10, 0.15, 0.20, 0.25):
        for ml in (1.5, 2.0, 3.0):
            for sym in ("SPY", "QQQ"):
                run(f"{sym} VT{int(tv*100)} max{ml}x", strat_vol_target(close, sym, tv, ml))
    for top in (2, 3, 4):
        for lb in (63, 126, 252):
            run(f"SectorMom top{top} lb{lb}", strat_sector_momentum(close, SECTORS, top, lookback=lb))
    return rows


def sub_period(eq: pd.Series, start: str, end: str, rf: pd.Series) -> Dict:
    e = eq.loc[start:end]
    if len(e) < 20:
        return {}
    m = metrics(e / e.iloc[0] * 10_000, rf)
    return {k: m.get(k) for k in ("total_return_pct", "sharpe", "max_dd_pct")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--end", default=date.today().strftime("%Y-%m-%d"))
    ap.add_argument("--capital", type=float, default=10_000.0)
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--no-refresh", action="store_true")
    ap.add_argument("--exec", choices=("close", "open"), default="close",
                    help="Ausfuehrung: 'close' = Close von t+1, 'open' = Open von t+1")
    args = ap.parse_args()

    warm_start = (pd.Timestamp(args.start) - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
    t0 = time.time()
    _p(f"[1/3] Lade Daten {warm_start} .. {args.end} fuer {len(UNIVERSE)} Symbole ...")
    bars = load_daily(UNIVERSE, warm_start, args.end, refresh=not args.no_refresh)
    close = pd.DataFrame({s: b["close"] for s, b in bars.items()}).sort_index()
    close = close.loc[close["SPY"].notna()]
    open_ = pd.DataFrame({s: b["open"] for s, b in bars.items()}).reindex(close.index)
    exec_px = open_ if args.exec == "open" else None
    _p(f"      {len(close)} Handelstage, {close.shape[1]} Symbole, {time.time()-t0:.0f}s")
    rf = risk_free_daily(close.index, args.end)

    _p("[2/3] Simuliere Strategien ...")
    strategies = build_strategies(close)
    eval_idx = close.index >= pd.Timestamp(args.start)
    results: Dict[str, Dict] = {}
    curves: Dict[str, pd.Series] = {}
    turnovers: Dict[str, float] = {}
    for name, w in strategies.items():
        sim = simulate(w, close, rf, args.capital, exec_px=exec_px)
        eq = sim["equity"][eval_idx]
        curves[name] = eq / eq.iloc[0] * args.capital
        turnovers[name] = float(sim["turnover"][eval_idx].mean() * 21 * 100)
    bench_eq = curves["SPY Buy&Hold"]
    for name, eq in curves.items():
        m = metrics(eq, rf, bench_eq)
        m["sub_2022"]      = sub_period(eq, "2022-01-01", "2022-12-31", rf)
        m["sub_2025"]      = sub_period(eq, "2025-01-01", "2025-12-31", rf)
        m["sub_2026ytd"]   = sub_period(eq, "2026-01-01", args.end, rf)
        m["sub_apr26_now"] = sub_period(eq, "2026-04-17", args.end, rf)
        m["avg_turnover_month_pct"] = round(turnovers[name], 1)
        results[name] = m

    # Referenz: RL-Agent-Equity aus hybrid_strategy (Env-Sim, nicht dieses Harness)
    rl_fp = RESULTS_DIR / "rl_equity.csv"
    if rl_fp.exists():
        rl = pd.read_csv(rl_fp, parse_dates=["date"]).set_index("date")["equity"]
        rl = rl.loc[args.start:]
        rl = rl[rl.diff().ne(0).cummax()]        # fuehrende Flat-Phase abschneiden
        if len(rl) > 50:
            m = metrics(rl, rf, bench_eq)
            m["sub_2022"]    = sub_period(rl, "2022-01-01", "2022-12-31", rf)
            m["sub_2025"]    = sub_period(rl, "2025-01-01", "2025-12-31", rf)
            m["sub_2026ytd"] = sub_period(rl, "2026-01-01", args.end, rf)
            m["note"] = "Referenz: Env-Sim (rl_equity.csv), nicht dieses Harness; endet 2026-03-26"
            results["RL Daily Agent (Referenz)"] = m
            curves["RL Daily Agent (Referenz)"] = rl

    _p("[3/3] Ergebnis\n")
    hdr = f"{'Strategie':30s} {'CAGR%':>7s} {'Vol%':>6s} {'Sharpe':>7s} {'MaxDD%':>7s} {'WorstY':>7s} {'2022':>7s} {'2025':>7s} {'26YTD':>7s} {'vsSPY':>7s}"
    _p(hdr)
    order = sorted(results, key=lambda k: -(results[k].get("sharpe") or -99))

    def f(v, w=7):
        return f"{v:{w}.1f}" if isinstance(v, (int, float)) and v == v else " " * (w - 3) + "n/a"

    for name in order:
        m = results[name]
        _p(f"{name:30s} {f(m['cagr_pct'])} {f(m['vol_pct'], 6)} {m['sharpe']:7.2f} {f(m['max_dd_pct'])} "
           f"{f(m['worst_year_pct'])} {f(m['sub_2022'].get('total_return_pct'))} "
           f"{f(m['sub_2025'].get('total_return_pct'))} {f(m['sub_2026ytd'].get('total_return_pct'))} "
           f"{f(m.get('cagr_vs_spy_pct'))}")

    report = {"generated": pd.Timestamp.now().isoformat(), "start": args.start, "end": args.end,
              "capital": args.capital,
              "cost_model": {"slippage_bps": SLIPPAGE_BPS, "commission_per_share": COMMISSION_PER_SH,
                             "min_commission": MIN_COMMISSION, "margin_spread": MARGIN_SPREAD,
                             "execution_lag_days": 1, "execution_price": args.exec,
                             "cash_rate": "^IRX"},
              "results": results}
    if args.sensitivity:
        _p("\nSensitivitaet (gleicher Zeitraum):")
        rows = sensitivity(close, rf, args.capital, eval_idx, exec_px)
        for r in rows:
            _p(f"  {r['strategy']:26s} CAGR {r['cagr_pct']:6.1f}  Sharpe {r['sharpe']:5.2f}  MaxDD {r['max_dd_pct']:6.1f}")
        report["sensitivity"] = rows

    RESULTS_DIR.mkdir(exist_ok=True)
    tag = args.start[:4] + ("_open" if args.exec == "open" else "")
    (RESULTS_DIR / f"honest_eval_{tag}.json").write_text(json.dumps(report, indent=1, default=str))
    pd.DataFrame(curves).to_csv(RESULTS_DIR / f"honest_eval_{tag}_equity.csv")
    _p(f"\nGespeichert: backtest_results/honest_eval_{tag}.json / _equity.csv  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
