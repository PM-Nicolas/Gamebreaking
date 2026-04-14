#!/usr/bin/env python3
"""
monitor_dashboard.py  --  RL Performance Monitoring Dashboard
=============================================================
Stufe 4: Performance-Monitoring

Live-Dashboard mit:
  - Rolling 30-Tage Sharpe
  - Aktueller Drawdown
  - Win Rate letzte 20 Trades
  - Equity Curve
  - Regime-Status
  - Degradation Alerts
  - Vergleich: Live vs Backtest-Erwartung
  - Monatlicher Performance-Report

Aufruf:
  python monitor_dashboard.py               # Live-Dashboard
  python monitor_dashboard.py --report      # Monatlichen Report generieren
  python monitor_dashboard.py --check       # Einmal-Check (fuer Cron/Scheduler)
"""

from __future__ import annotations

import os
import sys
import json
import csv
import time
import signal
import logging
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from config import ML_VERSION
from rl_agent import MODELS_DIR, LOGS_DIR
from backtest_ml import RESULTS_DIR, _safe_print

# ── Konfiguration ────────���───────────────────────────────────────────────────

TRADES_LOG       = Path("trades_rl.csv")
STATE_FILE       = Path("live_rl_state.json")
REPORTS_DIR      = Path("reports") / "monthly"
ALERTS_LOG       = LOGS_DIR / "alerts.json"
REFRESH_INTERVAL = 10   # Sekunden

# Degradation-Schwellen
SHARPE_ALERT_THRESH   = 0.0    # Rolling Sharpe < 0 -> Warning
DD_ALERT_THRESH       = 15.0   # Drawdown > 15% -> Warning
DEVIATION_SIGMA       = 2.0    # > 2 Std-Abweichungen -> Re-Training vorziehen

# Backtest-Referenzwerte (aus RL-Only Backtest)
BACKTEST_REF = {
    "sharpe":         0.89,
    "cagr_pct":       12.86,
    "max_dd_pct":     18.55,
    "monthly_return":  1.01,  # ~12.86% / 12
}

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
ALERTS_LOG.parent.mkdir(exist_ok=True)

logger = logging.getLogger("monitor")


# ── Trade-Daten laden ──────────────��─────────────────────────────────────────

def load_trades() -> pd.DataFrame:
    """Laedt trades_rl.csv als DataFrame."""
    if not TRADES_LOG.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(TRADES_LOG, parse_dates=["timestamp"])
        return df
    except Exception:
        return pd.DataFrame()


def load_equity_curve() -> pd.DataFrame:
    """Laedt die Equity-Kurve aus den Backtest-Ergebnissen oder Live-Trades."""
    # Erst Live-Equity versuchen
    live_eq = Path("live_equity.csv")
    if live_eq.exists():
        try:
            return pd.read_csv(live_eq, parse_dates=["date"])
        except Exception:
            pass

    # Fallback: RL-Backtest Equity
    bt_eq = RESULTS_DIR / "rl_equity.csv"
    if bt_eq.exists():
        try:
            return pd.read_csv(bt_eq, parse_dates=["date"])
        except Exception:
            pass

    return pd.DataFrame()


# ── Metriken berechnen ─────────���─────────────────────────────────────────────

class PerformanceMetrics:
    """Berechnet Live-Performance-Metriken."""

    def __init__(self, trades: pd.DataFrame, equity_curve: pd.DataFrame):
        self.trades = trades
        self.equity = equity_curve

    def rolling_sharpe(self, window_days: int = 30) -> float:
        """Rolling Sharpe der letzten N Tage."""
        if self.equity.empty or "equity" not in self.equity.columns:
            return 0.0

        eq = self.equity.tail(window_days)
        if len(eq) < 5:
            return 0.0

        returns = eq["equity"].pct_change().dropna()
        if returns.std() < 1e-9:
            return 0.0

        return float(returns.mean() / returns.std() * np.sqrt(252))

    def current_drawdown(self) -> float:
        """Aktueller Drawdown in %."""
        if self.equity.empty or "equity" not in self.equity.columns:
            return 0.0

        eq = self.equity["equity"]
        peak = eq.cummax()
        dd = (eq - peak) / peak * 100
        return float(dd.iloc[-1]) if len(dd) > 0 else 0.0

    def win_rate_last_n(self, n: int = 20) -> Tuple[float, int, int]:
        """Win Rate der letzten N geschlossenen Trades. Returns: (rate, wins, total)."""
        if self.trades.empty or "pnl" not in self.trades.columns:
            return 0.0, 0, 0

        sells = self.trades[self.trades["action"] == "SELL"].tail(n)
        if sells.empty:
            return 0.0, 0, 0

        wins = int((sells["pnl"] > 0).sum())
        total = len(sells)
        rate = wins / total * 100 if total > 0 else 0.0
        return rate, wins, total

    def total_return(self) -> float:
        """Gesamt-Return in %."""
        if self.equity.empty or len(self.equity) < 2:
            return 0.0
        first = self.equity["equity"].iloc[0]
        last = self.equity["equity"].iloc[-1]
        return (last / first - 1) * 100 if first > 0 else 0.0

    def regime_status(self) -> str:
        """Aktueller Regime-Status."""
        if self.trades.empty or "regime" not in self.trades.columns:
            return "unknown"
        return str(self.trades["regime"].iloc[-1])

    def deviation_from_backtest(self) -> Tuple[float, bool]:
        """
        Berechnet Abweichung der Live-Performance vom Backtest.
        Returns: (sigma_deviation, trigger_retrain)
        """
        rolling_s = self.rolling_sharpe(30)
        expected_s = BACKTEST_REF["sharpe"]

        # Annahme: Backtest-Sharpe hat ~0.3 Std-Abweichung zwischen Folds
        backtest_std = 0.30
        if backtest_std < 1e-9:
            return 0.0, False

        deviation = (expected_s - rolling_s) / backtest_std
        return float(deviation), deviation > DEVIATION_SIGMA


# ── Alerts ──────────��────────────────────────────���───────────────────────────

def _log_alert(level: str, message: str) -> None:
    """Loggt einen Alert in die Console und alerts.json."""
    alert = {
        "timestamp": datetime.now().isoformat(),
        "level":     level,
        "message":   message,
    }

    # Console
    if level == "WARNING":
        _safe_print(f"  [!] WARNING: {message}")
    elif level == "CRITICAL":
        _safe_print(f"  [!!!] CRITICAL: {message}")
    else:
        _safe_print(f"  [i] {message}")

    # JSON-Log
    alerts = []
    if ALERTS_LOG.exists():
        try:
            alerts = json.loads(ALERTS_LOG.read_text(encoding="utf-8"))
        except Exception:
            pass
    alerts.append(alert)
    # Nur letzte 500 behalten
    alerts = alerts[-500:]
    ALERTS_LOG.write_text(json.dumps(alerts, indent=2), encoding="utf-8")

    logger.log(
        logging.WARNING if level == "WARNING" else
        logging.CRITICAL if level == "CRITICAL" else logging.INFO,
        message
    )


def check_degradation(metrics: PerformanceMetrics) -> List[str]:
    """Prueft auf Performance-Degradation. Returns: Liste von Alerts."""
    alerts = []

    # Rolling Sharpe
    rolling_s = metrics.rolling_sharpe(30)
    if rolling_s < SHARPE_ALERT_THRESH:
        msg = f"Rolling 30d Sharpe = {rolling_s:.2f} (unter {SHARPE_ALERT_THRESH})"
        _log_alert("WARNING", msg)
        alerts.append(msg)

    # Drawdown
    dd = metrics.current_drawdown()
    if abs(dd) > DD_ALERT_THRESH:
        msg = f"Drawdown = {dd:.1f}% (ueber -{DD_ALERT_THRESH}%)"
        _log_alert("WARNING", msg)
        alerts.append(msg)

    # Backtest-Abweichung
    deviation, trigger = metrics.deviation_from_backtest()
    if trigger:
        msg = (f"Live-Performance weicht {deviation:.1f} Sigma vom Backtest ab. "
               f"Re-Training empfohlen!")
        _log_alert("CRITICAL", msg)
        alerts.append(msg)

    return alerts


# ── Monatlicher Report ────���──────────────────────────────────────────────────

def generate_monthly_report(
    metrics: PerformanceMetrics,
    month: Optional[str] = None,
) -> Path:
    """Generiert einen monatlichen Performance-Report."""
    if month is None:
        month = datetime.now().strftime("%Y-%m")

    report = {
        "month":            month,
        "generated":        datetime.now().isoformat(),
        "ml_version":       ML_VERSION,
        "rolling_sharpe_30d": round(metrics.rolling_sharpe(30), 3),
        "current_drawdown":   round(metrics.current_drawdown(), 2),
        "total_return_pct":   round(metrics.total_return(), 2),
        "regime":             metrics.regime_status(),
    }

    win_rate, wins, total = metrics.win_rate_last_n(20)
    report["win_rate_last_20"] = round(win_rate, 1)
    report["wins_last_20"]     = wins
    report["total_last_20"]    = total

    deviation, trigger = metrics.deviation_from_backtest()
    report["backtest_deviation_sigma"] = round(deviation, 2)
    report["retrain_recommended"]      = trigger

    # Backtest-Referenz
    report["backtest_ref"] = BACKTEST_REF

    # Retrain-History
    retrain_log = LOGS_DIR / "retrain_history.json"
    if retrain_log.exists():
        try:
            history = json.loads(retrain_log.read_text(encoding="utf-8"))
            if history:
                last = history[-1]
                report["last_retrain"] = last.get("timestamp", "unknown")
                report["last_retrain_adopted"] = last.get("adopted", False)
        except Exception:
            pass

    # Speichern
    report_file = REPORTS_DIR / f"report_{month}.json"
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    _safe_print(f"\n  Monatlicher Report: {report_file}")
    return report_file


# ── Live Dashboard (Terminal) ────────────────────────────────────────────────

def run_dashboard() -> None:
    """Live-Dashboard im Terminal mit Auto-Refresh."""
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.layout import Layout
        from rich.panel import Panel
        from rich.live import Live
        from rich.text import Text
        HAS_RICH = True
    except ImportError:
        HAS_RICH = False

    running = True

    def _stop(signum, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    if not HAS_RICH:
        _run_simple_dashboard()
        return

    console = Console()

    with Live(console=console, refresh_per_second=0.5) as live:
        while running:
            trades = load_trades()
            equity_df = load_equity_curve()
            metrics = PerformanceMetrics(trades, equity_df)

            # State laden
            state_data = {}
            if STATE_FILE.exists():
                try:
                    state_data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                except Exception:
                    pass

            # Metriken
            rolling_s = metrics.rolling_sharpe(30)
            dd = metrics.current_drawdown()
            win_rate, wins, total = metrics.win_rate_last_n(20)
            total_ret = metrics.total_return()
            regime = metrics.regime_status()
            deviation, retrain_trigger = metrics.deviation_from_backtest()

            # Haupttabelle
            table = Table(title="GAMEBREAKING RL MONITOR", title_style="bold cyan")
            table.add_column("Metrik", style="bold")
            table.add_column("Wert", justify="right")
            table.add_column("Status", justify="center")

            # Sharpe
            s_style = "green" if rolling_s > 0.5 else "yellow" if rolling_s > 0 else "red bold"
            s_status = "OK" if rolling_s > 0 else "WARNUNG"
            table.add_row("Rolling 30d Sharpe", f"{rolling_s:.3f}",
                          Text(s_status, style=s_style))

            # Drawdown
            dd_style = "green" if abs(dd) < 10 else "yellow" if abs(dd) < 15 else "red bold"
            dd_status = "OK" if abs(dd) < 10 else "WARNUNG" if abs(dd) < 15 else "KRITISCH"
            table.add_row("Drawdown", f"{dd:.1f}%",
                          Text(dd_status, style=dd_style))

            # Win Rate
            wr_style = "green" if win_rate > 50 else "yellow" if win_rate > 40 else "red"
            table.add_row("Win Rate (20 Trades)", f"{win_rate:.0f}% ({wins}/{total})",
                          Text("OK" if win_rate > 45 else "NIEDRIG", style=wr_style))

            # Total Return
            tr_style = "green" if total_ret > 0 else "red"
            table.add_row("Gesamt-Return", f"{total_ret:.2f}%",
                          Text("+" if total_ret > 0 else "-", style=tr_style))

            # Regime
            r_style = {"bull": "green", "sideways": "yellow",
                        "bear": "red", "crash": "red bold"}.get(regime, "white")
            table.add_row("Regime", regime.upper(),
                          Text(regime.upper(), style=r_style))

            # Modus
            mode = state_data.get("mode", "rl")
            m_style = "green" if mode == "rl" else "red bold"
            table.add_row("Trading-Modus", mode.upper(),
                          Text("AKTIV" if mode == "rl" else "FALLBACK", style=m_style))

            # Backtest-Deviation
            dev_style = "green" if deviation < 1.5 else "yellow" if deviation < 2.0 else "red bold"
            table.add_row("Backtest-Abweichung", f"{deviation:.1f} Sigma",
                          Text("RE-TRAIN!" if retrain_trigger else "OK", style=dev_style))

            # Consecutive Losses
            cl = state_data.get("consecutive_losses", 0)
            cl_style = "green" if cl < 3 else "yellow" if cl < 5 else "red bold"
            table.add_row("Verluste in Folge", str(cl),
                          Text("OK" if cl < 3 else "ACHTUNG", style=cl_style))

            # Letzte Trades
            trades_table = Table(title="Letzte Trades", title_style="bold")
            trades_table.add_column("Zeit")
            trades_table.add_column("Ticker")
            trades_table.add_column("Action")
            trades_table.add_column("Qty", justify="right")
            trades_table.add_column("Preis", justify="right")
            trades_table.add_column("P&L", justify="right")

            if not trades.empty:
                for _, row in trades.tail(8).iterrows():
                    pnl = row.get("pnl", 0)
                    pnl_style = "green" if pnl > 0 else "red" if pnl < 0 else "white"
                    ts = str(row.get("timestamp", ""))[:19]
                    trades_table.add_row(
                        ts,
                        str(row.get("ticker", "")),
                        str(row.get("action", "")),
                        str(int(row.get("qty", 0))),
                        f"${row.get('price', 0):.2f}",
                        Text(f"${pnl:.2f}", style=pnl_style),
                    )

            # Layout
            from rich.columns import Columns
            layout = Columns([
                Panel(table, title="Performance", border_style="cyan"),
                Panel(trades_table, title="Trade-Log", border_style="blue"),
            ], equal=True)

            now = datetime.now().strftime("%H:%M:%S")
            header = Text(f"  GAMEBREAKING Monitor | {now} | Refresh: {REFRESH_INTERVAL}s",
                          style="bold white on blue")

            from rich.console import Group
            live.update(Group(header, layout))
            time.sleep(REFRESH_INTERVAL)


def _run_simple_dashboard() -> None:
    """Einfaches Dashboard ohne Rich."""
    running = True
    def _stop(s, f):
        nonlocal running
        running = False
    signal.signal(signal.SIGINT, _stop)

    while running:
        os.system("cls" if os.name == "nt" else "clear")
        trades = load_trades()
        equity_df = load_equity_curve()
        metrics = PerformanceMetrics(trades, equity_df)

        now = datetime.now().strftime("%H:%M:%S")
        rolling_s = metrics.rolling_sharpe(30)
        dd = metrics.current_drawdown()
        win_rate, wins, total = metrics.win_rate_last_n(20)

        _safe_print(f"\n  GAMEBREAKING RL MONITOR [{now}]")
        _safe_print("  " + "=" * 40)
        _safe_print(f"  Rolling 30d Sharpe: {rolling_s:.3f}")
        _safe_print(f"  Drawdown:          {dd:.1f}%")
        _safe_print(f"  Win Rate (20):     {win_rate:.0f}% ({wins}/{total})")
        _safe_print(f"  Gesamt-Return:     {metrics.total_return():.2f}%")
        _safe_print(f"  Regime:            {metrics.regime_status()}")
        _safe_print("  " + "=" * 40)

        # Alerts pruefen
        alerts = check_degradation(metrics)
        if alerts:
            _safe_print("\n  ALERTS:")
            for a in alerts:
                _safe_print(f"    ! {a}")

        time.sleep(REFRESH_INTERVAL)


# ── CLI ──────────────────────────────────��───────────────────────────────────

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Gamebreaking RL Monitor Dashboard")
    parser.add_argument("--report", action="store_true",
                        help="Monatlichen Report generieren")
    parser.add_argument("--check", action="store_true",
                        help="Einmal-Check (Degradation pruefen)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    trades = load_trades()
    equity_df = load_equity_curve()
    metrics = PerformanceMetrics(trades, equity_df)

    if args.report:
        generate_monthly_report(metrics)
        return

    if args.check:
        _safe_print("\n  GAMEBREAKING RL Degradation-Check")
        _safe_print("  " + "=" * 40)
        _safe_print(f"  Rolling 30d Sharpe: {metrics.rolling_sharpe(30):.3f}")
        _safe_print(f"  Drawdown:          {metrics.current_drawdown():.1f}%")
        win_rate, wins, total = metrics.win_rate_last_n(20)
        _safe_print(f"  Win Rate (20):     {win_rate:.0f}% ({wins}/{total})")

        alerts = check_degradation(metrics)
        if not alerts:
            _safe_print("  Keine Degradation erkannt.")
        _safe_print("")
        return

    # Live Dashboard
    run_dashboard()


if __name__ == "__main__":
    main()
