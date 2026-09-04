#!/usr/bin/env python3
"""
gamebreaking.py  --  Unified CLI fuer Gamebreaking Trading System
=================================================================
Stufe 4+5.1: Daily RL + Intraday RL parallel

Kommandos:
  python gamebreaking.py start    # Startet RL-Trader + Intraday-Trader + Monitor
  python gamebreaking.py status   # Zeigt aktuellen Status
  python gamebreaking.py stop     # Faehrt alles sauber runter (Positionen bleiben offen)

Architektur:
  gamebreaking.py (Orchestrator)
    |-- live_core_trader.py       Daily Core (regelbasiert, ML_VERSION="core")
    |-- live_rl_trader.py         Daily RL-Agent Trading Loop (ML_VERSION="rl")
    |-- live_intraday_trader.py   Intraday RL-Agent (5min Takt, 09:30-15:30 EST)
    |-- monitor_dashboard.py      Performance-Monitoring
    |-- auto_retrain.py           Monatliches Re-Training (bei Bedarf)
"""

from __future__ import annotations

import os
import sys
import json
import signal
import subprocess
import time
from datetime import datetime, date
from pathlib import Path
from typing import Optional, List

sys.path.insert(0, str(Path(__file__).parent))

from config import ML_VERSION, PAPER_MODE

# ── Pfade ────────────────────────────────────────────────────────────────────

PID_FILE       = Path("gamebreaking.pid")
STATE_FILE     = Path("live_rl_state.json")
TRADES_LOG     = Path("trades_rl.csv")
RETRAIN_LOG    = Path("logs") / "retrain_history.json"
MODELS_DIR     = Path("models")
RESULTS_DIR    = Path("backtest_results")
REPORTS_DIR    = Path("reports") / "monthly"


def _safe_print(msg: str) -> None:
    try:
        print(msg, flush=True)
    except Exception:
        pass


# ── Process Management ───────────────────────────────────────────────────────

def _save_pids(pids: dict) -> None:
    PID_FILE.write_text(json.dumps(pids, indent=2), encoding="utf-8")


def _load_pids() -> dict:
    if PID_FILE.exists():
        try:
            return json.loads(PID_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _is_running(pid: int) -> bool:
    """Prueft ob ein Prozess laeuft."""
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ProcessLookupError):
        return False


# ── Re-Training Check ────────────────────────────────────────────────────────

def _retrain_due() -> bool:
    """Prueft ob Re-Training faellig ist (>30 Tage seit letztem)."""
    if not RETRAIN_LOG.exists():
        return True

    try:
        history = json.loads(RETRAIN_LOG.read_text(encoding="utf-8"))
        if not history:
            return True
        last = history[-1]
        last_date = datetime.fromisoformat(last["timestamp"]).date()
        days_since = (date.today() - last_date).days
        return days_since >= 30
    except Exception:
        return True


# ── START ────────────────────────────────────────────────────────────────────

def cmd_start(args: List[str]) -> None:
    """Startet RL-Trader + Monitor und prueft Re-Training."""
    _safe_print("\n" + "=" * 60)
    _safe_print("  GAMEBREAKING — Starting Trading System")
    _safe_print("=" * 60)
    _safe_print(f"  ML-Version:  {ML_VERSION}")
    _safe_print(f"  Paper-Mode:  {PAPER_MODE}")
    _safe_print(f"  Zeitpunkt:   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    _safe_print("")

    # Pruefen ob bereits laeuft
    pids = _load_pids()
    running_procs = {k: v for k, v in pids.items() if _is_running(v)}
    if running_procs:
        _safe_print("  WARNUNG: Folgende Prozesse laufen bereits:")
        for name, pid in running_procs.items():
            _safe_print(f"    {name}: PID {pid}")
        _safe_print("  Stoppe zuerst mit: python gamebreaking.py stop")
        _safe_print("")
        return

    new_pids = {}
    python = sys.executable

    # 1. Re-Training pruefen (nur fuer den RL-Pfad relevant)
    if ML_VERSION == "core":
        _safe_print("[1/3] Re-Training uebersprungen (regelbasierter Core braucht kein Modell).")
    elif _retrain_due():
        _safe_print("[1/3] Re-Training faellig! Starte im Hintergrund ...")
        proc = subprocess.Popen(
            [python, "auto_retrain.py"],
            stdout=open("logs/retrain_stdout.log", "w"),
            stderr=subprocess.STDOUT,
            cwd=str(Path(__file__).parent),
        )
        new_pids["retrain"] = proc.pid
        _safe_print(f"  auto_retrain.py gestartet (PID {proc.pid})")
    else:
        _safe_print("[1/3] Re-Training nicht faellig. Letzte Durchfuehrung aktuell.")

    # 2. Daily-Trader starten (Core = regelbasiert, sonst RL-Agent)
    if ML_VERSION == "core":
        _safe_print("[2/4] Starte Daily Core-Trader (regelbasiert, 15-min Takt) ...")
        trader_script = "live_core_trader.py"
        trader_args = [python, trader_script, "--interval", "900"]
    else:
        _safe_print("[2/4] Starte Daily RL Live-Trader ...")
        trader_script = "live_rl_trader.py"
        trader_args = [python, trader_script, "--interval", "30"]
    # Extra args durchreichen
    if "--once" in args:
        trader_args.append("--once")

    proc_trader = subprocess.Popen(
        trader_args,
        stdout=open("logs/trader_stdout.log", "w"),
        stderr=subprocess.STDOUT,
        cwd=str(Path(__file__).parent),
    )
    new_pids["trader"] = proc_trader.pid
    _safe_print(f"  {trader_script} gestartet (PID {proc_trader.pid})")

    # 3. Intraday RL-Trader starten (Stufe 5.1)
    intraday_model_exists = any(
        Path("models").glob("rl_intraday_fold_*.zip")
    )
    if intraday_model_exists:
        _safe_print("[3/4] Starte Intraday RL-Trader (5min, 09:30-15:30 EST) ...")
        intraday_args = [python, "live_intraday_trader.py", "--interval", "300"]
        if "--once" in args:
            intraday_args.append("--once")
        proc_intraday = subprocess.Popen(
            intraday_args,
            stdout=open("logs/intraday_trader_stdout.log", "w"),
            stderr=subprocess.STDOUT,
            cwd=str(Path(__file__).parent),
        )
        new_pids["intraday_trader"] = proc_intraday.pid
        _safe_print(f"  live_intraday_trader.py gestartet (PID {proc_intraday.pid})")
    else:
        _safe_print("[3/4] Kein Intraday-Modell vorhanden (rl_intraday_fold_*.zip).")
        _safe_print("  Training: python rl_agent.py --intraday --tickers AAPL TSLA NVDA AMD GME "
                    "--start 2024-01-01 --end 2026-03-29 --n-timesteps 300000 --n-seeds 3")

    # 4. Monitor starten
    _safe_print("[4/4] Starte Performance-Monitor ...")
    proc_monitor = subprocess.Popen(
        [python, "monitor_dashboard.py"],
        stdout=open("logs/monitor_stdout.log", "w"),
        stderr=subprocess.STDOUT,
        cwd=str(Path(__file__).parent),
    )
    new_pids["monitor"] = proc_monitor.pid
    _safe_print(f"  monitor_dashboard.py gestartet (PID {proc_monitor.pid})")

    # PIDs speichern
    _save_pids(new_pids)

    _safe_print("\n" + "=" * 60)
    _safe_print("  System gestartet!")
    _safe_print(f"  PIDs gespeichert in {PID_FILE}")
    _safe_print("  Logs in logs/trader_stdout.log, logs/intraday_trader_stdout.log, logs/monitor_stdout.log")
    _safe_print("")
    _safe_print("  Status:  python gamebreaking.py status")
    _safe_print("  Stop:    python gamebreaking.py stop")
    _safe_print("=" * 60 + "\n")


# ── STATUS ───────────────────────────────────────────────────────────────────

def cmd_status(args: List[str]) -> None:
    """Zeigt aktuellen System-Status."""
    _safe_print("\n" + "=" * 60)
    _safe_print("  GAMEBREAKING — System Status")
    _safe_print("=" * 60)

    # Prozesse
    pids = _load_pids()
    _safe_print("\n  Prozesse:")
    if not pids:
        _safe_print("    Keine aktiven Prozesse gefunden.")
    else:
        for name, pid in pids.items():
            status = "RUNNING" if _is_running(pid) else "STOPPED"
            style = status
            _safe_print(f"    {name:<12} PID {pid:<8} [{status}]")

    # Trading-Modus
    _safe_print(f"\n  ML-Version:  {ML_VERSION}")
    _safe_print(f"  Paper-Mode:  {PAPER_MODE}")

    # Trader State
    if STATE_FILE.exists():
        try:
            state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            _safe_print(f"\n  Trading-Modus:     {state.get('mode', 'unknown').upper()}")
            _safe_print(f"  Verluste in Folge: {state.get('consecutive_losses', 0)}")
            _safe_print(f"  Drawdown:          {state.get('current_dd_pct', 0):.1f}%")
            _safe_print(f"  Total Trades:      {state.get('total_trades', 0)}")
            _safe_print(f"  Winning Trades:    {state.get('winning_trades', 0)}")
            _safe_print(f"  Letzter Zyklus:    {state.get('last_cycle', 'n/a')}")
            if state.get("fallback_reason"):
                _safe_print(f"  Fallback-Grund:    {state['fallback_reason']}")
        except Exception:
            _safe_print("  Trader-State: nicht lesbar")
    else:
        _safe_print("  Trader-State: nicht vorhanden (noch nicht gestartet)")

    # Regime
    _safe_print("\n  Regime-Status:")
    regime_report = RESULTS_DIR / "rl_report.json"
    if regime_report.exists():
        try:
            rr = json.loads(regime_report.read_text(encoding="utf-8"))
            folds = rr.get("fold_reports", [])
            if folds:
                last = folds[-1]
                _safe_print(f"    Letzter Fold:    {last.get('test_start', '?')} - {last.get('test_end', '?')}")
                _safe_print(f"    Val-Sharpe:      {last.get('val_sharpe', 0):.3f}")
                _safe_print(f"    OOS-Sharpe:      {last.get('oos_sharpe', 0):.3f}")
        except Exception:
            pass

    # Offene Positionen (aus Trades-Log)
    if TRADES_LOG.exists():
        try:
            import csv
            with open(TRADES_LOG, encoding="utf-8") as f:
                reader = csv.DictReader(f)
                trades = list(reader)
            if trades:
                _safe_print(f"\n  Trades gesamt: {len(trades)}")
                _safe_print(f"  Letzter Trade: {trades[-1].get('timestamp', '?')[:19]} "
                            f"{trades[-1].get('action', '?')} {trades[-1].get('ticker', '?')}")
        except Exception:
            pass

    # Naechstes Re-Training
    _safe_print("\n  Re-Training:")
    if RETRAIN_LOG.exists():
        try:
            history = json.loads(RETRAIN_LOG.read_text(encoding="utf-8"))
            if history:
                last = history[-1]
                _safe_print(f"    Letztes:   {last.get('timestamp', '?')[:19]}")
                _safe_print(f"    Ergebnis:  {'Uebernommen' if last.get('adopted') else 'Abgelehnt'}")
                _safe_print(f"    Champion:  {last.get('champion_sharpe', '?')}")
                _safe_print(f"    Challenger:{last.get('challenger_sharpe', '?')}")
        except Exception:
            pass

    due = _retrain_due()
    _safe_print(f"    Faellig:   {'JA' if due else 'Nein'}")

    # Modelle (Daily)
    model_files = sorted(MODELS_DIR.glob("rl_agent_fold_*.zip"))
    _safe_print(f"\n  RL-Modelle (Daily):    {len(model_files)} Fold-Modelle")
    for mf in model_files[-3:]:
        size_kb = mf.stat().st_size / 1024
        _safe_print(f"    {mf.name} ({size_kb:.0f} KB)")

    # Modelle (Intraday)
    intraday_models = sorted(MODELS_DIR.glob("rl_intraday_fold_*.zip"))
    _safe_print(f"\n  RL-Modelle (Intraday): {len(intraday_models)} Fold-Modelle")
    for mf in intraday_models[-3:]:
        size_kb = mf.stat().st_size / 1024
        _safe_print(f"    {mf.name} ({size_kb:.0f} KB)")
    if not intraday_models:
        _safe_print("    (Kein Intraday-Modell -- Training benoetigt)")

    # Monthly Reports
    reports = sorted(REPORTS_DIR.glob("report_*.json"))
    if reports:
        _safe_print(f"\n  Monthly Reports: {len(reports)}")
        _safe_print(f"    Neuester: {reports[-1].name}")

    _safe_print("\n" + "=" * 60 + "\n")


# ── STOP ─────────────────────────────────────────────────────────────────────

def cmd_stop(args: List[str]) -> None:
    """Faehrt alle Prozesse sauber runter. Positionen bleiben offen."""
    _safe_print("\n" + "=" * 60)
    _safe_print("  GAMEBREAKING — Stopping Trading System")
    _safe_print("=" * 60)
    _safe_print("  Positionen bleiben OFFEN.")
    _safe_print("")

    pids = _load_pids()
    if not pids:
        _safe_print("  Keine aktiven Prozesse gefunden.")
        _safe_print("=" * 60 + "\n")
        return

    for name, pid in pids.items():
        if _is_running(pid):
            try:
                # Sanftes SIGTERM
                if sys.platform == "win32":
                    subprocess.run(["taskkill", "/PID", str(pid)],
                                   capture_output=True, timeout=5)
                else:
                    os.kill(pid, signal.SIGTERM)
                _safe_print(f"  {name:<12} PID {pid} -> SIGTERM gesendet")
            except Exception as e:
                _safe_print(f"  {name:<12} PID {pid} -> Fehler: {e}")
        else:
            _safe_print(f"  {name:<12} PID {pid} -> bereits gestoppt")

    # Warten
    _safe_print("\n  Warte 3 Sekunden auf sauberes Shutdown ...")
    time.sleep(3)

    # Force-Kill falls noch laeuft
    for name, pid in pids.items():
        if _is_running(pid):
            try:
                if sys.platform == "win32":
                    subprocess.run(["taskkill", "/F", "/PID", str(pid)],
                                   capture_output=True, timeout=5)
                else:
                    os.kill(pid, signal.SIGKILL)
                _safe_print(f"  {name:<12} PID {pid} -> Force-Kill")
            except Exception:
                pass

    # PID-File aufraeumen
    PID_FILE.unlink(missing_ok=True)
    _safe_print("\n  Alle Prozesse gestoppt. PID-File entfernt.")
    _safe_print("=" * 60 + "\n")


# ── CLI ──────────────────────────────────────────────────────────────────────

COMMANDS = {
    "start":  cmd_start,
    "status": cmd_status,
    "stop":   cmd_stop,
}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        _safe_print("\n  GAMEBREAKING Trading System (Stufe 4)")
        _safe_print("")
        _safe_print("  Verwendung:")
        _safe_print("    python gamebreaking.py start    Startet RL-Trader + Monitor")
        _safe_print("    python gamebreaking.py status   Zeigt aktuellen Status")
        _safe_print("    python gamebreaking.py stop     Faehrt alles runter")
        _safe_print("")
        return

    cmd = sys.argv[1]
    extra_args = sys.argv[2:]

    # Logs-Verzeichnis sicherstellen
    Path("logs").mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    COMMANDS[cmd](extra_args)


if __name__ == "__main__":
    main()
