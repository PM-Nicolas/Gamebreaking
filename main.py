#!/usr/bin/env python3
"""
main.py  -  GAMEBREAKING Master Launcher
=========================================
Startup-Menü: Stocks / Forecast / Beides

Architektur:
  main.py (Watchdog)
    STOCKS-Modus:
      |-- dashboard.py          [clientId=11]  Live-Portfolio-Anzeige
      |-- analyst_stocks.py     [clientId=20]  Hot-Reload Signal-Engine (Aktien)
      |-- executor_stocks.py    [clientId=30]  The Sniper / Order-Execution (Aktien)

    FORECAST-Modus:
      |-- dashboard.py          [clientId=11]  Live-Portfolio + Forecast-Panel
      |-- forecast_analyst.py   [clientId=21]  ForecastEx Event Contract Scanner
      |-- forecast_executor.py  [clientId=31]  ForecastEx Order-Execution

    BEIDES-Modus:
      Alle 6 Prozesse gleichzeitig

Shutdown-Protokoll:
  Ctrl+C -> shutdown.flag schreiben -> executor(s) exportieren
         -> 15s warten -> alle Prozesse terminieren
"""

import sys, os
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import subprocess, time, datetime, signal
from pathlib import Path

# ── Konfiguration ──────────────────────────────────────────────────────────────
BASE_DIR         = Path(__file__).parent
LOGS_DIR         = BASE_DIR / "logs"
SHUTDOWN_FLAG    = BASE_DIR / "shutdown.flag"
EXCEL_WAIT_S     = 20
RESTART_DELAY_S  = 10
MONITOR_INTERVAL = 4

# Prozess-Gruppen
SCRIPTS_STOCKS: dict[str, str] = {
    "dashboard":       "dashboard.py",
    "quant_scanner":   "quant_scanner.py",
    "analyst_stocks":  "analyst_stocks.py",
    "executor_stocks": "executor_stocks.py",
}

SCRIPTS_FORECAST: dict[str, str] = {
    "dashboard":          "dashboard.py",
    "forecast_analyst":   "forecast_analyst.py",
    "forecast_executor":  "forecast_executor.py",
}

SCRIPTS_ALL: dict[str, str] = {
    "dashboard":          "dashboard.py",
    "quant_scanner":      "quant_scanner.py",
    "analyst_stocks":     "analyst_stocks.py",
    "executor_stocks":    "executor_stocks.py",
    "forecast_analyst":   "forecast_analyst.py",
    "forecast_executor":  "forecast_executor.py",
}

# ── ANSI Farben ────────────────────────────────────────────────────────────────
try:
    import ctypes
    ctypes.windll.kernel32.SetConsoleMode(
        ctypes.windll.kernel32.GetStdHandle(-11), 7
    )
    _ANSI = True
except Exception:
    _ANSI = False

def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _ANSI else text

GREEN   = lambda t: _c("92", t)
YELLOW  = lambda t: _c("93", t)
RED     = lambda t: _c("91", t)
CYAN    = lambda t: _c("96", t)
MAGENTA = lambda t: _c("95", t)
BOLD    = lambda t: _c("1",  t)


# ── Hilfsfunktionen ────────────────────────────────────────────────────────────
def _now() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")

def _now_cet() -> datetime.datetime:
    """Lokale PC-Zeit (Berlin/Heidelberg). Korrekt für CET und CEST."""
    return datetime.datetime.now()

def is_market_hours() -> bool:
    """NYSE offen 14:30-21:00 Lokalzeit MEZ/MESZ (entspricht 09:30-16:00 ET)."""
    n = _now_cet()
    if n.weekday() >= 5:
        return False
    return (n.replace(hour=14, minute=30, second=0, microsecond=0)
            <= n <=
            n.replace(hour=21, minute=0, second=0, microsecond=0))

def _launch(name: str, script: str) -> subprocess.Popen:
    # Dashboard bekommt das Terminal (screen=True braucht echten stdout).
    # Alle anderen Prozesse schreiben in logs/<name>.log damit ihr Output
    # nicht in Rich's Alternate-Screen-Buffer blutet und das Dashboard stört.
    if name == "dashboard":
        stdout = stderr = None   # Terminal erbt
    else:
        LOGS_DIR.mkdir(exist_ok=True)
        log_fh = open(LOGS_DIR / f"{name}.log", "a", encoding="utf-8", buffering=1)
        stdout = log_fh
        stderr = log_fh
    p = subprocess.Popen(
        [sys.executable, str(BASE_DIR / script)],
        cwd=str(BASE_DIR),
        stdout=stdout,
        stderr=stderr,
        creationflags=0,
    )
    return p

def _status_line(name: str, p: subprocess.Popen) -> str:
    alive = p.poll() is None
    state = GREEN("RUNNING") if alive else RED(f"DEAD (exit={p.returncode})")
    return f"  [{p.pid:6d}] {name:<20s}  {state}"


# ── Startup-Menü ───────────────────────────────────────────────────────────────
def _print_menu() -> str:
    print("\n" + "=" * 64)
    print(BOLD(CYAN("  GAMEBREAKING TRADING SYSTEM  –  STARTUP")))
    print("=" * 64)
    print(f"\n  Welchen Modus möchtest du starten?\n")
    print(f"  {BOLD('[1]')}  {GREEN('Stocks')}       "
          f"– Aktien & Krypto  (analyst_stocks + executor_stocks)")
    print(f"  {BOLD('[2]')}  {MAGENTA('Forecast')}     "
          f"– ForecastTrader   (forecast_analyst + forecast_executor)")
    print(f"  {BOLD('[3]')}  {YELLOW('Beides')}        "
          f"– Stocks + Forecast gleichzeitig")
    print(f"\n  {BOLD('[q]')}  Beenden\n")
    print("=" * 64)

    while True:
        try:
            choice = input("  Eingabe [1/2/3/q]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            choice = "q"

        if choice in ("1", "2", "3", "q"):
            return choice
        print(f"  {RED('Ungültige Eingabe.')} Bitte 1, 2, 3 oder q eingeben.")


def _select_scripts(choice: str) -> dict[str, str]:
    if choice == "1":
        return SCRIPTS_STOCKS
    if choice == "2":
        return SCRIPTS_FORECAST
    return SCRIPTS_ALL   # "3" oder default


# ── Banner ─────────────────────────────────────────────────────────────────────
def _print_banner(procs: dict[str, subprocess.Popen], mode_label: str) -> None:
    print("\n" + "=" * 64)
    print(BOLD(CYAN(f"  GAMEBREAKING  –  {mode_label}")))
    print(f"  Start:  {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} (Lokalzeit)")
    print(f"  Markt:  {'OFFEN 14:30-21:00' if is_market_hours() else 'GESCHLOSSEN'}  [Bot-Zeit: {_now_cet().strftime('%H:%M:%S')}]")
    print("=" * 64)
    for name, p in procs.items():
        print(_status_line(name, p))
    print("=" * 64)
    print(f"  {YELLOW('[Ctrl+C]')} Sauberer Shutdown")
    print("=" * 64 + "\n")


# ── Health Monitor ─────────────────────────────────────────────────────────────
def _check_health(
    procs: dict[str, subprocess.Popen],
    scripts: dict[str, str],
) -> dict[str, subprocess.Popen]:
    for name in list(procs):
        p = procs[name]
        if p.poll() is not None:
            code = p.returncode
            print(
                f"\n[{_now()}] {RED('[CRASH]')} {name} "
                f"(exit={code}) -> Neustart in {RESTART_DELAY_S}s"
            )
            time.sleep(RESTART_DELAY_S)
            procs[name] = _launch(name, scripts[name])
            print(
                f"[{_now()}] {GREEN('[RESTART]')} {name} "
                f"(PID={procs[name].pid})"
            )
    return procs


# ── Shutdown-Sequenz ───────────────────────────────────────────────────────────
def _shutdown(procs: dict[str, subprocess.Popen]) -> None:
    print(f"\n[{_now()}] {YELLOW('[SHUTDOWN]')} System wird beendet...")

    SHUTDOWN_FLAG.write_text(
        datetime.datetime.now().isoformat(), encoding="utf-8"
    )
    print(f"[{_now()}] {YELLOW('[SHUTDOWN]')} shutdown.flag gesetzt – "
          f"warte {EXCEL_WAIT_S}s auf Export...")

    for remaining in range(EXCEL_WAIT_S, 0, -1):
        time.sleep(1)
        if not SHUTDOWN_FLAG.exists():
            print(f"[{_now()}] {GREEN('[SHUTDOWN]')} Export bestätigt.")
            break
        print(f"  ...{remaining}s", end="\r")

    SHUTDOWN_FLAG.unlink(missing_ok=True)

    # Reihenfolge: Executors zuerst, dann Analysten, dann Dashboard
    shutdown_order = [
        "executor_stocks", "forecast_executor",
        "analyst_stocks",  "forecast_analyst",
        "dashboard",
    ]
    for name in shutdown_order:
        p = procs.get(name)
        if p and p.poll() is None:
            print(f"[{_now()}] {YELLOW('[STOP]')} {name} (PID={p.pid})")
            p.terminate()
            try:
                p.wait(timeout=8)
            except subprocess.TimeoutExpired:
                print(f"[{_now()}] {RED('[FORCE-KILL]')} {name}")
                p.kill()

    print(f"\n[{_now()}] {GREEN('[DONE]')} Alle Prozesse beendet. Auf Wiedersehen.\n")


# ── Live-Status ────────────────────────────────────────────────────────────────
def _print_status(procs: dict[str, subprocess.Popen], tick: int) -> None:
    if tick % 15 != 0:
        return
    now    = _now_cet()
    market = GREEN("OFFEN") if is_market_hours() else YELLOW("GESCHLOSSEN")
    states = "  ".join(
        f"{name}:{GREEN('OK') if p.poll() is None else RED('DEAD')}"
        for name, p in procs.items()
    )
    print(f"[Bot-Zeit: {now.strftime('%H:%M:%S')}] Markt:{market}  {states}")


# ── Hauptschleife ──────────────────────────────────────────────────────────────
def main() -> None:
    SHUTDOWN_FLAG.unlink(missing_ok=True)

    # ── Startup-Menü ──────────────────────────────────────────────────────────
    choice = _print_menu()
    if choice == "q":
        print("  Beendet.\n")
        return

    scripts   = _select_scripts(choice)
    mode_map  = {"1": "STOCKS MODE", "2": "FORECAST MODE", "3": "FULL MODE  (Stocks + Forecast)"}
    mode_label = mode_map[choice]

    # ── Prozesse starten ───────────────────────────────────────────────────────
    # dashboard.py nur einmal starten (auch wenn es in beiden Gruppen vorkommt)
    procs: dict[str, subprocess.Popen] = {}
    for name, script in scripts.items():
        if name in procs:
            continue
        procs[name] = _launch(name, script)
        print(f"[{_now()}] {GREEN('[START]')} {name}  ({script})  PID={procs[name].pid}")

    time.sleep(2)
    _print_banner(procs, mode_label)

    tick = 0
    try:
        while True:
            time.sleep(MONITOR_INTERVAL)
            tick += 1
            procs = _check_health(procs, scripts)
            _print_status(procs, tick)

    except KeyboardInterrupt:
        _shutdown(procs)


if __name__ == "__main__":
    main()
