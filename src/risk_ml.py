#!/usr/bin/env python3
"""
risk_ml.py  --  ML-basiertes Risikomanagement & Position Sizing
================================================================
Ersetzt feste Prozentsaetze durch modellgetriebene Groessen.

Komponenten:
  1. Kelly Criterion Position Sizing
     - Edge-Schaetzung aus Model-Confidence (ensemble_score)
     - Half-Kelly fuer Sicherheit
     - Caps: max 20% Portfolio pro Position, max 5% ohne Signal

  2. ATR-basierte dynamische Stops
     - Stop-Loss:     entry - 2.0 * ATR(14)
     - Trailing Stop: aktiviert wenn Preis > entry + 1.5 * ATR(14)
       Trailing-Level: highest_price - 1.5 * ATR(14)

  3. Korrelations-Limit
     - Berechnet rollierende 60-Tage-Korrelation zwischen Positionen
     - Neue Position wird blockiert wenn Durchschnittskorrelation
       zu bestehenden Long-Positionen > MAX_CORRELATION (0.65)
     - Verhindert konzentrierte Sektor-Wetten

  4. Regime Risk Filter (RegimeRiskFilter)
     - Adaptiert Position-Sizes + Confidence-Schwellen je nach Marktregime
     - Bull: volle Groesse | Sideways: 50% | Bear: 25% | Crash: keine Longs
     - Erkennt Regime-Uebergaenge und loest Close-All-Signal aus

Nutzung:
  from risk_ml import MLRiskManager, RegimeRiskFilter
  rm  = MLRiskManager(portfolio_value=10000)
  rrr = RegimeRiskFilter()
  sizing = rm.compute_position_size(symbol, ensemble_score, price, atr)
  sizing = rrr.apply_rules(regime, score, sizing, n_open_longs, sim_date)
  rm.open_position(symbol, price, qty, atr)
  exits = rm.check_exits(current_prices)  # -> list[ExitSignal]
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date as date_type
from typing import Optional

import numpy as np
import pandas as pd


# ── Konfiguration ───────────────────────────────────────────────────────────

# Kelly / Position Sizing
KELLY_FRACTION        = 0.5     # Half-Kelly fuer Sicherheit
MAX_CAPITAL_PCT       = 0.20    # Max 20% Portfolio pro Position
MIN_CAPITAL_PCT       = 0.02    # Min 2% (sonst unwirtschaftlich)
MAX_SIGNAL_LESS_PCT   = 0.05    # Ohne ML-Signal: max 5%
MIN_ENSEMBLE_FOR_FULL = 0.65    # Ab diesem Score volle Kelly-Groesse
NEUTRAL_SCORE         = 0.50    # Ensemble-Score ohne Edge

# ATR-Stops
ATR_STOP_MULT         = 2.0     # Stop-Loss:     entry - N * ATR
ATR_TRAIL_TRIGGER     = 1.5     # Trailing aktiv wenn: price > entry + N * ATR
ATR_TRAIL_MULT        = 1.5     # Trailing-Level: high - N * ATR
ATR_LOOKBACK          = 14      # ATR-Periode

# Korrelation
MAX_CORRELATION       = 0.65    # Max Durchschnittskorrelation zu offenen Positionen
CORR_LOOKBACK_DAYS    = 60      # Fenster fuer Korrelationsberechnung
MAX_LONG_POSITIONS    = 6       # Absolutes Maximum gleichzeitiger Long-Positionen

# Inverse ETFs: koennen in Bear/Crash als Long gekauft werden (kein Squeeze-Risiko)
INVERSE_ETF_SYMBOLS = frozenset({"SH", "SQQQ"})


# ── Datenklassen ────────────────────────────────────────────────────────────

@dataclass
class PositionSizing:
    symbol:           str
    qty:              int
    capital_fraction: float      # Anteil am Portfolio (0.0-1.0)
    stop_price:       float
    trail_trigger:    float      # Preis ab dem Trailing aktiv wird
    kelly_edge:       float      # Berechneter Kelly-Edge
    ensemble_score:   float
    blocked:          bool = False
    block_reason:     str  = ""


@dataclass
class OpenPosition:
    symbol:         str
    entry_price:    float
    qty:            int
    atr_at_entry:   float
    stop_price:     float
    trail_trigger:  float        # Preis, ab dem Trailing aktiviert
    highest_price:  float        # Running High fuer Trailing
    trail_active:   bool = False
    trail_stop:     float = 0.0


@dataclass
class ExitSignal:
    symbol:     str
    qty:        int
    reason:     str              # 'stop_loss' | 'trail_stop' | 'time_exit'
    exit_price: float            # Ausloesepreis (Schlusskurs des Triggers)


# ── Haupt-Klasse ────────────────────────────────────────────────────────────

class MLRiskManager:
    """
    Risikomanager fuer den ML-Backtest.

    Verwaltet offene Positionen, berechnet optimale Groessen via Kelly,
    setzt ATR-Stops und prueft Korrelationslimits.
    """

    def __init__(
        self,
        portfolio_value:     float = 10_000.0,
        kelly_fraction:      float = KELLY_FRACTION,
        max_capital_pct:     float = MAX_CAPITAL_PCT,
        min_capital_pct:     float = MIN_CAPITAL_PCT,
        atr_stop_mult:       float = ATR_STOP_MULT,
        atr_trail_trigger:   float = ATR_TRAIL_TRIGGER,
        atr_trail_mult:      float = ATR_TRAIL_MULT,
        max_correlation:     float = MAX_CORRELATION,
        max_long_positions:  int   = MAX_LONG_POSITIONS,
        verbose:             bool  = False,
    ):
        self.portfolio_value    = portfolio_value
        self.kelly_fraction     = kelly_fraction
        self.max_capital_pct    = max_capital_pct
        self.min_capital_pct    = min_capital_pct
        self.atr_stop_mult      = atr_stop_mult
        self.atr_trail_trigger  = atr_trail_trigger
        self.atr_trail_mult     = atr_trail_mult
        self.max_correlation    = max_correlation
        self.max_long_positions = max_long_positions
        self.verbose            = verbose

        # Offene Positionen: {symbol: OpenPosition}
        self.positions: dict[str, OpenPosition] = {}

        # Historische Returns fuer Korrelationsberechnung: {symbol: pd.Series}
        self._return_series: dict[str, pd.Series] = {}

    # ── Position Sizing ─────────────────────────────────────────────────────

    def compute_position_size(
        self,
        symbol:         str,
        ensemble_score: float,
        price:          float,
        atr:            float,
        win_rate_est:   float = 0.54,   # Prior aus historischen Backtest-Daten
        rr_ratio:       float = 1.5,    # Reward/Risk-Schaetzung (ATR-Trail / ATR-Stop)
    ) -> PositionSizing:
        """
        Berechnet optimale Positionsgroesse via Half-Kelly mit ML-Confidence.

        Kelly-Formel: f* = (b*p - q) / b
          b = Reward/Risk-Ratio (rr_ratio)
          p = Gewinnwahrscheinlichkeit (aus ensemble_score)
          q = 1 - p

        Args:
            symbol:         Ticker
            ensemble_score: ML-Ensemble-Score (0.0-1.0), 0.5 = neutral
            price:          Aktueller Kurs
            atr:            ATR(14) des Symbols
            win_rate_est:   Prior-Gewinnrate (fuer sehr niedrige Scores)
            rr_ratio:       Reward/Risk-Verhaeltnis

        Returns:
            PositionSizing mit qty, stop_price, trail_trigger, kelly_edge
        """
        # Korrelations-Check
        corr_blocked, corr_reason = self._check_correlation(symbol)
        if corr_blocked:
            return PositionSizing(
                symbol=symbol, qty=0, capital_fraction=0.0,
                stop_price=price * 0.95, trail_trigger=price * 1.1,
                kelly_edge=0.0, ensemble_score=ensemble_score,
                blocked=True, block_reason=corr_reason,
            )

        # Positions-Limit
        if len(self.positions) >= self.max_long_positions:
            return PositionSizing(
                symbol=symbol, qty=0, capital_fraction=0.0,
                stop_price=price * 0.95, trail_trigger=price * 1.1,
                kelly_edge=0.0, ensemble_score=ensemble_score,
                blocked=True, block_reason=f"Max {self.max_long_positions} Positionen erreicht",
            )

        # Gewinnwahrscheinlichkeit aus ensemble_score ableiten
        # Lineare Interpolation: score 0.5 -> win_rate_est; score 1.0 -> 0.80
        score_above_neutral = max(0.0, ensemble_score - NEUTRAL_SCORE)
        p_win = win_rate_est + score_above_neutral * (0.80 - win_rate_est) / 0.50
        p_win = min(0.80, max(0.30, p_win))   # Klammerung

        # Kelly
        b = rr_ratio
        q = 1.0 - p_win
        kelly_full = (b * p_win - q) / b
        kelly_edge = kelly_full

        if kelly_full <= 0:
            # Negativer Kelly -> kein Trade
            return PositionSizing(
                symbol=symbol, qty=0, capital_fraction=0.0,
                stop_price=price * 0.95, trail_trigger=price * 1.1,
                kelly_edge=kelly_edge, ensemble_score=ensemble_score,
                blocked=True, block_reason=f"Negativer Kelly-Edge ({kelly_edge:.3f})",
            )

        # Half-Kelly + Score-Skalierung
        # Score unter MIN_ENSEMBLE_FOR_FULL -> proportional kleiner
        # score_scale = 0 wenn score <= NEUTRAL_SCORE -> kein Trade (kein Edge)
        score_scale = min(1.0, max(0.0,
            (ensemble_score - NEUTRAL_SCORE) / (MIN_ENSEMBLE_FOR_FULL - NEUTRAL_SCORE)
        ))
        capital_frac = self.kelly_fraction * kelly_full * score_scale

        # Caps anwenden (Minimum nur wenn tatsaechlich Kelly-Edge vorhanden)
        capital_frac = min(capital_frac, self.max_capital_pct)
        if capital_frac > 0:
            capital_frac = max(capital_frac, self.min_capital_pct)

        # Kein Signal (Score <= neutral) -> reduziertes Maximum
        if ensemble_score <= NEUTRAL_SCORE:
            capital_frac = min(capital_frac, MAX_SIGNAL_LESS_PCT)

        # Anzahl Aktien
        capital_amount = self.portfolio_value * capital_frac
        qty = int(capital_amount / price)

        if qty <= 0:
            return PositionSizing(
                symbol=symbol, qty=0, capital_fraction=0.0,
                stop_price=price * 0.95, trail_trigger=price * 1.1,
                kelly_edge=kelly_edge, ensemble_score=ensemble_score,
                blocked=True, block_reason="Zu wenig Kapital fuer 1 Aktie",
            )

        # ATR-Stops
        stop_price    = price - self.atr_stop_mult * atr
        trail_trigger = price + self.atr_trail_trigger * atr

        if self.verbose:
            print(
                f"  [Risk] {symbol:<8}  score={ensemble_score:.3f}  "
                f"p_win={p_win:.2%}  kelly={kelly_edge:.3f}  "
                f"frac={capital_frac:.1%}  qty={qty}  "
                f"stop={stop_price:.2f}  trail@{trail_trigger:.2f}"
            )

        return PositionSizing(
            symbol=symbol,
            qty=qty,
            capital_fraction=capital_frac,
            stop_price=stop_price,
            trail_trigger=trail_trigger,
            kelly_edge=kelly_edge,
            ensemble_score=ensemble_score,
        )

    # ── Positions-Tracking ──────────────────────────────────────────────────

    def open_position(
        self,
        symbol:    str,
        price:     float,
        qty:       int,
        atr:       float,
        stop_price:    Optional[float] = None,
        trail_trigger: Optional[float] = None,
    ) -> None:
        """Registriert eine neue offene Position im Risk Manager."""
        sp  = stop_price    if stop_price    is not None else price - self.atr_stop_mult * atr
        tt  = trail_trigger if trail_trigger is not None else price + self.atr_trail_trigger * atr
        self.positions[symbol] = OpenPosition(
            symbol=symbol,
            entry_price=price,
            qty=qty,
            atr_at_entry=atr,
            stop_price=sp,
            trail_trigger=tt,
            highest_price=price,
            trail_active=False,
            trail_stop=0.0,
        )

    def close_position(self, symbol: str) -> None:
        """Entfernt eine Position aus dem Tracker."""
        self.positions.pop(symbol, None)

    def update_portfolio_value(self, new_value: float) -> None:
        """Portfolio-Wert aktualisieren (nach jedem Tag)."""
        self.portfolio_value = new_value

    # ── Stop-Loss / Trailing Check ──────────────────────────────────────────

    def check_exits(
        self,
        current_prices: dict[str, float],
    ) -> list[ExitSignal]:
        """
        Prueft alle offenen Positionen auf Stop-Loss und Trailing-Stop-Trigger.

        Args:
            current_prices: {symbol: current_close_price}

        Returns:
            Liste von ExitSignals fuer Positionen, die geschlossen werden sollen.
        """
        exits: list[ExitSignal] = []

        for symbol, pos in list(self.positions.items()):
            price = current_prices.get(symbol)
            if price is None:
                continue

            # Hoeherem Kurs folgen
            if price > pos.highest_price:
                pos.highest_price = price

            # Trailing aktivieren
            if not pos.trail_active and price >= pos.trail_trigger:
                pos.trail_active = True
                pos.trail_stop = pos.highest_price - self.atr_trail_mult * pos.atr_at_entry
                if self.verbose:
                    print(f"  [Risk] {symbol} Trailing aktiviert "
                          f"@ {price:.2f} (trigger={pos.trail_trigger:.2f}) "
                          f"trail_stop={pos.trail_stop:.2f}")

            # Trailing-Stop aktualisieren (ratchet up)
            if pos.trail_active:
                new_trail = pos.highest_price - self.atr_trail_mult * pos.atr_at_entry
                if new_trail > pos.trail_stop:
                    pos.trail_stop = new_trail

            # Exit-Check: Trailing-Stop
            if pos.trail_active and price <= pos.trail_stop:
                exits.append(ExitSignal(
                    symbol=symbol, qty=pos.qty,
                    reason="trail_stop", exit_price=price,
                ))
                continue

            # Exit-Check: Hard Stop-Loss
            if price <= pos.stop_price:
                exits.append(ExitSignal(
                    symbol=symbol, qty=pos.qty,
                    reason="stop_loss", exit_price=price,
                ))

        return exits

    # ── Korrelations-Management ─────────────────────────────────────────────

    def update_return_series(self, symbol: str, returns: pd.Series) -> None:
        """
        Aktualisiert die Return-Zeitreihe fuer ein Symbol.
        Wird taeglich aufgerufen mit den letzten CORR_LOOKBACK_DAYS Returns.

        Args:
            symbol:  Ticker
            returns: pd.Series mit taegl. Returns (aelteste zuerst)
        """
        self._return_series[symbol] = returns.iloc[-CORR_LOOKBACK_DAYS:]

    def _check_correlation(self, symbol: str) -> tuple[bool, str]:
        """
        Prueft ob eine neue Position die Korrelationsgrenze ueberschreiten wuerde.

        Returns:
            (blocked: bool, reason: str)
        """
        open_symbols = [s for s in self.positions if s != symbol]
        if not open_symbols:
            return False, ""

        new_ret = self._return_series.get(symbol)
        if new_ret is None or len(new_ret) < 10:
            return False, ""   # Kein Signal -> nicht blockieren

        corr_values: list[float] = []
        for existing in open_symbols:
            existing_ret = self._return_series.get(existing)
            if existing_ret is None or len(existing_ret) < 10:
                continue
            # Gemeinsamen Index finden
            common = new_ret.index.intersection(existing_ret.index)
            if len(common) < 10:
                continue
            c = new_ret.loc[common].corr(existing_ret.loc[common])
            if not math.isnan(c):
                corr_values.append(c)

        if not corr_values:
            return False, ""

        avg_corr = float(np.mean(corr_values))
        if avg_corr > self.max_correlation:
            return (
                True,
                f"Durchschnittskorrelation {avg_corr:.2f} > {self.max_correlation:.2f} "
                f"zu {open_symbols}",
            )
        return False, ""

    def get_correlation_matrix(self) -> Optional[pd.DataFrame]:
        """
        Gibt aktuelle Korrelationsmatrix aller beobachteten Symbole zurueck.
        Nuetzlich fuer Reporting.
        """
        symbols = [s for s, r in self._return_series.items() if len(r) >= 10]
        if len(symbols) < 2:
            return None

        df = pd.DataFrame({s: self._return_series[s] for s in symbols})
        return df.corr()

    # ── Portfolio-Statistiken ───────────────────────────────────────────────

    def get_position_summary(self) -> list[dict]:
        """Gibt eine Liste mit Infos zu allen offenen Positionen zurueck."""
        summary = []
        for sym, pos in self.positions.items():
            summary.append({
                "symbol":        sym,
                "entry_price":   pos.entry_price,
                "qty":           pos.qty,
                "stop_price":    pos.stop_price,
                "trail_active":  pos.trail_active,
                "trail_stop":    pos.trail_stop if pos.trail_active else None,
                "trail_trigger": pos.trail_trigger,
                "highest_price": pos.highest_price,
                "atr_at_entry":  pos.atr_at_entry,
            })
        return summary

    def print_positions(self, current_prices: Optional[dict[str, float]] = None) -> None:
        """Debug-Ausgabe aller offenen Positionen."""
        if not self.positions:
            print("  [Risk] Keine offenen Positionen")
            return
        print(f"  [Risk] Offene Positionen ({len(self.positions)}):")
        print(f"  {'Symbol':<8} {'Entry':>7} {'Stop':>7} {'Trail':>7} "
              f"{'TrlAkt':>6} {'Current':>8} {'P&L%':>7}")
        print("  " + "-" * 56)
        for sym, pos in self.positions.items():
            cp = current_prices.get(sym, 0) if current_prices else 0
            pnl = ((cp / pos.entry_price) - 1) * 100 if (cp and pos.entry_price) else 0
            trail_str = f"{pos.trail_stop:.2f}" if pos.trail_active else "  --  "
            print(f"  {sym:<8} {pos.entry_price:>7.2f} {pos.stop_price:>7.2f} "
                  f"{trail_str:>7} {str(pos.trail_active):>6} "
                  f"{cp:>8.2f} {pnl:>+7.2f}%")


# ── Hilfsfunktion: ATR aus OHLCV-DataFrame ─────────────────────────────────

# ── Regime Risk Filter ──────────────────────────────────────────────────────

# Regel-Set pro Regime
REGIME_RISK_RULES: dict[str, dict] = {
    "bull": {
        "size_mult":   1.00,   # Volle Position
        "min_score":   0.55,   # Standard-Schwelle
        "max_longs":   6,      # Max gleichzeitige Long-Positionen
        "allow_long":  True,
    },
    "sideways": {
        "size_mult":   0.50,   # Halbe Position
        "min_score":   0.70,   # Nur hohe Confidence
        "max_longs":   4,
        "allow_long":  True,
    },
    "bear": {
        "size_mult":   0.25,   # Viertel-Position
        "min_score":   0.80,
        "max_longs":   2,
        "allow_long":  True,
    },
    "crash": {
        "size_mult":   0.00,   # Keine neuen Longs
        "min_score":   1.00,   # Unerreichbar
        "max_longs":   0,
        "allow_long":  False,
    },
}

# Nach Bull -> Bear Wechsel: erste N Tage nur halbe Bear-Groesse (False-Signal-Schutz)
REGIME_RAMP_DAYS = 5


class RegimeRiskFilter:
    """
    Regime-basierter Risikofilter (Phase 2.7).

    Passt Position-Sizes und Signal-Schwellen je nach Markt-Regime an.
    Erkennt kritische Regime-Uebergaenge:
      Crash:        -> close_all_longs = True
      Bull -> Bear: -> close_all_longs = True + 5-Tage-Ramp-up

    Nutzung:
      rrr    = RegimeRiskFilter()
      action = rrr.update(regime, sim_date)  # Transition pruefen
      if action["close_all_longs"]:
          ... close all positions ...
      sizing = rrr.apply_rules(regime, score, sizing, n_open_longs, sim_date)
    """

    def __init__(self) -> None:
        self._prev_regime:      str                   = "bull"
        self._transition_date:  Optional[date_type]   = None

    def update(self, regime: str, sim_date: date_type) -> dict:
        """
        Aktualisiert Regime-Zustand, erkennt Uebergaenge.

        Returns:
            {
                "close_all_longs": bool,
                "regime_changed":  bool,
                "from_regime":     str,
                "to_regime":       str,
            }
        """
        changed   = (regime != self._prev_regime)
        close_all = False

        if changed:
            if regime == "crash":
                close_all = True
            elif self._prev_regime == "bull" and regime == "bear":
                close_all = True
                self._transition_date = sim_date

        result = {
            "close_all_longs": close_all,
            "regime_changed":  changed,
            "from_regime":     self._prev_regime,
            "to_regime":       regime,
        }
        self._prev_regime = regime
        return result

    def apply_rules(
        self,
        regime:       str,
        score:        float,
        sizing:       "PositionSizing",
        n_open_longs: int,
        sim_date:     date_type,
        symbol:       str = "",
    ) -> "PositionSizing":
        """
        Wendet Regime-Regeln auf berechnetees PositionSizing an.

        Inverse ETFs (SH, SQQQ) erhalten Sonderbehandlung:
          - Erlaubt in Bear UND Crash (kein Long-Block)
          - size_mult=0.50 in Crash (explizite Hedge-Allokation)

        Returns:
            Angepasstes PositionSizing -- geblockt (qty=0) wenn Regeln verletzt.
        """
        is_inverse_etf = symbol.upper() in INVERSE_ETF_SYMBOLS

        # Inverse ETFs in Bear/Crash: eigene Regel (50% Groesse, niedrige Schwelle)
        if is_inverse_etf and regime in ("bear", "crash"):
            rules = {
                "size_mult":  0.50,
                "min_score":  0.55,
                "max_longs":  6,
                "allow_long": True,
            }
        else:
            rules = REGIME_RISK_RULES.get(regime, REGIME_RISK_RULES["bull"])

        # Long gesperrt (Crash, nur fuer normale Tickers)
        if not rules["allow_long"]:
            return PositionSizing(
                symbol=sizing.symbol, qty=0, capital_fraction=0.0,
                stop_price=sizing.stop_price, trail_trigger=sizing.trail_trigger,
                kelly_edge=sizing.kelly_edge, ensemble_score=sizing.ensemble_score,
                blocked=True, block_reason=f"Regime={regime}: Longs gesperrt",
            )

        # Positions-Limit im Regime
        if n_open_longs >= rules["max_longs"]:
            return PositionSizing(
                symbol=sizing.symbol, qty=0, capital_fraction=0.0,
                stop_price=sizing.stop_price, trail_trigger=sizing.trail_trigger,
                kelly_edge=sizing.kelly_edge, ensemble_score=sizing.ensemble_score,
                blocked=True,
                block_reason=f"Regime={regime}: Max-Longs ({rules['max_longs']}) erreicht",
            )

        # Confidence-Schwelle
        if score < rules["min_score"]:
            return PositionSizing(
                symbol=sizing.symbol, qty=0, capital_fraction=0.0,
                stop_price=sizing.stop_price, trail_trigger=sizing.trail_trigger,
                kelly_edge=sizing.kelly_edge, ensemble_score=sizing.ensemble_score,
                blocked=True,
                block_reason=f"Regime={regime}: score {score:.3f} < min {rules['min_score']:.2f}",
            )

        # Groessen-Multiplikator
        mult = rules["size_mult"]

        # Nach Bull->Bear: 5-Tage Ramp-up auf 50% der Bear-Groesse
        if (self._transition_date is not None
                and self._prev_regime == "bear"
                and regime == "bear"):
            try:
                days = (sim_date - self._transition_date).days
                if days < REGIME_RAMP_DAYS:
                    mult = mult * 0.5
            except Exception:
                pass

        if mult <= 0:
            return PositionSizing(
                symbol=sizing.symbol, qty=0, capital_fraction=0.0,
                stop_price=sizing.stop_price, trail_trigger=sizing.trail_trigger,
                kelly_edge=sizing.kelly_edge, ensemble_score=sizing.ensemble_score,
                blocked=True, block_reason=f"Regime={regime}: size_mult=0",
            )

        new_qty = max(1, int(sizing.qty * mult))
        if new_qty == sizing.qty:
            return sizing

        return PositionSizing(
            symbol           = sizing.symbol,
            qty              = new_qty,
            capital_fraction = sizing.capital_fraction * mult,
            stop_price       = sizing.stop_price,
            trail_trigger    = sizing.trail_trigger,
            kelly_edge       = sizing.kelly_edge,
            ensemble_score   = sizing.ensemble_score,
        )


# ── Hilfsfunktion: ATR aus OHLCV-DataFrame ──────────────────────────────────

# ── Short Position Tracker (Phase 2.8) ──────────────────────────────────────

@dataclass
class ShortOpenPosition:
    symbol:      str
    entry_price: float
    qty:         int
    stop_price:  float       # entry * 1.10 (10% Stop)
    entry_date:  date_type


class ShortPositionTracker:
    """
    Verwaltet Short-Positionen im ML-Backtest (Phase 2.8 / 2.8.1).

    Regeln:
      - Nur in Bear (prob_bear >= 0.40) oder Crash (prob_crash >= 0.30)
      - Nur Tickers in SHORT_ALLOWED_SYMBOLS (Large-Caps, kein Meme-Stock)
      - Max 2 gleichzeitige Shorts
      - Max 15% Kapital pro Short
      - 10% Stop-Loss (entry * 1.10)
      - Max 20 Tage Haltezeit
      - Schliesse alle Shorts wenn Regime -> Bull
      - Squeeze-Schutz: sofortiger Exit wenn Tageskurs > +5% (Phase 2.8.1)
    """

    MAX_HOLD_DAYS       = 20
    MAX_CAPITAL_PCT     = 0.15
    MAX_SHORTS          = 2
    STOP_MULT           = 1.10     # Stop: 10% ueber Entry-Preis
    COMMISSION_BPS      = 5        # 5 Bps pro Seite (wie Longs)
    BEAR_PROB_THRESH    = 0.40
    CRASH_PROB_THRESH   = 0.30
    SQUEEZE_THRESH      = 0.05     # Phase 2.8.1: >5% Tagesanstieg = Squeeze-Signal

    # Phase 2.8.1: Nur Large-Cap / S&P500 Titel shorten (keine Meme-Stocks)
    SHORT_ALLOWED_SYMBOLS = frozenset({
        "AAPL", "MSFT", "NVDA", "AMD", "TSLA", "META",
        "AMZN", "GOOGL", "SPY", "QQQ",
    })

    def __init__(self) -> None:
        self.positions: dict[str, ShortOpenPosition] = {}

    def can_open(
        self,
        symbol:     str,
        regime:     str,
        prob_bear:  float = 0.0,
        prob_crash: float = 0.0,
    ) -> tuple[bool, str]:
        """Prueft ob ein neuer Short eroeffnet werden darf."""
        if symbol.upper() not in self.SHORT_ALLOWED_SYMBOLS:
            return False, f"{symbol} nicht im Short-Universum (Meme/Penny-Filter)"
        if self.n_open() >= self.MAX_SHORTS:
            return False, f"Max {self.MAX_SHORTS} Shorts bereits offen"
        if regime == "bear" and prob_bear >= self.BEAR_PROB_THRESH:
            return True, ""
        if regime == "crash" and prob_crash >= self.CRASH_PROB_THRESH:
            return True, ""
        return False, f"Regime={regime}: Shorts nicht erlaubt"

    def check_squeeze_exits(
        self,
        current_prices: dict[str, float],
        prev_prices:    dict[str, float],
    ) -> list[dict]:
        """
        Phase 2.8.1: Squeeze-Schutz.
        Schliesst Short sofort wenn Tageskurs > SQUEEZE_THRESH (+5%) gestiegen ist.
        Verhindert Verluste durch plotzliche Short-Squeezes.
        """
        exits = []
        for symbol, pos in list(self.positions.items()):
            price = current_prices.get(symbol)
            prev  = prev_prices.get(symbol)
            if price is None or prev is None or prev <= 0:
                continue
            daily_move = (price - prev) / prev
            if daily_move > self.SQUEEZE_THRESH:
                exits.append({"symbol": symbol, "price": price,
                              "qty": pos.qty, "reason": "squeeze_exit"})
        return exits

    def compute_qty(self, price: float, portfolio_value: float) -> int:
        """Berechnet Short-Groesse: max 15% des Portfolios."""
        capital = portfolio_value * self.MAX_CAPITAL_PCT
        return max(0, int(capital / price))

    def open_short(
        self,
        symbol:     str,
        price:      float,
        qty:        int,
        entry_date: date_type,
    ) -> None:
        self.positions[symbol] = ShortOpenPosition(
            symbol      = symbol,
            entry_price = price,
            qty         = qty,
            stop_price  = round(price * self.STOP_MULT, 4),
            entry_date  = entry_date,
        )

    def check_exits(
        self,
        current_prices: dict[str, float],
        current_date:   date_type,
    ) -> list[dict]:
        """
        Prueft alle offenen Shorts auf Stop-Loss und Max-Haltezeit.
        Returns: list of {symbol, price, qty, reason}
        """
        exits = []
        for symbol, pos in list(self.positions.items()):
            price = current_prices.get(symbol)
            if price is None:
                continue
            hold_days = (current_date - pos.entry_date).days
            if price >= pos.stop_price:
                exits.append({"symbol": symbol, "price": price,
                              "qty": pos.qty, "reason": "stop_loss"})
            elif hold_days >= self.MAX_HOLD_DAYS:
                exits.append({"symbol": symbol, "price": price,
                              "qty": pos.qty, "reason": "time_exit"})
        return exits

    def close_all(
        self,
        current_prices: dict[str, float],
        reason:         str = "regime_exit",
    ) -> list[dict]:
        """Schliesst alle offenen Shorts (bei Regime-Wechsel -> Bull)."""
        exits = []
        for symbol, pos in list(self.positions.items()):
            price = current_prices.get(symbol, pos.entry_price)
            exits.append({"symbol": symbol, "price": price,
                          "qty": pos.qty, "reason": reason})
        return exits

    def compute_pnl(self, symbol: str, exit_price: float) -> tuple[float, float]:
        """
        Berechnet P&L fuer eine Short-Position.
        Returns: (net_pnl_usd, commission_usd)
        """
        pos = self.positions.get(symbol)
        if pos is None:
            return 0.0, 0.0
        gross_pnl  = (pos.entry_price - exit_price) * pos.qty
        commission = (pos.entry_price + exit_price) * pos.qty * (self.COMMISSION_BPS / 10_000.0)
        return gross_pnl - commission, commission

    def close_position(self, symbol: str) -> None:
        self.positions.pop(symbol, None)

    def get_unrealized_pnl(self, current_prices: dict[str, float]) -> float:
        """Unrealisierter Short P&L basierend auf aktuellen Preisen."""
        total = 0.0
        for symbol, pos in self.positions.items():
            price = current_prices.get(symbol, pos.entry_price)
            total += (pos.entry_price - price) * pos.qty
        return total

    def n_open(self) -> int:
        return len(self.positions)


def compute_atr(bars: pd.DataFrame, period: int = ATR_LOOKBACK) -> float:
    """
    Berechnet ATR(period) aus einem OHLCV-DataFrame.
    Gibt 0.0 zurueck wenn zu wenig Daten vorhanden.

    Args:
        bars: DataFrame mit Spalten open, high, low, close (Index: datetime)
        period: ATR-Laenge (Standard: 14)

    Returns:
        Letzter ATR-Wert als float
    """
    if len(bars) < period + 1:
        return 0.0

    high  = bars["high"].values
    low   = bars["low"].values
    close = bars["close"].values

    tr = np.maximum(
        high[1:] - low[1:],
        np.maximum(
            np.abs(high[1:] - close[:-1]),
            np.abs(low[1:]  - close[:-1]),
        )
    )

    # Wilder-Smoothing (EMA mit alpha=1/period)
    atr = np.empty(len(tr))
    atr[0] = tr[:period].mean()
    alpha = 1.0 / period
    for i in range(1, len(tr)):
        atr[i] = alpha * tr[i] + (1.0 - alpha) * atr[i - 1]

    return float(atr[-1]) if len(atr) > 0 else 0.0
