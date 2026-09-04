"""
monte_carlo_sim.py — Synthetic Market Environment via Monte-Carlo Simulation
=============================================================================
Implementiert GBM und Merton Jump-Diffusion als vektorisierte SDE-Simulation.

Verwendung als RL-Environment-Input:
    from monte_carlo_sim import MonteCarloSimulator

    sim = MonteCarloSimulator(S0=100.0, mu=0.05, sigma=0.25, T=1.0, n_steps=252)
    paths = sim.run()                  # numpy: (n_paths, n_steps+1)
    df    = sim.to_dataframe(paths)    # pandas: Spalten = Pfad-IDs

    stats = sim.risk_metrics(paths)
    print(stats)

Crypto-Modus (Merton Jump-Diffusion):
    sim = MonteCarloSimulator(..., crypto_mode=True,
                              jump_intensity=5.0,   # λ: Sprünge/Jahr
                              jump_mean=-0.05,      # m_j: Durchschnittsgröße (log)
                              jump_vol=0.15)        # v_j: Sprungvolatilität
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Konfigurations-Dataclass
# ---------------------------------------------------------------------------

@dataclass
class SimConfig:
    """Alle Parameter für eine MCS-Session."""

    # Marktparameter
    S0: float = 100.0          # Startpreis
    mu: float = 0.05           # Drift (annualisiert)
    sigma: float = 0.20        # Volatilität (annualisiert)
    T: float = 1.0             # Zeithorizont in Jahren
    n_steps: int = 252         # Zeitschritte (252 = 1 Handelsjahr)

    # Simulations-Setup
    n_paths: int = 10_000      # Anzahl Pfade (≥10k für RL-Training empfohlen)
    seed: Optional[int] = None # Reproduzierbarkeit

    # Merton Jump-Diffusion (Crypto-Modus)
    crypto_mode: bool = False
    jump_intensity: float = 5.0   # λ: erwartete Sprünge pro Jahr
    jump_mean: float = -0.05      # m_j: Erwartungswert der Log-Sprungrendite
    jump_vol: float = 0.15        # v_j: Std.-Abw. der Log-Sprungrendite


# ---------------------------------------------------------------------------
# Kern-Simulator
# ---------------------------------------------------------------------------

class MonteCarloSimulator:
    """
    Vektorisierte Monte-Carlo-Simulation auf Basis von SDE (GBM / Merton).

    GBM (Euler-Maruyama Exact Scheme):
        S(t+dt) = S(t) · exp((μ - σ²/2)·dt + σ·√dt·Z),  Z ~ N(0,1)

    Merton Jump-Diffusion (Crypto-Modus):
        S(t+dt) = S(t) · exp((μ_c - σ²/2)·dt + σ·√dt·Z) · ∏ Y_k
        mit:
            μ_c  = μ - λ·κ          (Kompensierter Drift)
            κ    = E[Y-1] = exp(m_j + v_j²/2) - 1
            Y_k  = exp(m_j + v_j·Z_j),  Z_j ~ N(0,1)
            Sprünge pro Schritt ~ Poisson(λ·dt)
    """

    def __init__(self, **kwargs):
        self.cfg = SimConfig(**kwargs)
        self._rng = np.random.default_rng(self.cfg.seed)

    # ------------------------------------------------------------------
    # Öffentliche API
    # ------------------------------------------------------------------

    def run(self) -> np.ndarray:
        """
        Simuliert alle Pfade.

        Returns
        -------
        paths : np.ndarray, shape (n_paths, n_steps + 1)
            Preispfade; Spalte 0 = S0, letzte Spalte = Endpreise.
        """
        if self.cfg.crypto_mode:
            return self._simulate_jump_diffusion()
        return self._simulate_gbm()

    def to_dataframe(self, paths: np.ndarray) -> pd.DataFrame:
        """
        Konvertiert Pfad-Array in DataFrame.

        Columns : path_0000 … path_N
        Index   : Zeitschritt 0 … n_steps
        """
        cols = [f"path_{i:05d}" for i in range(paths.shape[0])]
        return pd.DataFrame(paths.T, columns=cols)

    def risk_metrics(
        self,
        paths: np.ndarray,
        confidence: float = 0.95,
    ) -> dict:
        """
        Berechnet VaR und Expected Shortfall (CVaR) der Endrenditen.

        Parameters
        ----------
        paths      : Ausgabe von run()
        confidence : Konfidenzniveau (Standard: 0.95 → 95% VaR)

        Returns
        -------
        dict mit:
            - returns_mean   : Mittlere Rendite über alle Pfade
            - returns_std    : Volatilität der Endrenditen
            - VaR            : Value at Risk (negativer Wert = Verlust)
            - ES             : Expected Shortfall / CVaR
            - max_drawdown   : Schlechtester einzelner Pfad-Verlust
            - pct_profitable : Anteil profitabler Pfade
        """
        end_returns = (paths[:, -1] - paths[:, 0]) / paths[:, 0]

        var = float(np.quantile(end_returns, 1 - confidence))
        # ES = Mittelwert aller Renditen die schlechter als VaR sind
        es  = float(end_returns[end_returns <= var].mean())

        return {
            "returns_mean":   float(end_returns.mean()),
            "returns_std":    float(end_returns.std()),
            f"VaR_{int(confidence*100)}pct":  var,
            f"ES_{int(confidence*100)}pct":   es,
            "max_drawdown":   float(end_returns.min()),
            "pct_profitable": float((end_returns > 0).mean()),
        }

    # ------------------------------------------------------------------
    # Interne Simulation: GBM
    # ------------------------------------------------------------------

    def _simulate_gbm(self) -> np.ndarray:
        cfg = self.cfg
        dt  = cfg.T / cfg.n_steps

        # Vektorisiert: alle Zufallszahlen auf einmal generieren
        # Shape: (n_paths, n_steps)
        Z = self._rng.standard_normal((cfg.n_paths, cfg.n_steps))

        # Log-Returns pro Schritt
        drift    = (cfg.mu - 0.5 * cfg.sigma ** 2) * dt
        diffusion = cfg.sigma * np.sqrt(dt) * Z          # shape (n_paths, n_steps)

        log_increments = drift + diffusion                # Broadcasting: scalar + array

        # Kumulierte Summe → log-Preispfade → exp → Preispfade
        log_paths = np.cumsum(log_increments, axis=1)    # (n_paths, n_steps)

        # Startpreis voranstellen
        paths = cfg.S0 * np.exp(
            np.hstack([np.zeros((cfg.n_paths, 1)), log_paths])
        )                                                  # (n_paths, n_steps+1)
        return paths

    # ------------------------------------------------------------------
    # Interne Simulation: Merton Jump-Diffusion
    # ------------------------------------------------------------------

    def _simulate_jump_diffusion(self) -> np.ndarray:
        cfg = self.cfg
        dt  = cfg.T / cfg.n_steps

        # Sprung-Kompensation: E[Y-1] = exp(m_j + v_j²/2) - 1
        kappa         = np.exp(cfg.jump_mean + 0.5 * cfg.jump_vol ** 2) - 1.0
        mu_compensated = cfg.mu - cfg.jump_intensity * kappa

        # --- Diffusions-Anteil ---
        Z_diff    = self._rng.standard_normal((cfg.n_paths, cfg.n_steps))
        drift     = (mu_compensated - 0.5 * cfg.sigma ** 2) * dt
        diffusion = cfg.sigma * np.sqrt(dt) * Z_diff

        # --- Sprung-Anteil ---
        # Anzahl Sprünge pro Schritt: Poisson(λ·dt)
        n_jumps = self._rng.poisson(cfg.jump_intensity * dt,
                                    size=(cfg.n_paths, cfg.n_steps))

        # Sprunggrößen: für jeden möglichen Sprung eine Log-Normal-Rendite ziehen
        # Effizient: max_jumps-Cap, dann kumulieren
        max_j = int(n_jumps.max()) if n_jumps.max() > 0 else 1

        # Shape (n_paths, n_steps, max_j) → Log-Sprünge
        Z_jump   = self._rng.standard_normal((cfg.n_paths, cfg.n_steps, max_j))
        log_jump_sizes = cfg.jump_mean + cfg.jump_vol * Z_jump  # ln(Y_k)

        # Mask: nur gültige Sprünge addieren (Sprung k nur wenn n_jumps >= k+1)
        mask = np.arange(max_j)[np.newaxis, np.newaxis, :] < n_jumps[:, :, np.newaxis]
        log_jump_total = (log_jump_sizes * mask).sum(axis=2)  # (n_paths, n_steps)

        # --- Gesamt Log-Increment ---
        log_increments = drift + diffusion + log_jump_total

        log_paths = np.cumsum(log_increments, axis=1)
        paths = cfg.S0 * np.exp(
            np.hstack([np.zeros((cfg.n_paths, 1)), log_paths])
        )
        return paths


# ---------------------------------------------------------------------------
# RL-Interface Helfer
# ---------------------------------------------------------------------------

def paths_to_returns(paths: np.ndarray) -> np.ndarray:
    """
    Konvertiert Preispfade → Log-Return-Pfade (für RL-Observations).

    Returns
    -------
    np.ndarray, shape (n_paths, n_steps)
        Log-Returns: ln(S(t+1)/S(t))
    """
    return np.log(paths[:, 1:] / paths[:, :-1])


def sample_episode(paths: np.ndarray, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """
    Zieht einen einzelnen zufälligen Preispfad für eine RL-Episode.

    Returns
    -------
    np.ndarray, shape (n_steps + 1,)
    """
    rng = rng or np.random.default_rng()
    idx = rng.integers(0, paths.shape[0])
    return paths[idx]


# ---------------------------------------------------------------------------
# Demo / Quick-Test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import time

    print("=" * 60)
    print("GBM — Standard Aktien-Simulation")
    print("=" * 60)
    cfg_stock = dict(S0=100.0, mu=0.08, sigma=0.20, T=1.0,
                     n_steps=252, n_paths=10_000, seed=42)
    sim = MonteCarloSimulator(**cfg_stock)
    t0 = time.perf_counter()
    paths = sim.run()
    elapsed = time.perf_counter() - t0

    print(f"  Pfade:    {paths.shape[0]:,} × {paths.shape[1]} Schritte")
    print(f"  Dauer:    {elapsed*1000:.1f} ms")
    print(f"  S_end:    Ø {paths[:, -1].mean():.2f}  (Std: {paths[:, -1].std():.2f})")

    metrics = sim.risk_metrics(paths, confidence=0.95)
    print("\n  Risikokennzahlen (95%):")
    for k, v in metrics.items():
        print(f"    {k:<22} {v:+.4f}")

    print()
    print("=" * 60)
    print("MERTON -- Crypto Jump-Diffusion (lambda=5 Sprünge/Jahr)")
    print("=" * 60)
    cfg_crypto = dict(S0=50_000.0, mu=0.60, sigma=0.70, T=1.0,
                      n_steps=365, n_paths=10_000, seed=42,
                      crypto_mode=True,
                      jump_intensity=5.0,
                      jump_mean=-0.08,
                      jump_vol=0.20)
    sim_c = MonteCarloSimulator(**cfg_crypto)
    t0 = time.perf_counter()
    paths_c = sim_c.run()
    elapsed_c = time.perf_counter() - t0

    print(f"  Pfade:    {paths_c.shape[0]:,} × {paths_c.shape[1]} Schritte")
    print(f"  Dauer:    {elapsed_c*1000:.1f} ms")
    print(f"  BTC_end:  Ø {paths_c[:, -1].mean():,.0f} $")

    metrics_c = sim_c.risk_metrics(paths_c, confidence=0.95)
    print("\n  Risikokennzahlen (95%):")
    for k, v in metrics_c.items():
        print(f"    {k:<22} {v:+.4f}")

    # RL-Interface Check
    print()
    print("=" * 60)
    print("RL-Interface Check")
    print("=" * 60)
    returns = paths_to_returns(paths)
    episode = sample_episode(paths)
    print(f"  Log-Returns Shape:  {returns.shape}")
    print(f"  Einzelpfad Shape:   {episode.shape}")
    df = sim.to_dataframe(paths[:5])   # Demo: nur 5 Pfade
    print(f"  DataFrame (5 Pfade):\n{df.head(3).to_string()}")
