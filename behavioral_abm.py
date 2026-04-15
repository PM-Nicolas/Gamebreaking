"""
behavioral_abm.py -- Behavioral Agent-Based Modeling (ABM) Overlay
===================================================================
Setzt auf AdvancedSDESimulator auf und transformiert mathematisch
perfekte SDE-Pfade in 'menschlich-chaotische' Marktdynamiken.

Drei Agenten-Typen:
  - MomentumTrader   : Positive Feedback, FOMO-Verstaerker
  - MeanRevTrader    : Negative Feedback, Stabilitaets-Anker
  - NoiseTrader      : Zufaellige Orders, Mikrostruktur-Rauschen

Feedback-Mechanismen:
  - Endogener Preis-Impact   : Netto-Volumen verschiebt SDE-Pfad
  - FOMO-Amplifier           : Konsens aller Agenten -> nichtlineare Verstaerkung
  - Panik-Vola-Feedback      : Extremes Volumen -> Varianz-Spike im Heston-Modell
  - Regime-Detektion         : Automatisches Umschalten bei Trendbruch

Verwendung:
    from advanced_sde import AdvancedSDESimulator, build_crypto_spec
    from behavioral_abm import BehavioralOverlay, AgentConfig

    specs  = [build_crypto_spec("BTC", S0=65000)]
    sim    = AdvancedSDESimulator(specs, n_paths=10_000, T=1.0, n_steps=365)
    result = sim.run()

    cfg     = AgentConfig()
    overlay = BehavioralOverlay(cfg, n_assets=1, seed=42)
    human   = overlay.apply_behavioral_overlay(result)

    # human.prices   : (n_assets, n_paths, n_steps+1) -- behavioraler Pfad
    # human.variances: (n_assets, n_paths, n_steps+1) -- inkl. Panik-Spikes
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional, List, Dict

import numpy as np

from advanced_sde import SimResult

try:
    from numba import njit, prange
    _NUMBA = True
except ImportError:
    _NUMBA = False


# ---------------------------------------------------------------------------
# Agenten-Konfiguration
# ---------------------------------------------------------------------------

@dataclass
class AgentConfig:
    """
    Parameter fuer alle drei Agenten-Populationen.

    Signale sind auf [-1, +1] normiert (via tanh).
    Positive Signale = Kauf-Druck, negative = Verkaufs-Druck.
    """

    # --- Momentum Trader ---
    # Kaufen bei steigenden Preisen, verstaerken Trends
    mom_weight:      float = 0.40    # Kapitalgewicht [0,1]
    mom_lookback:    int   = 5       # Rueckblick-Bars fuer Return-Signal
    mom_sensitivity: float = 0.015  # Return-Schwelle fuer Vollposition (tanh-Skalierung)

    # --- Mean Reversion Trader ---
    # Kaufen unter MA, verkaufen ueber MA
    mr_weight:       float = 0.35
    mr_lookback:     int   = 20     # MA-Fenster (Bars)
    mr_band:         float = 0.015  # Abweichungs-Schwelle fuer Vollposition

    # --- Noise Trader ---
    # Zufaellige Orders (Retail, algorithmisches Rauschen)
    noise_weight:    float = 0.25
    noise_sigma:     float = 0.30   # Std-Abw. des Zufallssignals

    # --- Preis-Impact (Kyle's Lambda) ---
    lambda_impact:   float = 8e-4   # Impact pro Einheit Netto-Signal
    impact_beta:     float = 0.6    # Exponent: delta_P ~ |V|^beta (0.5=sqrt-Gesetz)

    # --- FOMO-Amplifier ---
    # Wenn alle drei Agenten gleichgerichtet sind: nichtlineare Verstaerkung
    fomo_consensus:  float = 0.55   # Mindest-Consensus-Staerke fuer FOMO [0,1]
    fomo_multiplier: float = 2.8    # Verstaerkungs-Faktor bei FOMO

    # --- Panik-Modell (Vola-Feedback) ---
    # Absolutschwelle: |net_signal| > panic_threshold -> Panik
    # Kalibrierung: max. moegliches Netto-Signal = mom_w + mr_w + noise_w = 1.0
    # panic_threshold = Anteil davon, ab dem Panik einsetzt
    panic_threshold: float = 0.72   # Abs. Signalschwelle [0..1]; ~72% des Max-Signals
    panic_vol_boost: float = 0.12   # Vola-Boost (wird auf V_t addiert)
    panic_decay:     float = 0.88   # Exponentieller Abfall des Panik-Levels
    panic_window:    int   = 30     # (behalten fuer Kompatibilitaet)

    # --- Regime-Detektion ---
    # Schaltet Agenten-Gewichte je nach Marktregime um
    regime_window:   int   = 15     # Fenster fuer Trend-Erkennung
    regime_thresh:   float = 0.03   # Schwelle fuer Trendsignal (+/-3%)


# ---------------------------------------------------------------------------
# Numba-JIT Overlay-Loop (oder numpy-Fallback)
# ---------------------------------------------------------------------------

if _NUMBA:
    @njit(parallel=True, cache=True, fastmath=True)
    def _abm_loop_jit(
        S,              # (n_a, P, T+1) -- wird in-place modifiziert
        V,              # (n_a, P, T+1) -- wird in-place modifiziert
        log_ret_sde,    # (n_a, P, T)   -- Original SDE Log-Returns
        Z_noise,        # (n_a, P, T)   -- vorher gezogene Noise-Zufallszahlen
        mom_lb,         # int
        mr_lb,          # int
        mom_sens,       # float
        mr_band,        # float
        w_mom,          # float
        w_mr,           # float
        w_noise,        # float
        noise_sig,      # float
        lam,            # float
        beta,           # float
        fomo_cons,      # float
        fomo_mult,      # float
        panic_z,        # float
        panic_boost,    # float
        panic_decay,    # float
        panic_win,      # int
        n_a,            # int
        P,              # int
        T,              # int
    ):
        """
        Haupt-Simulation: ein Zeitschritt pro Iteration, alle Assets + Pfade.
        Vektorisiert ueber Pfade via prange.
        """
        max_lb = max(mom_lb, mr_lb, panic_win)

        for i in range(n_a):
            # Panik-Zustand pro Pfad: float, zerfaellt exponentiell
            panic_level = np.zeros(P)

            for t in range(T):
                # --- Histories ---
                t_start_mom = max(t - mom_lb, 0)
                t_start_mr  = max(t - mr_lb,  0)

                for p in prange(P):
                    S_now = S[i, p, t]

                    # --- Momentum-Signal ---
                    S_past_mom = S[i, p, t_start_mom]
                    ret_mom    = (S_now - S_past_mom) / (S_past_mom + 1e-12)
                    sig_mom    = w_mom * (ret_mom / (mom_sens + 1e-12))
                    # tanh-Clipping: bounded in [-w_mom, +w_mom]
                    if sig_mom > 5.0:   sig_mom = 5.0
                    if sig_mom < -5.0:  sig_mom = -5.0
                    sig_mom = w_mom * (2.0 / (1.0 + 2.718281828 ** (-2.0 * sig_mom)) - 1.0)

                    # --- Mean-Reversion-Signal ---
                    # Rollender MA ueber [t_start_mr .. t]
                    ma_sum = 0.0
                    ma_cnt = t - t_start_mr + 1
                    for k in range(t_start_mr, t + 1):
                        ma_sum += S[i, p, k]
                    ma_val = ma_sum / ma_cnt
                    dev_mr = (ma_val - S_now) / (ma_val + 1e-12)
                    sig_mr = dev_mr / (mr_band + 1e-12)
                    if sig_mr > 5.0:   sig_mr = 5.0
                    if sig_mr < -5.0:  sig_mr = -5.0
                    sig_mr = w_mr * (2.0 / (1.0 + 2.718281828 ** (-2.0 * sig_mr)) - 1.0)

                    # --- Noise-Signal ---
                    sig_noise = w_noise * noise_sig * Z_noise[i, p, t]

                    # --- Netto-Signal ---
                    net = sig_mom + sig_mr + sig_noise

                    # --- FOMO-Detektion ---
                    # Alle drei Agenten gleichgerichtet?
                    consensus = abs(sig_mom + sig_mr) / (w_mom + w_mr + 1e-12)
                    if consensus > fomo_cons and sig_mom * sig_mr > 0:
                        net *= fomo_mult

                    # --- Preis-Impact ---
                    abs_net  = net if net >= 0.0 else -net
                    sign_net = 1.0 if net >= 0.0 else -1.0
                    impact   = lam * sign_net * (abs_net ** beta)

                    # Naechster Preis: SDE-Return + endogener Impact
                    S[i, p, t + 1] = S_now * (2.718281828 ** (log_ret_sde[i, p, t] + impact))

                    # --- Panik-Vola-Feedback ---
                    # Absolut-Schwelle: |net| > panic_z (Anteil des Max-Signals)
                    # Max-Signal = w_mom + w_mr + w_noise (alle Agenten voll long)
                    overshoot = abs_net - panic_z
                    if overshoot > 0.0:
                        panic_level[p] += panic_boost * overshoot
                    else:
                        panic_level[p] *= panic_decay

                    V[i, p, t + 1] = V[i, p, t + 1] + panic_level[p]
                    if V[i, p, t + 1] < 0.0:
                        V[i, p, t + 1] = 0.0

        return S, V

else:
    # numpy-Fallback -- vollvektorisiert ueber Pfade, Python-Loop ueber Zeit
    def _abm_loop_jit(
        S, V, log_ret_sde, Z_noise,
        mom_lb, mr_lb, mom_sens, mr_band,
        w_mom, w_mr, w_noise, noise_sig,
        lam, beta, fomo_cons, fomo_mult,
        panic_z, panic_boost, panic_decay, panic_win,
        n_a, P, T,
    ):
        panic_level = np.zeros((n_a, P), dtype=np.float64)

        for t in range(T):
            t_start_mom = max(t - mom_lb, 0)
            t_start_mr  = max(t - mr_lb,  0)

            S_now = S[:, :, t]                                      # (n_a, P)

            # Momentum
            S_past     = S[:, :, t_start_mom]
            ret_mom    = (S_now - S_past) / (S_past + 1e-12)
            sig_mom    = np.tanh(ret_mom / (mom_sens + 1e-12)) * w_mom

            # Mean Reversion -- MA ueber Scheibe
            ma_val     = S[:, :, t_start_mr:t + 1].mean(axis=2)    # (n_a, P)
            dev_mr     = (ma_val - S_now) / (ma_val + 1e-12)
            sig_mr     = np.tanh(dev_mr / (mr_band + 1e-12)) * w_mr

            # Noise
            sig_noise  = w_noise * noise_sig * Z_noise[:, :, t]

            # Netto-Signal
            net = sig_mom + sig_mr + sig_noise

            # FOMO
            consensus  = np.abs(sig_mom + sig_mr) / (w_mom + w_mr + 1e-12)
            fomo_mask  = (consensus > fomo_cons) & (sig_mom * sig_mr > 0)
            net        = np.where(fomo_mask, net * fomo_mult, net)

            # Preis-Impact
            impact     = lam * np.sign(net) * (np.abs(net) ** beta)
            S[:, :, t + 1] = S_now * np.exp(log_ret_sde[:, :, t] + impact)

            # Panik-Vola-Feedback (Absolut-Schwelle)
            overshoot   = np.abs(net_f) - panic_z
            panic_level = np.where(
                overshoot > 0.0,
                panic_level + panic_boost * overshoot,
                panic_level * panic_decay,
            )
            V[:, :, t + 1] = np.maximum(V[:, :, t + 1] + panic_level, 0.0)

        return S, V


# ---------------------------------------------------------------------------
# Analyse-Helfer: Agenten-Signale exportieren
# ---------------------------------------------------------------------------

@dataclass
class OverlayDiagnostics:
    """Optionale Debug-Ausgabe des ABM-Layers."""
    net_signals:    np.ndarray   # (n_assets, n_paths, n_steps) Netto-Signal
    fomo_events:    np.ndarray   # (n_assets, n_paths, n_steps) bool -- FOMO aktiv?
    panic_levels:   np.ndarray   # (n_assets, n_paths, n_steps) Panik-Zustand
    impact_applied: np.ndarray   # (n_assets, n_paths, n_steps) tatsaechl. Impact


# ---------------------------------------------------------------------------
# Haupt-Klasse
# ---------------------------------------------------------------------------

class BehavioralOverlay:
    """
    Transformiert SDE-Pfade in verhaltensbasierte Marktpfade.

    Kernmechanismus (pro Zeitschritt t):
      1. Momentum-Signal   = tanh(ret_lookback / sensitivity) * weight
      2. MR-Signal         = tanh((MA - S) / (MA*band)) * weight
      3. Noise-Signal      = N(0, sigma) * weight
      4. FOMO-Check        : Wenn Konsens > threshold -> Verstaerkung
      5. Preis-Impact      : S[t+1] = S[t] * exp(sde_ret + lambda*|net|^beta)
      6. Panik-Vola        : |net| > z_panic -> V[t+1] += panic_boost * (z - z_c)
    """

    def __init__(
        self,
        cfg:      AgentConfig,
        n_assets: int,
        seed:     Optional[int] = None,
    ):
        self.cfg      = cfg
        self.n_assets = n_assets
        self.rng      = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Oeffentliche API
    # ------------------------------------------------------------------

    def apply_behavioral_overlay(
        self,
        result:       SimResult,
        diagnostics:  bool = False,
    ) -> SimResult | tuple[SimResult, OverlayDiagnostics]:
        """
        Haupt-Methode: Transformiert SDE-Pfade in Verhaltens-Pfade.

        Parameters
        ----------
        result      : Ausgabe von AdvancedSDESimulator.run()
        diagnostics : Falls True, werden Zwischen-Signale zurueckgegeben

        Returns
        -------
        SimResult mit modifizierten prices + variances
        (optional) OverlayDiagnostics
        """
        n_a = result.prices.shape[0]
        P   = result.n_paths
        T   = result.n_steps

        if n_a != self.n_assets:
            raise ValueError(
                f"n_assets mismatch: BehavioralOverlay={self.n_assets}, "
                f"SimResult={n_a}"
            )

        cfg = self.cfg

        # SDE-Log-Returns (unveraenderte SDE-Innovationen)
        log_ret_sde = result.log_returns()                    # (n_a, P, T)

        # Noise-Zufallszahlen vorziehen (vektorisiert, reproduzierbar)
        Z_noise = self.rng.standard_normal((n_a, P, T))       # (n_a, P, T)

        # Arbeitskopien
        S_new = result.prices.copy()                          # (n_a, P, T+1)
        V_new = result.variances.copy()                       # (n_a, P, T+1)

        # JIT-Kern ausfuehren
        S_new, V_new = _abm_loop_jit(
            S_new, V_new, log_ret_sde, Z_noise,
            cfg.mom_lookback, cfg.mr_lookback,
            cfg.mom_sensitivity, cfg.mr_band,
            cfg.mom_weight, cfg.mr_weight, cfg.noise_weight, cfg.noise_sigma,
            cfg.lambda_impact, cfg.impact_beta,
            cfg.fomo_consensus, cfg.fomo_multiplier,
            cfg.panic_threshold, cfg.panic_vol_boost, cfg.panic_decay,
            cfg.panic_window,
            n_a, P, T,
        )

        new_result = SimResult(
            prices      = S_new,
            variances   = V_new,
            asset_names = result.asset_names,
            n_paths     = P,
            n_steps     = T,
            T           = result.T,
        )

        if not diagnostics:
            return new_result

        diag = self._compute_diagnostics(result, log_ret_sde, Z_noise)
        return new_result, diag

    def regime_stats(self, result: SimResult) -> dict:
        """
        Berechnet Regime-Statistiken: Trend- vs. Mean-Reversion-Dominanz
        basierend auf den Verhaltens-Pfaden.

        Returns dict pro Asset:
            trend_pct      : Anteil der Zeit in Trend-Regime
            mr_pct         : Anteil der Zeit in Mean-Reversion-Regime
            fomo_pct       : Anteil der Zeit mit FOMO-Bedingung erfuellt
            panic_pct      : Anteil der Zeit mit Panik-Vola
            avg_impact_pct : Durchschnittlicher tatsaechl. Impact (abs, %)
        """
        stats = {}
        window = self.cfg.regime_window
        thresh = self.cfg.regime_thresh

        for i, name in enumerate(result.asset_names):
            S   = result.prices[i]               # (P, T+1)
            V   = result.variances[i]             # (P, T+1)
            T   = result.n_steps

            # Rollender Trend: Return ueber window Bars
            trend_flags  = np.zeros((result.n_paths, T), dtype=bool)
            mr_flags     = np.zeros((result.n_paths, T), dtype=bool)

            for t in range(window, T):
                ret_t = (S[:, t] - S[:, t - window]) / (S[:, t - window] + 1e-12)
                trend_flags[:, t] = np.abs(ret_t) > thresh
                mr_flags[:, t]    = ~trend_flags[:, t]

            # FOMO-Proxy: extremer positiver oder negativer Log-Return
            log_ret = np.log(S[:, 1:] / S[:, :-1])
            fomo_flags = np.abs(log_ret) > 3 * np.abs(log_ret).mean()

            # Panik-Proxy: V > 2x urspruengliches V0
            V0_per_path = V[:, 0:1]
            panic_flags = V[:, 1:] > 2.0 * V0_per_path

            stats[name] = {
                "trend_pct":      float(trend_flags.mean()),
                "mr_pct":         float(mr_flags.mean()),
                "fomo_pct":       float(fomo_flags.mean()),
                "panic_pct":      float(panic_flags.mean()),
                "avg_vola_pct":   float(np.sqrt(V[:, -1]).mean() * 100),
            }
        return stats

    # ------------------------------------------------------------------
    # Diagnostik (numpy-only, wird nur bei diagnostics=True berechnet)
    # ------------------------------------------------------------------

    def _compute_diagnostics(
        self, result: SimResult, log_ret_sde, Z_noise
    ) -> OverlayDiagnostics:
        cfg = self.cfg
        n_a, P, T = result.prices.shape[0], result.n_paths, result.n_steps
        S   = result.prices

        net_sigs    = np.zeros((n_a, P, T), dtype=np.float64)
        fomo_evts   = np.zeros((n_a, P, T), dtype=bool)
        panic_lvls  = np.zeros((n_a, P, T), dtype=np.float64)
        impacts     = np.zeros((n_a, P, T), dtype=np.float64)

        for i in range(n_a):
            panic_level = np.zeros(P)
            for t in range(T):
                t_mom = max(t - cfg.mom_lookback, 0)
                t_mr  = max(t - cfg.mr_lookback,  0)
                S_now  = S[i, :, t]
                S_past = S[i, :, t_mom]
                ret_m  = (S_now - S_past) / (S_past + 1e-12)
                sig_m  = np.tanh(ret_m / cfg.mom_sensitivity) * cfg.mom_weight
                ma_val = S[i, :, t_mr:t + 1].mean(axis=1)
                dev    = (ma_val - S_now) / (ma_val + 1e-12)
                sig_r  = np.tanh(dev / cfg.mr_band) * cfg.mr_weight
                sig_n  = cfg.noise_weight * cfg.noise_sigma * Z_noise[i, :, t]
                net    = sig_m + sig_r + sig_n
                cons   = np.abs(sig_m + sig_r) / (cfg.mom_weight + cfg.mr_weight + 1e-12)
                fomo   = (cons > cfg.fomo_consensus) & (sig_m * sig_r > 0)
                net_f  = np.where(fomo, net * cfg.fomo_multiplier, net)
                impact = cfg.lambda_impact * np.sign(net_f) * np.abs(net_f) ** cfg.impact_beta
                exp_n  = cfg.noise_weight * cfg.noise_sigma * 0.7979
                z_sc   = np.abs(net_f) / (exp_n + 1e-12)
                overshoot_d = np.abs(net_f) - cfg.panic_threshold
                panic_level = np.where(
                    overshoot_d > 0.0,
                    panic_level + cfg.panic_vol_boost * overshoot_d,
                    panic_level * cfg.panic_decay,
                )
                net_sigs[i, :, t]   = net_f
                fomo_evts[i, :, t]  = fomo
                panic_lvls[i, :, t] = panic_level
                impacts[i, :, t]    = impact

        return OverlayDiagnostics(
            net_signals    = net_sigs,
            fomo_events    = fomo_evts,
            panic_levels   = panic_lvls,
            impact_applied = impacts,
        )


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import time
    from advanced_sde import (
        AdvancedSDESimulator, build_crypto_spec, build_stock_spec,
        _NUMBA as SDE_NUMBA,
    )

    print("=" * 65)
    print("Behavioral ABM Overlay -- Heston + Agenten-Feedback")
    print("=" * 65)
    print(f"   numba JIT: {'aktiv' if _NUMBA else 'numpy-Fallback'}")

    # --- SDE-Basis ---
    specs = [
        build_crypto_spec("BTC",  S0=65_000, mu=0.70, sigma_annual=0.85),
        build_crypto_spec("ETH",  S0=3_200,  mu=0.55, sigma_annual=0.90),
        build_stock_spec ("NVDA", S0=800,    mu=0.30, sigma_annual=0.45),
    ]
    corr = np.array([
        [1.00, 0.78, 0.35],
        [0.78, 1.00, 0.30],
        [0.35, 0.30, 1.00],
    ])
    sim    = AdvancedSDESimulator(specs, corr_matrix=corr,
                                   n_paths=10_000, T=1.0, n_steps=365,
                                   hurst=0.55, seed=42)

    if _NUMBA:
        print("   [JIT Warm-up SDE ...]", end=" ", flush=True)
        _w = AdvancedSDESimulator([build_stock_spec("W", 100)],
                                   n_paths=64, T=0.05, n_steps=5, seed=0)
        _w.run()
        print("fertig.")

    print("   [SDE Simulation ...]", end=" ", flush=True)
    t0     = time.perf_counter()
    result = sim.run()
    sde_ms = (time.perf_counter() - t0) * 1000
    print(f"{sde_ms:.0f} ms")

    # --- Behavioral Overlay ---
    cfg     = AgentConfig(
        mom_weight       = 0.40,
        mr_weight        = 0.35,
        noise_weight     = 0.25,
        lambda_impact    = 9e-4,
        fomo_multiplier  = 3.0,
        panic_vol_boost  = 0.15,
        panic_threshold  = 0.72,   # |net| > 72% des Max-Signals -> Panik
    )

    if _NUMBA:
        print("   [JIT Warm-up ABM ...]", end=" ", flush=True)
        _ov = BehavioralOverlay(AgentConfig(), n_assets=1, seed=0)
        _wr = AdvancedSDESimulator([build_stock_spec("W", 100)],
                                    n_paths=64, T=0.05, n_steps=5, seed=0).run()
        _ov.apply_behavioral_overlay(_wr)
        print("fertig.")

    overlay = BehavioralOverlay(cfg, n_assets=3, seed=7)

    print("   [ABM Overlay ...]", end=" ", flush=True)
    t0     = time.perf_counter()
    human, diag = overlay.apply_behavioral_overlay(result, diagnostics=True)
    abm_ms = (time.perf_counter() - t0) * 1000
    print(f"{abm_ms:.0f} ms")

    # --- Vergleich SDE vs. ABM ---
    print()
    print("-" * 65)
    print(f"{'Asset':<8} {'SDE End-Ret':>12} {'ABM End-Ret':>12} "
          f"{'SDE VaR95':>11} {'ABM VaR95':>11} {'FOMO%':>7} {'Panik%':>7}")
    print("-" * 65)

    sde_metrics = sim.risk_metrics(result,  confidence=0.95)
    abm_metrics = sim.risk_metrics(human, confidence=0.95)
    reg         = overlay.regime_stats(human)

    for name in [s.name for s in specs]:
        sm = sde_metrics[name]
        am = abm_metrics[name]
        r  = reg[name]
        print(f"{name:<8} "
              f"{sm['returns_mean']:>+12.4f} "
              f"{am['returns_mean']:>+12.4f} "
              f"{sm['VaR_95pct']:>+11.4f} "
              f"{am['VaR_95pct']:>+11.4f} "
              f"{r['fomo_pct']:>7.2%} "
              f"{r['panic_pct']:>7.2%}")

    print("-" * 65)
    print(f"\n   FOMO-Events (BTC Median-Pfad, erste 10 Steps):")
    fomo_btc = diag.fomo_events[0].mean(axis=0)[:10]
    print("   " + "  ".join(f"{v:.2f}" for v in fomo_btc))

    print(f"\n   Panic-Level (BTC Pfad #0, Steps 0-9):")
    print("   " + "  ".join(f"{v:.4f}" for v in diag.panic_levels[0, 0, :10]))

    print(f"\n   Laufzeiten: SDE={sde_ms:.0f}ms | ABM-Overlay={abm_ms:.0f}ms | "
          f"Gesamt={sde_ms+abm_ms:.0f}ms")
