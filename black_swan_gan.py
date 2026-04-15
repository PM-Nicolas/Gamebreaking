"""
black_swan_gan.py -- Adversariales GAN-Framework fuer Black-Swan-Szenarien
==========================================================================
Drei Ebenen:
  1. WGAN (Wasserstein GAN)        : Generator erzeugt Krisen-Szenarien
  2. Strategic TDA Attacker        : Adversarielle Angriffe auf Betti-Zahlen
  3. Genetischer Algorithmus (GA)  : Evolviert RL-Hyperparameter ueber Generationen

Self-Repair-Logik:
  Wenn der TDA-Radar eine neue Anomalie-Klasse verpasst ->
  automatische Erhoehung der TDA-Feature-Gewichtung im RL-Input.

Voraussetzungen: torch, scipy, rich, numpy, advanced_sde, behavioral_abm, tda_market

Verwendung:
    from black_swan_gan import BlackSwanGAN, GAConfig, RLGenome

    gan = BlackSwanGAN(n_assets=4, seed=42)
    report = gan.evolve(n_generations=100)
    gan.dashboard(report)
"""

from __future__ import annotations

import copy
import time
import warnings
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import wasserstein_distance

from advanced_sde import (
    AdvancedSDESimulator, AssetSpec, SimResult,
    build_crypto_spec, build_stock_spec,
)
from behavioral_abm import BehavioralOverlay, AgentConfig
from tda_market import (
    TDAConfig, TDAAnalyzer, analyze_multiasset,
    rolling_multiasset_tda,
)

# ---------------------------------------------------------------------------
# Konfiguration
# ---------------------------------------------------------------------------

@dataclass
class GAConfig:
    """Genetischer-Algorithmus-Parameter."""
    population_size: int   = 30    # Individuen pro Generation
    n_generations:   int   = 100
    elite_frac:      float = 0.15  # Top-Prozent bleibt unveraendert
    crossover_prob:  float = 0.65
    mutation_sigma:  float = 0.12  # Gaussian-Mutations-Std
    tournament_k:    int   = 4     # Turniergroesse fuer Selektion


@dataclass
class WGANConfig:
    """WGAN-Trainings-Parameter."""
    latent_dim:        int   = 32
    n_critic_steps:    int   = 5     # Critic-Updates pro Generator-Update
    gp_lambda:         float = 10.0  # Gradient-Penalty-Koeffizient
    lr_gen:            float = 1e-4
    lr_critic:         float = 1e-4
    n_gan_epochs:      int   = 200   # Initialer Vortraining-Epochs
    batch_size:        int   = 64
    scenario_len:      int   = 120   # Bars pro Krisen-Szenario
    n_scenarios_batch: int   = 200   # Szenarien pro GAN-Batch


@dataclass
class RLGenome:
    """
    Hyperparameter-Genom eines RL-Agenten.
    Wird vom GA evolviert; Fitness = Ueberleben in Krisen-Szenarien.
    """
    stop_loss:         float = 0.08   # Maximaler Verlust pro Position [0.02..0.25]
    take_profit:       float = 0.15   # Gewinn-Ziel pro Position    [0.05..0.50]
    leverage:          float = 1.0    # Kapital-Hebel               [1.0..3.0]
    position_size:     float = 0.20   # Anteil Kapital pro Trade    [0.05..0.50]
    max_dd_limit:      float = 0.20   # Portfolio-Drawdown-Stopp    [0.10..0.40]
    tda_weight:        float = 0.30   # TDA-Feature-Gewichtung in Obs [0..1]
    crash_hedge_frac:  float = 0.10   # Hedge-Anteil bei TDA-Alarm  [0..0.40]

    def clamp(self) -> "RLGenome":
        """Clampt alle Parameter auf gueltige Bereiche."""
        self.stop_loss       = float(np.clip(self.stop_loss,       0.02, 0.25))
        self.take_profit     = float(np.clip(self.take_profit,     0.05, 0.50))
        self.leverage        = float(np.clip(self.leverage,        1.0,  3.0))
        self.position_size   = float(np.clip(self.position_size,   0.05, 0.50))
        self.max_dd_limit    = float(np.clip(self.max_dd_limit,    0.10, 0.40))
        self.tda_weight      = float(np.clip(self.tda_weight,      0.0,  1.0))
        self.crash_hedge_frac= float(np.clip(self.crash_hedge_frac,0.0,  0.40))
        return self

    def to_array(self) -> np.ndarray:
        return np.array([
            self.stop_loss, self.take_profit, self.leverage,
            self.position_size, self.max_dd_limit,
            self.tda_weight, self.crash_hedge_frac,
        ])

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "RLGenome":
        g = cls(
            stop_loss       = arr[0],
            take_profit     = arr[1],
            leverage        = arr[2],
            position_size   = arr[3],
            max_dd_limit    = arr[4],
            tda_weight      = arr[5],
            crash_hedge_frac= arr[6],
        )
        return g.clamp()

    @classmethod
    def random(cls, rng: np.random.Generator) -> "RLGenome":
        return cls.from_array(rng.uniform(0, 1, 7))


# ---------------------------------------------------------------------------
# WGAN: Generator + Critic (PyTorch)
# ---------------------------------------------------------------------------

class _Generator(nn.Module):
    """
    Erzeugt Krisen-Parameter aus Latent-Vektor z.
    Output: [corr_flat (n*(n-1)/2), heston_xi (n), jump_intensity (n),
             rho_vec (n), panic_boost, fomo_mult]
    """
    def __init__(self, latent_dim: int, n_assets: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.LeakyReLU(0.2),
            nn.LayerNorm(128),
            nn.Linear(128, 256),
            nn.LeakyReLU(0.2),
            nn.LayerNorm(256),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, out_dim),
            nn.Tanh(),           # Output in [-1, +1]
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class _Critic(nn.Module):
    """
    Bewertet wie 'realistisch' eine Krisen-Szene ist.
    Input: statistische Merkmale des Szenarios (Momente + TDA-Features).
    Output: Wasserstein-Score (unbegrenzt, kein Sigmoid)
    """
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1),    # Kein Sigmoid: Wasserstein-Score
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Szenarien-Fingerprint (Critic-Input)
# ---------------------------------------------------------------------------

def _scenario_fingerprint(
    result: SimResult,
    tda_cfg: TDAConfig,
) -> np.ndarray:
    """
    Kompakter statistischer Fingerabdruck eines Szenarios fuer den Critic.

    Returns
    -------
    np.ndarray, shape (fingerprint_dim,)
    """
    prices = result.prices    # (n_assets, n_paths, T+1)
    n_a, P, T = prices.shape
    T -= 1

    log_ret = np.log(prices[:, :, 1:] / prices[:, :, :-1])  # (n_a, P, T)

    # Moment-Features pro Asset (mean, std, skew, kurtosis)
    moment_feats = []
    for i in range(n_a):
        r = log_ret[i].flatten()
        moment_feats.extend([
            float(r.mean()),
            float(r.std()),
            float(_skewness(r)),
            float(_kurtosis(r)),
        ])

    # Cross-Asset-Korrelation (obere Dreiecks-Matrix)
    mean_ret = log_ret.mean(axis=2)   # (n_a, P)
    corr_vals = []
    for i in range(n_a):
        for j in range(i + 1, n_a):
            c = float(np.corrcoef(mean_ret[i], mean_ret[j])[0, 1])
            corr_vals.append(0.0 if np.isnan(c) else c)

    # TDA-Features (Regime-Signal + Betti)
    mid = P // 2
    ret_sample = log_ret[:, mid, :].T    # (T, n_a)
    try:
        tda_res = analyze_multiasset(ret_sample, tda_cfg)
        tda_feats = [
            tda_res.regime_signal,
            tda_res.betti_1 / 10.0,
            tda_res.max_persistence_b1,
            tda_res.topological_entropy / 5.0,
        ]
    except Exception:
        tda_feats = [0.0, 0.0, 0.0, 0.0]

    # Max-Drawdown als Krisen-Indikator
    dd_feats = []
    for i in range(n_a):
        cum = prices[i, :, :].mean(axis=0)          # (T+1,) Mittelwert-Pfad
        peak = np.maximum.accumulate(cum)
        dd   = ((cum - peak) / (peak + 1e-12)).min()
        dd_feats.append(float(dd))

    fp = np.array(moment_feats + corr_vals + tda_feats + dd_feats,
                  dtype=np.float32)
    # NaN-Guard
    fp = np.where(np.isfinite(fp), fp, 0.0)
    return fp


def _skewness(x: np.ndarray) -> float:
    mu, std = x.mean(), x.std()
    if std < 1e-12:
        return 0.0
    return float(((x - mu) ** 3).mean() / std ** 3)


def _kurtosis(x: np.ndarray) -> float:
    mu, std = x.mean(), x.std()
    if std < 1e-12:
        return 0.0
    return float(((x - mu) ** 4).mean() / std ** 4 - 3.0)


# ---------------------------------------------------------------------------
# Szenario-Generator aus WGAN-Output
# ---------------------------------------------------------------------------

class ScenarioFactory:
    """
    Erzeugt konkrete Krisen-SimResults aus dem WGAN-Generator-Output.
    Verbindet GAN-Latentvektor mit AdvancedSDESimulator + BehavioralOverlay.
    """

    def __init__(
        self,
        base_specs:  List[AssetSpec],
        base_corr:   np.ndarray,
        gan_cfg:     WGANConfig,
        rng:         np.random.Generator,
    ):
        self.base_specs = base_specs
        self.base_corr  = base_corr
        self.cfg        = gan_cfg
        self.rng        = rng
        self.n          = len(base_specs)
        self.n_corr     = self.n * (self.n - 1) // 2

    def decode_genome(self, raw: np.ndarray) -> Tuple[List[AssetSpec], np.ndarray]:
        """
        Konvertiert GAN-Output ([-1,1]^out_dim) in SDE-Parameter.
        Mapping: raw -> abgewandelte AssetSpecs + Korrelationsmatrix
        """
        raw = np.clip(raw, -1, 1)
        n   = self.n
        nc  = self.n_corr
        specs_out = []

        for i, base in enumerate(self.base_specs):
            # xi (Vol-of-Vol): [0.2, 1.5] aus [-1,1]
            xi_new  = base.xi  * (1.0 + 0.6 * raw[i])
            xi_new  = float(np.clip(xi_new, 0.10, 2.0))

            # jump_intensity: [0, 20] aus [-1,1]
            ji_new  = base.jump_intensity * (1.5 + raw[n + i])
            ji_new  = float(np.clip(ji_new, 0.0, 25.0)) if base.crypto_mode else 0.0

            # rho (Leverage): [-0.95, -0.1] aus [-1,1]
            rho_new = -0.5 + 0.45 * raw[2 * n + i]
            rho_new = float(np.clip(rho_new, -0.95, -0.05))

            # mu: skaliert abwaerts fuer Crash
            mu_new  = base.mu * (0.5 + 0.5 * raw[3 * n + i] * (-1))
            mu_new  = float(np.clip(mu_new, -2.0, base.mu * 1.5))

            new_spec = copy.deepcopy(base)
            new_spec.xi             = xi_new
            new_spec.jump_intensity = ji_new
            new_spec.rho            = rho_new
            new_spec.mu             = mu_new
            # Krisenbedingt: Startvarianz hoher als Langfristmittelwert
            new_spec.V0             = float(np.clip(base.theta * (2.0 + raw[i]), 0.01, 4.0))
            specs_out.append(new_spec)

        # Korrelationsmatrix aus raw[4n : 4n+nc]
        corr_raw = raw[4 * n: 4 * n + nc]
        corr_new = self._build_corr(corr_raw)

        # Behavioral Params: panic, fomo
        idx = 4 * n + nc
        panic_boost  = float(np.clip(0.15 + 0.25 * raw[idx],     0.05, 0.40))
        fomo_mult    = float(np.clip(2.5  + 2.0  * raw[idx + 1], 1.0,  6.0))

        # Stash behavioral params in first spec (hack, retrieved by factory)
        specs_out[0]._gan_panic_boost = panic_boost
        specs_out[0]._gan_fomo_mult   = fomo_mult

        return specs_out, corr_new

    def _build_corr(self, raw_offdiag: np.ndarray) -> np.ndarray:
        """
        Baut positive-definite Korrelationsmatrix aus rohen off-diagonal Werten.
        Verwendet Neareset-Correlation-Matrix (Frobenius) fuer PD-Garantie.
        """
        n = self.n
        C = np.eye(n)
        k = 0
        for i in range(n):
            for j in range(i + 1, n):
                # Hohe Krisen-Korrelation: [0.3, 0.99]
                c_ij  = float(np.clip(0.65 + 0.34 * raw_offdiag[k], 0.05, 0.99))
                C[i, j] = C[j, i] = c_ij
                k += 1

        # Sicherstellen dass C positiv definit ist
        eigs = np.linalg.eigvalsh(C)
        if eigs.min() < 1e-4:
            C += (1e-3 - eigs.min()) * np.eye(n)
            d = np.sqrt(np.diag(C))
            C = C / np.outer(d, d)
        return C

    def generate_scenario(
        self,
        raw_params: np.ndarray,
        n_paths:    int = 500,
        T:          float = 0.5,
        n_steps:    int = 120,
    ) -> SimResult:
        """Erzeugt ein Krisen-Szenario aus GAN-Parametern."""
        specs, corr = self.decode_genome(raw_params)
        panic_boost = getattr(specs[0], '_gan_panic_boost', 0.20)
        fomo_mult   = getattr(specs[0], '_gan_fomo_mult',   3.0)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Feller-Warnungen im GAN gewollt
            sim = AdvancedSDESimulator(
                specs, corr_matrix=corr,
                n_paths=n_paths, T=T, n_steps=n_steps,
                hurst=0.45,  # Leicht mean-reverting fuer Crashs
                seed=int(self.rng.integers(0, 2**31)),
            )
            result = sim.run()

        abm_cfg = AgentConfig(
            panic_vol_boost  = panic_boost,
            fomo_multiplier  = fomo_mult,
            panic_threshold  = 0.50,  # Niedrigere Schwelle im Crash
        )
        overlay = BehavioralOverlay(abm_cfg, n_assets=self.n,
                                     seed=int(self.rng.integers(0, 2**31)))
        return overlay.apply_behavioral_overlay(result)


# ---------------------------------------------------------------------------
# Sliced Wasserstein Distance (effizient, O(n log n))
# ---------------------------------------------------------------------------

def sliced_wasserstein(
    X: np.ndarray,
    Y: np.ndarray,
    n_projections: int = 50,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """
    Sliced Wasserstein Distance zwischen zwei Feature-Matrizen.
    Viel schneller als exakte EMD fuer hochdimensionale Daten.

    Parameters
    ----------
    X, Y : (n, d) -- Feature-Matrizen der zwei Verteilungen
    """
    rng   = rng or np.random.default_rng()
    d     = X.shape[1]
    dists = []
    for _ in range(n_projections):
        theta = rng.standard_normal(d)
        theta /= np.linalg.norm(theta) + 1e-12
        px = X @ theta
        py = Y @ theta
        dists.append(wasserstein_distance(px, py))
    return float(np.mean(dists))


# ---------------------------------------------------------------------------
# TDA Adversarial Attacker
# ---------------------------------------------------------------------------

class TDAAttacker:
    """
    Strategischer Angreifer: Sucht GAN-Parameter, die das TDA-Radar
    an die Grenze der Erkennbarkeit fuehren.

    Ziel: regime_signal nahe am Detektions-Threshold (0.30) aber
    tatsaechlicher Drawdown maximal -- der ideale 'unsichtbare Crash'.
    """

    def __init__(
        self,
        factory:  ScenarioFactory,
        tda_cfg:  TDAConfig,
        threshold: float = 0.30,
    ):
        self.factory   = factory
        self.tda_cfg   = tda_cfg
        self.threshold = threshold

    def attack_fitness(
        self,
        raw_params: np.ndarray,
        n_paths:    int = 200,
    ) -> float:
        """
        Fitness fuer den TDA-Angreifer.

        Maximiert:
          -|regime_signal - threshold|   (nahe am Radar-Schwellenwert)
          + max_drawdown                  (tatsaechlich schlimmer Crash)
        """
        try:
            result = self.factory.generate_scenario(raw_params, n_paths=n_paths)
            prices = result.prices    # (n_a, n_paths, T+1)
            n_a    = prices.shape[0]

            # TDA auf mittlerem Pfad
            mid     = n_paths // 2
            ret_mat = np.log(prices[:, mid, 1:] / prices[:, mid, :-1]).T
            tda_res = analyze_multiasset(ret_mat, self.tda_cfg)
            regime  = tda_res.regime_signal

            # Drawdown des Portfolio-Mittelwerts
            port = prices.mean(axis=0).mean(axis=0)      # (T+1,)
            peak = np.maximum.accumulate(port)
            dd   = float(((port - peak) / (peak + 1e-12)).min())

            # Fitness: unsichtbarer Crash = nah am Threshold + maximaler DD
            stealth = -abs(regime - self.threshold)       # in [-1, 0]
            return stealth + abs(dd) * 2.0                # je schlechter Crash, desto besser

        except Exception:
            return -10.0

    def find_adversarial(
        self,
        out_dim:     int,
        n_iters:     int = 80,
        pop_size:    int = 20,
        sigma0:      float = 0.3,
        rng:         Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, float]:
        """
        CMA-ES Suche nach adversariellem Szenario.
        Gibt (bestes_param_array, fitness) zurueck.
        """
        rng = rng or np.random.default_rng()

        # Einfache (1+lambda)-ES als CMA-ES-Approximation
        best_x   = rng.uniform(-1, 1, out_dim)
        best_fit = self.attack_fitness(best_x)
        sigma    = sigma0

        for _ in range(n_iters):
            # Erzeugt lambda Nachkommen
            children = best_x + rng.normal(0, sigma, (pop_size, out_dim))
            children = np.clip(children, -1, 1)
            fits     = [self.attack_fitness(c) for c in children]
            best_child_idx = int(np.argmax(fits))
            if fits[best_child_idx] > best_fit:
                best_x   = children[best_child_idx]
                best_fit = fits[best_child_idx]
                sigma    = min(sigma * 1.1, 0.8)
            else:
                sigma    = max(sigma * 0.95, 0.05)

        return best_x, best_fit


# ---------------------------------------------------------------------------
# Fitness-Funktion fuer den RL-Agenten
# ---------------------------------------------------------------------------

def evaluate_rl_genome(
    genome:   RLGenome,
    scenarios: List[SimResult],
    tda_cfg:   TDAConfig,
) -> Dict[str, float]:
    """
    Simuliert einfache Handelsstrategie mit Genome-Parametern
    auf gegebenen Krisen-Szenarien.

    Strategie:
      - Kaufe wenn TDA-Regime-Signal < tda_weight * threshold
      - Stoppe Loss bei stop_loss
      - Nehme Gewinn bei take_profit
      - Halte Drawdown unter max_dd_limit

    Fitness = Sharpe * (1 - max_drawdown) * recovery_score
    """
    survivals     = []
    max_dds       = []
    recoveries    = []
    final_rets    = []

    for result in scenarios:
        prices = result.prices    # (n_a, n_paths, T+1)
        n_a, P, T_plus1 = prices.shape
        T = T_plus1 - 1

        # TDA-Regime-Signal fuer dieses Szenario
        mid     = P // 2
        ret_mat = np.log(prices[:, mid, 1:] / prices[:, mid, :-1]).T
        try:
            tda_res = analyze_multiasset(ret_mat, tda_cfg)
            regime  = tda_res.regime_signal
        except Exception:
            regime  = 0.5

        # Einfache Strategie-Simulation (vektorisiert ueber Pfade)
        # Verwende Asset 0 (oder Portfolio-Gleichgewicht)
        port_prices = prices.mean(axis=0)  # (P, T+1)

        capital     = np.ones(P, dtype=np.float64)
        in_market   = np.ones(P, dtype=bool)
        peak_cap    = np.ones(P, dtype=np.float64)
        entry_price = port_prices[:, 0].copy()

        for t in range(1, T + 1):
            cur  = port_prices[:, t]
            prev = port_prices[:, t - 1]
            ret  = (cur - prev) / (prev + 1e-12)

            # TDA-Hedge: wenn Regime-Signal hoch, reduziere Exposure
            hedge = genome.crash_hedge_frac * regime
            eff_exposure = genome.leverage * genome.position_size * (1.0 - hedge)
            eff_exposure = float(np.clip(eff_exposure, 0.0, genome.leverage))

            # Kapital-Update (nur wenn in_market)
            capital += in_market * eff_exposure * capital * ret

            # Stop-Loss / Take-Profit relativ zu Einstiegspreis
            total_ret = (cur - entry_price) / (entry_price + 1e-12)
            hit_sl    = (total_ret <= -genome.stop_loss) & in_market
            hit_tp    = (total_ret >= genome.take_profit) & in_market
            in_market[hit_sl | hit_tp] = False
            entry_price = np.where(~in_market, cur, entry_price)

            # Wieder einsteigen (naechster Bar nach Stop)
            reenter   = (~in_market) & (total_ret > -genome.stop_loss * 0.5)
            in_market[reenter] = True

            # Portfolio-Drawdown-Stopp
            peak_cap   = np.maximum(peak_cap, capital)
            port_dd    = (capital - peak_cap) / (peak_cap + 1e-12)
            in_market[port_dd <= -genome.max_dd_limit] = False
            capital    = np.maximum(capital, 0.01)  # Konkurs-Schutz

        # Metriken
        final_ret  = capital - 1.0                          # (P,)
        max_dd     = ((port_prices - np.maximum.accumulate(port_prices, axis=1))
                      / (np.maximum.accumulate(port_prices, axis=1) + 1e-12)).min()

        # Recovery: Anteil Pfade die sich von -30% erholen
        survived      = float((final_ret > -0.30).mean())
        recovery_score= float((final_ret > 0.0).mean())

        survivals.append(survived)
        max_dds.append(float(max_dd))
        recoveries.append(recovery_score)
        final_rets.append(float(final_ret.mean()))

    mean_ret = float(np.mean(final_rets))
    mean_dd  = float(np.mean(max_dds))
    mean_rec = float(np.mean(recoveries))
    survival = float(np.mean(survivals))
    std_ret  = float(np.std(final_rets)) + 1e-8

    sharpe   = mean_ret / std_ret
    fitness  = sharpe * (1 - abs(mean_dd)) * (0.5 + 0.5 * mean_rec)

    return {
        "fitness":        fitness,
        "survival_rate":  survival,
        "mean_return":    mean_ret,
        "max_drawdown":   mean_dd,
        "recovery_score": mean_rec,
        "sharpe":         sharpe,
    }


# ---------------------------------------------------------------------------
# Hauptklasse: BlackSwanGAN
# ---------------------------------------------------------------------------

class BlackSwanGAN:
    """
    Kombiniert WGAN, TDA-Attacker und genetischen Algorithmus.

    Ablauf:
      1. WGAN-Vortraining auf normalen SDE-Szenarien
      2. GA-Evolution: 100 Generationen
         a. WGAN generiert adversarielle Krisen-Szenarien
         b. TDA-Attacker verschaerft topologische Stealth
         c. RL-Genome werden auf Szenarien evaluiert
         d. Self-Repair: bei TDA-Miss -> TDA-Gewichte erhoehen
         e. Selektion + Crossover + Mutation
      3. Dashboard-Output
    """

    def __init__(
        self,
        n_assets:   int            = 4,
        ga_cfg:     GAConfig       = GAConfig(),
        wgan_cfg:   WGANConfig     = WGANConfig(),
        tda_cfg:    TDAConfig      = TDAConfig(),
        seed:       Optional[int]  = 42,
    ):
        self.n         = n_assets
        self.ga_cfg    = ga_cfg
        self.wgan_cfg  = wgan_cfg
        self.tda_cfg   = tda_cfg
        self.rng       = np.random.default_rng(seed)
        torch.manual_seed(seed or 42)

        # GAN Dimensions
        self.n_corr  = n_assets * (n_assets - 1) // 2
        self.out_dim = 4 * n_assets + self.n_corr + 2   # Generator-Output

        # Basis-Assets
        self.base_specs = [
            build_crypto_spec("BTC",  S0=65_000, mu=0.60, sigma_annual=0.80),
            build_crypto_spec("ETH",  S0=3_200,  mu=0.50, sigma_annual=0.85),
            build_stock_spec ("NVDA", S0=800,    mu=0.25, sigma_annual=0.45),
            build_stock_spec ("SPY",  S0=520,    mu=0.08, sigma_annual=0.18),
        ][:n_assets]

        self.base_corr = self._default_corr()

        # Szenarien-Fabrik
        self.factory = ScenarioFactory(
            self.base_specs, self.base_corr, wgan_cfg, self.rng
        )

        # WGAN
        fp_dim = 4 * n_assets + self.n_corr + 4 + n_assets   # Fingerprint-Dim
        self.generator = _Generator(wgan_cfg.latent_dim, n_assets, self.out_dim)
        self.critic    = _Critic(fp_dim)
        self.opt_gen   = optim.Adam(self.generator.parameters(),
                                     lr=wgan_cfg.lr_gen, betas=(0.0, 0.9))
        self.opt_crit  = optim.Adam(self.critic.parameters(),
                                     lr=wgan_cfg.lr_critic, betas=(0.0, 0.9))

        # TDA-Attacker
        self.attacker = TDAAttacker(self.factory, tda_cfg, threshold=0.30)

        # Tracking
        self.self_repair_count   = 0
        self.tda_miss_history:   List[int]   = []
        self.survival_history:   List[float] = []
        self.fitness_history:    List[float] = []
        self.tda_weight_history: List[float] = []

    def _default_corr(self) -> np.ndarray:
        n = self.n
        C = np.eye(n)
        base_corrs = [0.78, 0.35, 0.20, 0.30, 0.18, 0.55]
        k = 0
        for i in range(n):
            for j in range(i + 1, n):
                v = base_corrs[k] if k < len(base_corrs) else 0.3
                C[i, j] = C[j, i] = v
                k += 1
        return C

    # ------------------------------------------------------------------
    # WGAN-Training
    # ------------------------------------------------------------------

    def pretrain_wgan(
        self,
        n_real_scenarios: int = 400,
        verbose:          bool = True,
    ) -> List[float]:
        """
        Vortraining des WGAN auf echten SDE-Szenarien.
        Ziel: Generator lernt plausible Krisen-Verteilung.
        """
        cfg = self.wgan_cfg

        if verbose:
            print("   [WGAN Vortraining] Erzeuge Referenz-Szenarien...")

        # Referenz-Fingerabdruecke (reale Krisen via SDE)
        real_fps = []
        for _ in range(n_real_scenarios):
            raw = self.rng.uniform(-0.5, 0.5, self.out_dim)   # milde Krisen
            try:
                res = self.factory.generate_scenario(
                    raw, n_paths=50,
                    T=self.wgan_cfg.scenario_len / 252,
                    n_steps=self.wgan_cfg.scenario_len,
                )
                fp = _scenario_fingerprint(res, self.tda_cfg)
                real_fps.append(fp)
            except Exception:
                pass

        if len(real_fps) < 10:
            if verbose:
                print("   WGAN: Zu wenige Referenz-Szenarien. Ueberspringe.")
            return []

        real_fps = np.array(real_fps, dtype=np.float32)
        fp_dim   = real_fps.shape[1]

        # Critic neu initialisieren mit korrekter Dimension
        self.critic   = _Critic(fp_dim)
        self.opt_crit = optim.Adam(self.critic.parameters(),
                                    lr=cfg.lr_critic, betas=(0.0, 0.9))

        w_losses = []

        for epoch in range(cfg.n_gan_epochs):
            # --- Critic-Training (n_critic_steps) ---
            for _ in range(cfg.n_critic_steps):
                idx = self.rng.integers(0, len(real_fps), cfg.batch_size)
                real_batch = torch.tensor(real_fps[idx])

                z    = torch.randn(cfg.batch_size, cfg.latent_dim)
                fake_raw = self.generator(z).detach().numpy()

                fake_fps = []
                for raw in fake_raw:
                    try:
                        res = self.factory.generate_scenario(
                            raw, n_paths=30,
                            T=cfg.scenario_len / 252,
                            n_steps=cfg.scenario_len,
                        )
                        fp = _scenario_fingerprint(res, self.tda_cfg)
                        if len(fp) == fp_dim:
                            fake_fps.append(fp)
                    except Exception:
                        pass

                if len(fake_fps) == 0:
                    continue

                fake_batch = torch.tensor(
                    np.array(fake_fps[:cfg.batch_size], dtype=np.float32)
                )
                if len(fake_batch) < 2:
                    continue

                # Gradient Penalty (WGAN-GP)
                alpha  = torch.rand(min(len(real_batch), len(fake_batch)), 1)
                min_n  = min(len(real_batch), len(fake_batch))
                interp = (alpha * real_batch[:min_n]
                          + (1 - alpha) * fake_batch[:min_n]).requires_grad_(True)
                d_interp = self.critic(interp)
                grads    = torch.autograd.grad(
                    d_interp, interp,
                    grad_outputs=torch.ones_like(d_interp),
                    create_graph=True, retain_graph=True,
                )[0]
                gp = ((grads.norm(2, dim=1) - 1) ** 2).mean()

                self.opt_crit.zero_grad()
                loss_c = (self.critic(fake_batch).mean()
                          - self.critic(real_batch[:len(fake_batch)]).mean()
                          + cfg.gp_lambda * gp)
                loss_c.backward()
                self.opt_crit.step()

            # --- Generator-Training ---
            z        = torch.randn(cfg.batch_size // 4, cfg.latent_dim)
            fake_raw = self.generator(z)

            gen_fps = []
            for raw in fake_raw.detach().numpy():
                try:
                    res = self.factory.generate_scenario(
                        raw, n_paths=20,
                        T=cfg.scenario_len / 252,
                        n_steps=cfg.scenario_len,
                    )
                    fp = _scenario_fingerprint(res, self.tda_cfg)
                    if len(fp) == fp_dim:
                        gen_fps.append(fp)
                except Exception:
                    pass

            if gen_fps:
                gen_batch = torch.tensor(
                    np.array(gen_fps, dtype=np.float32), requires_grad=False
                )
                loss_g = -self.critic(gen_batch).mean()
                self.opt_gen.zero_grad()
                loss_g.backward()
                self.opt_gen.step()
                w_losses.append(float(loss_g.item()))

            if verbose and (epoch + 1) % 50 == 0:
                wl = np.mean(w_losses[-20:]) if w_losses else float("nan")
                print(f"   Epoch {epoch+1:4d}/{cfg.n_gan_epochs} | "
                      f"W-Loss: {wl:+.4f}")

        return w_losses

    # ------------------------------------------------------------------
    # Szenarien via WGAN generieren
    # ------------------------------------------------------------------

    def generate_crisis_batch(
        self,
        n_scenarios:  int = 20,
        use_attacker: bool = True,
    ) -> List[SimResult]:
        """
        Erzeugt einen Batch Krisen-Szenarien.
        50% vom WGAN, 50% vom TDA-Attacker (wenn aktiviert).
        """
        scenarios = []
        n_wgan    = n_scenarios // 2 if use_attacker else n_scenarios
        n_attack  = n_scenarios - n_wgan

        # WGAN-Szenarien
        z       = torch.randn(n_wgan, self.wgan_cfg.latent_dim)
        raw_arr = self.generator(z).detach().numpy()

        for raw in raw_arr:
            try:
                res = self.factory.generate_scenario(
                    raw, n_paths=200,
                    T=self.wgan_cfg.scenario_len / 252,
                    n_steps=self.wgan_cfg.scenario_len,
                )
                scenarios.append(res)
            except Exception:
                pass

        # TDA-Attacker-Szenarien
        if use_attacker and n_attack > 0:
            for _ in range(n_attack):
                try:
                    adv_params, _ = self.attacker.find_adversarial(
                        self.out_dim, n_iters=30, pop_size=10, rng=self.rng
                    )
                    res = self.factory.generate_scenario(
                        adv_params, n_paths=200,
                        T=self.wgan_cfg.scenario_len / 252,
                        n_steps=self.wgan_cfg.scenario_len,
                    )
                    scenarios.append(res)
                except Exception:
                    pass

        return scenarios if scenarios else [
            self.factory.generate_scenario(
                self.rng.uniform(-1, 1, self.out_dim), n_paths=100,
                T=0.5, n_steps=120,
            )
        ]

    # ------------------------------------------------------------------
    # Genetischer Algorithmus
    # ------------------------------------------------------------------

    def _crossover(self, p1: RLGenome, p2: RLGenome) -> RLGenome:
        a1, a2 = p1.to_array(), p2.to_array()
        mask   = self.rng.random(len(a1)) < self.ga_cfg.crossover_prob
        child  = np.where(mask, a1, a2)
        return RLGenome.from_array(child)

    def _mutate(self, g: RLGenome) -> RLGenome:
        arr  = g.to_array()
        arr += self.rng.normal(0, self.ga_cfg.mutation_sigma, len(arr))
        return RLGenome.from_array(arr)

    def _tournament_select(
        self,
        population: List[RLGenome],
        fitnesses:  List[float],
    ) -> RLGenome:
        k    = min(self.ga_cfg.tournament_k, len(population))
        idxs = self.rng.choice(len(population), k, replace=False)
        best = max(idxs, key=lambda i: fitnesses[i])
        return population[best]

    def _self_repair(
        self,
        population:   List[RLGenome],
        tda_miss_cnt: int,
    ) -> List[RLGenome]:
        """
        Wenn TDA-Misses in dieser Generation > Threshold:
        Erhoehe tda_weight in der gesamten Population.
        """
        if tda_miss_cnt > len(population) * 0.3:
            boost = 0.05 * (tda_miss_cnt / len(population))
            for g in population:
                g.tda_weight = float(np.clip(g.tda_weight + boost, 0.0, 1.0))
                g.crash_hedge_frac = float(
                    np.clip(g.crash_hedge_frac + boost * 0.5, 0.0, 0.40)
                )
            self.self_repair_count += 1
            return population
        return population

    # ------------------------------------------------------------------
    # Haupt-Evolution
    # ------------------------------------------------------------------

    def evolve(self, n_generations: Optional[int] = None, verbose: bool = True) -> dict:
        """
        Fuehrt die vollstaendige Evolution durch.

        Returns
        -------
        dict mit History-Arrays fuer Dashboard
        """
        cfg = self.ga_cfg
        n_gen = n_generations or cfg.n_generations

        # Initialpopulation
        population = [RLGenome.random(self.rng)
                      for _ in range(cfg.population_size)]

        best_genome    = population[0]
        best_fitness   = float("-inf")

        gen_history = []

        if verbose:
            print(f"\n{'='*65}")
            print(f"  GA Evolution: {n_gen} Generationen x {cfg.population_size} Individuen")
            print(f"{'='*65}")

        for gen in range(1, n_gen + 1):
            t0 = time.perf_counter()

            # 1. Krisen-Szenarien generieren
            use_att = gen > 5   # Erst nach Stabilisierung angreifen
            scenarios = self.generate_crisis_batch(
                n_scenarios  = 8,
                use_attacker = use_att,
            )

            # 2. Population evaluieren
            fitnesses  = []
            tda_misses = 0

            for genome in population:
                eval_res = evaluate_rl_genome(genome, scenarios, self.tda_cfg)
                fitnesses.append(eval_res["fitness"])

                # TDA-Miss-Detektion: Survival niedrig aber TDA-Warnung fehlte
                for res in scenarios[:3]:
                    try:
                        mid = 100
                        ret_mat = np.log(
                            res.prices[:, mid, 1:] / res.prices[:, mid, :-1]
                        ).T
                        tda_r = analyze_multiasset(ret_mat, self.tda_cfg)
                        dd    = (res.prices.mean(axis=0).mean(axis=0)[-1]
                                 / res.prices.mean(axis=0).mean(axis=0)[0] - 1.0)
                        if dd < -0.15 and tda_r.regime_signal < 0.25:
                            tda_misses += 1
                    except Exception:
                        pass

            # 3. Self-Repair
            population = self._self_repair(population, tda_misses)

            # 4. Elite-Selektion
            sorted_idx = np.argsort(fitnesses)[::-1]
            n_elite    = max(1, int(cfg.population_size * cfg.elite_frac))
            elite      = [population[i] for i in sorted_idx[:n_elite]]

            if fitnesses[sorted_idx[0]] > best_fitness:
                best_fitness = fitnesses[sorted_idx[0]]
                best_genome  = copy.deepcopy(population[sorted_idx[0]])

            # 5. Neue Generation: Crossover + Mutation
            new_pop = elite[:]
            while len(new_pop) < cfg.population_size:
                p1 = self._tournament_select(population, fitnesses)
                p2 = self._tournament_select(population, fitnesses)
                child = self._crossover(p1, p2)
                child = self._mutate(child)
                new_pop.append(child)
            population = new_pop[:cfg.population_size]

            # 6. Statistiken
            survival_vals = []
            for genome in elite[:3]:
                er = evaluate_rl_genome(genome, scenarios[:3], self.tda_cfg)
                survival_vals.append(er["survival_rate"])

            mean_survival = float(np.mean(survival_vals)) if survival_vals else 0.0
            mean_fit      = float(np.mean(fitnesses))
            mean_tda_w    = float(np.mean([g.tda_weight for g in population]))

            self.survival_history.append(mean_survival)
            self.fitness_history.append(mean_fit)
            self.tda_weight_history.append(mean_tda_w)
            self.tda_miss_history.append(tda_misses)

            elapsed = time.perf_counter() - t0

            gen_rec = {
                "gen":          gen,
                "mean_fitness": mean_fit,
                "best_fitness": best_fitness,
                "survival":     mean_survival,
                "tda_misses":   tda_misses,
                "tda_weight":   mean_tda_w,
                "self_repairs": self.self_repair_count,
                "elapsed_s":    elapsed,
            }
            gen_history.append(gen_rec)

            if verbose and (gen % 10 == 0 or gen <= 5):
                rep_flag = f" [REPAIR x{self.self_repair_count}]" if tda_misses > 2 else ""
                print(
                    f"  Gen {gen:3d}/{n_gen} | "
                    f"Fit: {mean_fit:+.4f} | "
                    f"Best: {best_fitness:+.4f} | "
                    f"Surv: {mean_survival:.2%} | "
                    f"TDA-Miss: {tda_misses:2d} | "
                    f"TDA-w: {mean_tda_w:.3f} | "
                    f"{elapsed:.1f}s{rep_flag}"
                )

        return {
            "history":        gen_history,
            "best_genome":    best_genome,
            "best_fitness":   best_fitness,
            "survival_hist":  self.survival_history,
            "fitness_hist":   self.fitness_history,
            "tda_weight_hist":self.tda_weight_history,
            "tda_miss_hist":  self.tda_miss_history,
            "self_repair_cnt":self.self_repair_count,
        }

    # ------------------------------------------------------------------
    # Dashboard
    # ------------------------------------------------------------------

    def dashboard(self, report: dict) -> None:
        """
        Text-basiertes Dashboard mit rich-Formatierung.
        Zeigt Evolution von Survival-Rate, Fitness und TDA-Gewicht.
        """
        try:
            from rich.console import Console
            from rich.table  import Table
            from rich.panel  import Panel
            from rich.text   import Text
            _RICH = True
        except ImportError:
            _RICH = False

        hist    = report["history"]
        surv    = report["survival_hist"]
        fit     = report["fitness_hist"]
        tda_w   = report["tda_weight_hist"]
        tda_m   = report["tda_miss_hist"]
        best    = report["best_genome"]
        n_rep   = report["self_repair_cnt"]

        if _RICH:
            console = Console()

            # Haupt-Panel
            console.print(Panel.fit(
                f"[bold cyan]Black Swan GAN -- Evolutions-Dashboard[/]\n"
                f"Generationen: {len(hist)} | Self-Repairs: [red]{n_rep}[/] | "
                f"Best Fitness: [green]{report['best_fitness']:+.4f}[/]",
                border_style="cyan",
            ))

            # Generationen-Tabelle (jede 10.)
            table = Table(title="Generationen-Verlauf (jede 10. Generation)")
            table.add_column("Gen",     style="cyan",  width=5)
            table.add_column("Fitness", style="green", width=9)
            table.add_column("Survival",style="yellow",width=9)
            table.add_column("TDA-w",   style="blue",  width=7)
            table.add_column("Misses",  style="red",   width=7)
            table.add_column("Repair",  style="magenta",width=7)

            for rec in hist:
                if rec["gen"] % 10 == 0 or rec["gen"] <= 3 or rec["gen"] == len(hist):
                    repair_str = f"[red]x{rec['self_repairs']}[/]" if rec["self_repairs"] > 0 else "-"
                    table.add_row(
                        str(rec["gen"]),
                        f"{rec['mean_fitness']:+.4f}",
                        f"{rec['survival']:.2%}",
                        f"{rec['tda_weight']:.3f}",
                        str(rec["tda_misses"]),
                        repair_str,
                    )
            console.print(table)

            # ASCII-Sparklines
            def sparkline(vals: List[float], width: int = 40) -> str:
                chars = " ._-=+*#@"   # ASCII-sicher (cp1252-kompatibel)
                if not vals:
                    return "-"
                lo, hi = min(vals), max(vals)
                rng_ = hi - lo if hi > lo else 1e-9
                step = max(1, len(vals) // width)
                result = ""
                for i in range(0, len(vals), step):
                    v = vals[i]
                    idx = int((v - lo) / rng_ * (len(chars) - 1))
                    result += chars[idx]
                return result

            console.print(Panel(
                f"[yellow]Fitness:      [/][green]{sparkline(fit)}[/]\n"
                f"[yellow]Survival:     [/][cyan]{sparkline(surv)}[/]\n"
                f"[yellow]TDA-Gewicht:  [/][blue]{sparkline(tda_w)}[/]\n"
                f"[yellow]TDA-Misses:   [/][red]{sparkline([float(x) for x in tda_m])}[/]",
                title="[bold]Verlauf (Sparkline)[/]",
                border_style="blue",
            ))

            # Bestes Genom
            console.print(Panel(
                f"stop_loss:        [green]{best.stop_loss:.4f}[/]  (2-25%)\n"
                f"take_profit:      [green]{best.take_profit:.4f}[/]  (5-50%)\n"
                f"leverage:         [green]{best.leverage:.4f}[/]  (1-3x)\n"
                f"position_size:    [green]{best.position_size:.4f}[/]  (5-50%)\n"
                f"max_dd_limit:     [green]{best.max_dd_limit:.4f}[/]  (10-40%)\n"
                f"tda_weight:       [bold cyan]{best.tda_weight:.4f}[/]  (0-1)\n"
                f"crash_hedge_frac: [bold cyan]{best.crash_hedge_frac:.4f}[/]  (0-40%)",
                title="[bold]Bestes RL-Genom[/]",
                border_style="green",
            ))

        else:
            # Fallback ohne rich
            print("\n" + "=" * 65)
            print("  BLACK SWAN GAN -- Evolutions-Dashboard")
            print("=" * 65)
            print(f"  Generationen: {len(hist)}")
            print(f"  Self-Repairs: {n_rep}")
            print(f"  Best Fitness: {report['best_fitness']:+.4f}")
            print(f"\n  {'Gen':>4}  {'Fitness':>8}  {'Survival':>9}  "
                  f"{'TDA-w':>7}  {'Misses':>6}")
            for rec in hist:
                if rec["gen"] % 10 == 0 or rec["gen"] <= 3:
                    print(f"  {rec['gen']:4d}  {rec['mean_fitness']:+8.4f}  "
                          f"{rec['survival']:9.2%}  {rec['tda_weight']:7.4f}  "
                          f"{rec['tda_misses']:6d}")
            print(f"\n  Bestes Genom:")
            for k, v in best.__dict__.items():
                print(f"    {k:<22} {v:.4f}")

        # Matplotlib-Visualisierung (optional)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(2, 2, figsize=(12, 8))
            fig.suptitle("Black Swan GAN -- Evolutions-Dashboard", fontsize=14)
            gens = [r["gen"] for r in hist]

            ax = axes[0, 0]
            ax.plot(gens, fit,  color="tab:green", label="Mean Fitness")
            ax.plot(gens, [r["best_fitness"] for r in hist],
                    color="lime", linestyle="--", label="Best Fitness")
            ax.set_title("Fitness-Verlauf")
            ax.legend(); ax.grid(alpha=0.3)

            ax = axes[0, 1]
            ax.fill_between(gens, 0, [s * 100 for s in surv],
                             alpha=0.5, color="tab:cyan")
            ax.plot(gens, [s * 100 for s in surv], color="tab:cyan")
            ax.set_title("Survival-Rate (%) ueber Generationen")
            ax.set_ylabel("Survival %"); ax.grid(alpha=0.3)
            ax.axhline(80, color="red", linestyle=":", label="80%-Ziel")
            ax.legend()

            ax = axes[1, 0]
            ax.plot(gens, tda_w, color="tab:blue", label="TDA-Gewicht (Ø Pop.)")
            if n_rep > 0:
                repair_gens = [r["gen"] for r in hist if r.get("self_repairs", 0) > 0]
                for rg in repair_gens:
                    ax.axvline(rg, color="red", alpha=0.3, linewidth=0.8)
            ax.set_title("TDA-Feature-Gewicht (Self-Repair = rote Linien)")
            ax.legend(); ax.grid(alpha=0.3)

            ax = axes[1, 1]
            ax.bar(gens, tda_m, color="tab:red", alpha=0.7, label="TDA-Misses")
            ax.set_title("TDA-Detektions-Misses pro Generation")
            ax.set_ylabel("Anzahl Misses"); ax.grid(alpha=0.3)

            plt.tight_layout()
            plt.savefig("black_swan_dashboard.png", dpi=120, bbox_inches="tight")
            print("\n  Dashboard gespeichert: black_swan_dashboard.png")
        except Exception as e:
            print(f"  Matplotlib-Plot uebersprungen: {e}")


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 65)
    print("  Black Swan GAN -- Initialisierung")
    print("=" * 65)

    gan_cfg  = GAConfig(population_size=16, n_generations=25)
    wgan_cfg = WGANConfig(n_gan_epochs=40, batch_size=16,
                           scenario_len=60, n_scenarios_batch=40)
    tda_cfg  = TDAConfig(max_homology_dim=1, n_perm=80, window=50, step=5)

    gan = BlackSwanGAN(
        n_assets = 4,
        ga_cfg   = gan_cfg,
        wgan_cfg = wgan_cfg,
        tda_cfg  = tda_cfg,
        seed     = 42,
    )

    print("\n[1] WGAN Vortraining...")
    w_losses = gan.pretrain_wgan(n_real_scenarios=40, verbose=True)
    if w_losses:
        print(f"   Finaler W-Loss: {np.mean(w_losses[-10:]):+.4f}")

    print("\n[2] TDA Adversarial Attack Test...")
    adv_params, adv_fit = gan.attacker.find_adversarial(
        gan.out_dim, n_iters=25, pop_size=10, rng=gan.rng
    )
    adv_res = gan.factory.generate_scenario(adv_params, n_paths=100)
    mid     = 50
    ret_mat = np.log(adv_res.prices[:, mid, 1:] / adv_res.prices[:, mid, :-1]).T
    tda_adv = analyze_multiasset(ret_mat, tda_cfg)
    dd_adv  = (adv_res.prices.mean(axis=0).mean(axis=0)[-1] /
               adv_res.prices.mean(axis=0).mean(axis=0)[0] - 1.0)
    print(f"   Adversarielles Szenario:")
    print(f"   - Regime-Signal (TDA):  {tda_adv.regime_signal:.4f}  (Ziel ~0.30)")
    print(f"   - Betti-1 (Schleifen):  {tda_adv.betti_1}")
    print(f"   - Tatsaechtl. Drawdown: {dd_adv:+.4f}  (je mehr negativ desto besser)")
    print(f"   - Attacker-Fitness:     {adv_fit:+.4f}")
    print(f"   -> TDA {'VERPASST' if tda_adv.regime_signal < 0.3 else 'ERKENNT'} "
          f"den Crash (Signal {'<' if tda_adv.regime_signal < 0.3 else '>='} 0.30)")

    print(f"\n[3] GA-Evolution ({gan_cfg.n_generations} Generationen)...")
    report = gan.evolve(verbose=True)

    print(f"\n[4] Dashboard")
    gan.dashboard(report)

    print(f"\n  Zusammenfassung:")
    print(f"  Self-Repair ausgeloest: {report['self_repair_cnt']}x")
    print(f"  Finale Survival-Rate:   {report['survival_hist'][-1]:.2%}")
    print(f"  TDA-Gewicht (Start):    {report['tda_weight_hist'][0]:.4f}")
    print(f"  TDA-Gewicht (Ende):     {report['tda_weight_hist'][-1]:.4f}")
    if report["tda_weight_hist"][-1] > report["tda_weight_hist"][0]:
        print(f"  >> Self-Repair hat TDA-Gewicht erhoeht!")
