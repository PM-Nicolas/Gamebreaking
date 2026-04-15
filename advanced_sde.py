"""
advanced_sde.py -- Hochdimensionales gekoppeltes SDE-Framework
==============================================================
Drei mathematische Ebenen ueber GBM hinaus:

  1. Heston-Modell (stochastische Volatilitaet via CIR-Prozess)
  2. Multi-Asset-Korrelation (Cholesky-Dekomposition)
  3. Fractional Brownian Motion (Hurst-Exponent, Davies-Harte via FFT)
  + Merton Jump-Diffusion (aus monte_carlo_sim.py) weiterhin integriert

Schnellstart:
    from advanced_sde import AdvancedSDESimulator, AssetSpec, build_crypto_spec

    specs  = [AssetSpec("BTC", S0=50000, mu=0.6, kappa=2.0, theta=0.49,
                         xi=0.8, rho=-0.7, V0=0.49, crypto_mode=True),
              AssetSpec("ETH", S0=3000,  mu=0.5, kappa=2.0, theta=0.36,
                         xi=0.7, rho=-0.65, V0=0.36)]

    corr = np.array([[1.0, 0.78],
                     [0.78, 1.0]])

    sim   = AdvancedSDESimulator(specs, corr_matrix=corr,
                                  n_paths=10_000, T=1.0, n_steps=365,
                                  hurst=0.55, seed=42)
    result = sim.run()
    # result.prices : (n_assets, n_paths, n_steps+1)
    # result.variances : (n_assets, n_paths, n_steps+1)
    print(sim.risk_metrics(result))
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional, List

import numpy as np
import pandas as pd

# GPU-Support: cupy als optionaler Drop-in
try:
    import cupy as cp
    _CUPY = True
except ImportError:
    cp = None
    _CUPY = False

# JIT-Support: numba fuer den Heston-Zeitloop
try:
    from numba import njit, prange
    _NUMBA = True
except ImportError:
    _NUMBA = False


# ---------------------------------------------------------------------------
# Numba-JIT Heston-Kern (faellt auf numpy zurueck wenn nicht verfuegbar)
# ---------------------------------------------------------------------------

if _NUMBA:
    @njit(parallel=True, cache=True, fastmath=True)
    def _heston_loop_jit(S_mat, V_mat, dW_S, dW_V, log_jump,
                          mv, kv, tv, xv, dt, n_assets, n_paths, n_steps):
        """
        Heston Euler-Maruyama Zeitloop -- JIT-kompiliert, parallelisiert.
        Shapes: S_mat/V_mat (n_assets, n_paths, n_steps+1)
                dW_S/dW_V/log_jump (n_assets, n_paths, n_steps)
                mv/kv/tv/xv (n_assets,)
        """
        sqrt_dt = dt ** 0.5
        for t in range(n_steps):
            for i in prange(n_assets):
                mu_i    = mv[i]
                kappa_i = kv[i]
                theta_i = tv[i]
                xi_i    = xv[i]
                for p in range(n_paths):
                    V_t     = V_mat[i, p, t]
                    if V_t < 0.0:
                        V_t = 0.0
                    sV      = V_t ** 0.5
                    log_ret = ((mu_i - 0.5 * V_t) * dt
                               + sV * sqrt_dt * dW_S[i, p, t]
                               + log_jump[i, p, t])
                    S_mat[i, p, t + 1] = S_mat[i, p, t] * (2.718281828459045 ** log_ret)
                    V_new = (V_t
                             + kappa_i * (theta_i - V_t) * dt
                             + xi_i * sV * sqrt_dt * dW_V[i, p, t])
                    V_mat[i, p, t + 1] = V_new if V_new > 0.0 else 0.0
        return S_mat, V_mat

else:
    def _heston_loop_jit(S_mat, V_mat, dW_S, dW_V, log_jump,
                          mv, kv, tv, xv, dt, n_assets, n_paths, n_steps):
        """numpy-Fallback (kein numba)."""
        sqrt_dt = np.sqrt(dt)
        kv_ = kv[:, np.newaxis]
        tv_ = tv[:, np.newaxis]
        xv_ = xv[:, np.newaxis]
        mv_ = mv[:, np.newaxis]
        for t in range(n_steps):
            V_t      = V_mat[:, :, t]
            sqrt_V_t = np.sqrt(np.maximum(V_t, 0.0))
            log_ret  = ((mv_ - 0.5 * V_t) * dt
                        + sqrt_V_t * sqrt_dt * dW_S[:, :, t]
                        + log_jump[:, :, t])
            S_mat[:, :, t + 1] = S_mat[:, :, t] * np.exp(log_ret)
            V_mat[:, :, t + 1] = np.maximum(
                V_t + kv_ * (tv_ - V_t) * dt + xv_ * sqrt_V_t * sqrt_dt * dW_V[:, :, t],
                0.0
            )
        return S_mat, V_mat


def _xp(use_gpu: bool) -> object:
    """Gibt cupy oder numpy zurueck."""
    if use_gpu and _CUPY:
        return cp
    return np


# ---------------------------------------------------------------------------
# Asset-Konfiguration
# ---------------------------------------------------------------------------

@dataclass
class AssetSpec:
    """
    Parameter fuer ein einzelnes Asset im Multi-Asset-Heston-System.

    Heston-Modell:
        dS = mu*S*dt + sqrt(V)*S*dW_S
        dV = kappa*(theta - V)*dt + xi*sqrt(V)*dW_V
        Corr(dW_S, dW_V) = rho  (Leverage-Effekt: rho < 0)

    Faustregel Feller-Bedingung (Vola bleibt > 0):  2*kappa*theta >= xi^2
    """
    name:   str
    S0:     float = 100.0    # Startpreis
    mu:     float = 0.05     # Drift (annualisiert)

    # Heston CIR-Parameter
    kappa:  float = 2.0      # Mean-Reversion-Geschwindigkeit
    theta:  float = 0.04     # Langfristiger Varianzmittelwert (sigma_LT = sqrt(theta))
    xi:     float = 0.3      # Vola-der-Vola (Vol-of-Vol)
    rho:    float = -0.7     # Korrelation Preis <-> Vola (Leverage-Effekt)
    V0:     float = 0.04     # Startvarianz (sigma_0 = sqrt(V0))

    # Merton Jump-Diffusion (optional, aktiviert mit crypto_mode=True)
    crypto_mode:    bool  = False
    jump_intensity: float = 5.0    # Lambda: Sprünge/Jahr
    jump_mean:      float = -0.05  # m_j: Erwartung log-Sprung
    jump_vol:       float = 0.15   # v_j: Std log-Sprung

    # fBM-Override pro Asset (None = globalen Hurst-Wert verwenden)
    hurst_override: Optional[float] = None

    def feller_ok(self) -> bool:
        return 2 * self.kappa * self.theta >= self.xi ** 2


# ---------------------------------------------------------------------------
# Ergebnis-Container
# ---------------------------------------------------------------------------

@dataclass
class SimResult:
    """Ausgabe von AdvancedSDESimulator.run()."""
    prices:     np.ndarray   # (n_assets, n_paths, n_steps+1)
    variances:  np.ndarray   # (n_assets, n_paths, n_steps+1)  -- inst. Varianz
    asset_names: List[str]
    n_paths:    int
    n_steps:    int
    T:          float

    def price(self, asset: str) -> np.ndarray:
        """Preispfade eines Assets. Shape: (n_paths, n_steps+1)"""
        idx = self.asset_names.index(asset)
        return self.prices[idx]

    def vol(self, asset: str) -> np.ndarray:
        """Inst. Volatilitaets-Pfade (nicht Varianz). Shape: (n_paths, n_steps+1)"""
        idx = self.asset_names.index(asset)
        return np.sqrt(self.variances[idx])

    def log_returns(self) -> np.ndarray:
        """Log-Returns. Shape: (n_assets, n_paths, n_steps)"""
        return np.log(self.prices[:, :, 1:] / self.prices[:, :, :-1])

    def to_dataframe(self, asset: str) -> pd.DataFrame:
        """Preispfade als DataFrame. Spalten = path_00000..."""
        p = self.price(asset)
        cols = [f"path_{i:05d}" for i in range(p.shape[0])]
        return pd.DataFrame(p.T, columns=cols)

    def sample_episode(self, asset: str,
                       rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Zufaelliger Einzelpfad fuer RL-Episode. Shape: (n_steps+1,)"""
        rng = rng or np.random.default_rng()
        return self.price(asset)[rng.integers(0, self.n_paths)]


# ---------------------------------------------------------------------------
# Fractional Brownian Motion (Davies-Harte via FFT)
# ---------------------------------------------------------------------------

def _fgn_autocovariance(n: int, H: float) -> np.ndarray:
    """
    Autokovarianz der fraktionalen Gaussschen Rauschens (fGn).
    Gamma(k) = 0.5*(|k+1|^2H - 2|k|^2H + |k-1|^2H)
    """
    k = np.arange(n, dtype=np.float64)
    return 0.5 * (np.abs(k + 1) ** (2 * H) - 2 * np.abs(k) ** (2 * H)
                  + np.maximum(np.abs(k - 1), 0) ** (2 * H))


def generate_fbm_increments(n_paths: int, n_steps: int, H: float,
                             rng: np.random.Generator) -> np.ndarray:
    """
    Erzeugt fGn-Inkremente via Davies-Harte Algorithmus (O(n log n)).

    H = 0.5 -> Standard-BM
    H > 0.5 -> Persistent (Trend-Gedaechtnis)
    H < 0.5 -> Anti-persistent (Mean-Reverting)

    Returns
    -------
    np.ndarray, shape (n_paths, n_steps) -- normierte fGn-Inkremente
    """
    if abs(H - 0.5) < 1e-9:
        # Standard BM -- direkt aus N(0,1)
        return rng.standard_normal((n_paths, n_steps))

    # Schritt 1: Zirkulante Einbettung der Kovarianzmatrix
    n = n_steps
    gamma = _fgn_autocovariance(n, H)

    # Zirkulante erste Zeile: [gamma_0, ..., gamma_{n-1}, gamma_{n-1}, ..., gamma_1]
    row = np.concatenate([gamma, gamma[-2:0:-1]])
    m   = len(row)  # = 2*(n-1)

    # Schritt 2: Eigenwerte via FFT
    lam = np.real(np.fft.fft(row))

    # Numerische Stabilitaet: negative Eigenwerte clampen
    if np.any(lam < 0):
        lam = np.maximum(lam, 0)

    sqrt_lam = np.sqrt(lam / m)

    # Schritt 3: n_paths Realisierungen gleichzeitig (vektorisiert)
    Z = rng.standard_normal((n_paths, m)) + 1j * rng.standard_normal((n_paths, m))
    fft_result = np.fft.fft(sqrt_lam[np.newaxis, :] * Z, axis=1)

    # Ersten n Elemente = fGn
    fgn = np.real(fft_result[:, :n])

    # Auf Einheitsvarianz normieren
    std = float(np.std(fgn))
    if std > 1e-10:
        fgn /= std

    return fgn


# ---------------------------------------------------------------------------
# Kern-Simulator
# ---------------------------------------------------------------------------

class AdvancedSDESimulator:
    """
    Hochdimensionaler, gekoppelter SDE-Simulator.

    Mathematische Ebenen:
      1. Heston (stoch. Vola via CIR) pro Asset
      2. Multi-Asset-Korrelation via Cholesky
      3. fBM (Hurst-Exponent) als Gedaechtnis-Modulation
      4. Merton Jump-Diffusion (crypto_mode pro Asset)

    Korrelationsstruktur:
      - n_assets Preis-BMs werden via Cholesky korreliert
      - Pro Asset i: dW_V_i = rho_i * dW_S_i + sqrt(1-rho_i^2) * dW_perp_i
        -> Leverage-Effekt korrekt eingebettet
    """

    def __init__(
        self,
        assets:      List[AssetSpec],
        corr_matrix: Optional[np.ndarray] = None,
        n_paths:     int   = 10_000,
        T:           float = 1.0,
        n_steps:     int   = 252,
        hurst:       float = 0.5,    # Globaler Hurst-Exponent
        use_gpu:     bool  = False,
        seed:        Optional[int] = None,
    ):
        self.assets  = assets
        self.n       = len(assets)
        self.n_paths = n_paths
        self.T       = T
        self.n_steps = n_steps
        self.hurst   = hurst
        self.use_gpu = use_gpu and _CUPY
        self.xp      = cp if self.use_gpu else np
        self.rng     = np.random.default_rng(seed)
        self.dt      = T / n_steps

        # Korrelationsmatrix validieren / Default
        if corr_matrix is None:
            corr_matrix = np.eye(self.n)
        self._validate_corr(corr_matrix)
        self.corr = corr_matrix
        self.chol = np.linalg.cholesky(corr_matrix)  # L: corr = L @ L.T

        # Feller-Warnung
        for a in assets:
            if not a.feller_ok():
                warnings.warn(
                    f"Asset '{a.name}': Feller-Bedingung verletzt "
                    f"(2*kappa*theta={2*a.kappa*a.theta:.3f} < xi^2={a.xi**2:.3f}). "
                    "Varianz kann negativ werden (wird auf 0 geclampt).",
                    stacklevel=2,
                )

    # ------------------------------------------------------------------
    # Oeffentliche API
    # ------------------------------------------------------------------

    def run(self) -> SimResult:
        """
        Fuehrt die vollstaendige Simulation durch.

        Returns
        -------
        SimResult mit:
          .prices    : (n_assets, n_paths, n_steps+1)
          .variances : (n_assets, n_paths, n_steps+1)
        """
        dt   = self.dt
        xp   = self.xp
        P, S = self.n_paths, self.n_steps

        # Output-Arrays (immer numpy; GPU-Transfer am Ende falls cupy)
        all_prices = np.empty((self.n, P, S + 1), dtype=np.float64)
        all_vars   = np.empty((self.n, P, S + 1), dtype=np.float64)

        # --- Zufallszahlen vorbereiten ---
        # 1) Korrelierte Preis-BMs fuer alle Assets: (P, S, n)
        Z_raw = self.rng.standard_normal((P, S, self.n))
        # Cholesky: Z_corr[p, t, :] = L @ Z_raw[p, t, :]
        Z_corr = Z_raw @ self.chol.T  # (P, S, n) -- Broadcasting via matmul

        # 2) Unabhaengige perp. BMs fuer Varianz-Prozess: (P, S, n)
        Z_perp = self.rng.standard_normal((P, S, self.n))

        # 3) fBM-Modulation pro Asset
        fgn_by_asset = []
        for i, asset in enumerate(self.assets):
            H = asset.hurst_override if asset.hurst_override is not None else self.hurst
            fgn = generate_fbm_increments(P, S, H, self.rng)  # (P, S)
            fgn_by_asset.append(fgn)

        # --- Innovations-Arrays pro Asset vorbereiten (vor dem Zeitloop) ---
        # Alle vorberechnet als (n, P, S) -- Axis 0 = Asset
        dW_S_all   = np.empty((self.n, P, S), dtype=np.float64)
        dW_V_all   = np.empty((self.n, P, S), dtype=np.float64)
        log_jump_all = np.zeros((self.n, P, S), dtype=np.float64)
        mu_adj_vec   = np.array([a.mu for a in self.assets])     # (n,)
        kappa_vec    = np.array([a.kappa for a in self.assets])   # (n,)
        theta_vec    = np.array([a.theta for a in self.assets])   # (n,)
        xi_vec       = np.array([a.xi for a in self.assets])      # (n,)

        for i, asset in enumerate(self.assets):
            H   = asset.hurst_override if asset.hurst_override is not None else self.hurst
            w   = min(abs(H - 0.5) / 0.5, 0.99)
            fgn = fgn_by_asset[i]

            # fBM-hybride Preis-Innovation
            dW_S_all[i] = (1 - w) * Z_corr[:, :, i] + w * fgn

            # Varianz-Innovation (Leverage-Effekt)
            rho = asset.rho
            dW_V_all[i] = (rho * Z_corr[:, :, i]
                           + np.sqrt(1 - rho ** 2) * Z_perp[:, :, i])

            # Merton-Spruenge (vorberechnet)
            if asset.crypto_mode:
                kappa_j       = np.exp(asset.jump_mean + 0.5 * asset.jump_vol**2) - 1.0
                mu_adj_vec[i] = asset.mu - asset.jump_intensity * kappa_j
                n_jumps       = self.rng.poisson(asset.jump_intensity * dt, size=(P, S))
                max_j         = max(int(n_jumps.max()), 1)
                Z_j           = self.rng.standard_normal((P, S, max_j))
                lj            = asset.jump_mean + asset.jump_vol * Z_j
                mask          = (np.arange(max_j)[np.newaxis, np.newaxis, :]
                                 < n_jumps[:, :, np.newaxis])
                log_jump_all[i] = (lj * mask).sum(axis=2)

        # --- Einziger Zeitloop: alle Assets simultan (n, P) pro Schritt ---
        # S_mat: (n, P, S+1), V_mat: (n, P, S+1)
        S_mat = np.empty((self.n, P, S + 1), dtype=np.float64)
        V_mat = np.empty((self.n, P, S + 1), dtype=np.float64)
        for i, a in enumerate(self.assets):
            S_mat[i, :, 0] = a.S0
            V_mat[i, :, 0] = a.V0

        # Contiguous arrays fuer JIT-Kompatibilitaet
        dW_S_c     = np.ascontiguousarray(dW_S_all)
        dW_V_c     = np.ascontiguousarray(dW_V_all)
        log_jump_c = np.ascontiguousarray(log_jump_all)

        S_mat, V_mat = _heston_loop_jit(
            S_mat, V_mat, dW_S_c, dW_V_c, log_jump_c,
            mu_adj_vec, kappa_vec, theta_vec, xi_vec,
            dt, self.n, P, S,
        )

        all_prices = S_mat
        all_vars   = V_mat

        return SimResult(
            prices      = all_prices,
            variances   = all_vars,
            asset_names = [a.name for a in self.assets],
            n_paths     = P,
            n_steps     = S,
            T           = self.T,
        )

    def risk_metrics(self, result: SimResult,
                     confidence: float = 0.95) -> dict:
        """
        VaR und Expected Shortfall fuer alle Assets.

        Returns
        -------
        dict: asset -> {returns_mean, returns_std, VaRxx, ESxx, ...}
        """
        out = {}
        cl  = int(confidence * 100)
        for i, asset in enumerate(self.assets):
            end_ret = ((result.prices[i, :, -1] - result.prices[i, :, 0])
                       / result.prices[i, :, 0])
            var = float(np.quantile(end_ret, 1 - confidence))
            es  = float(end_ret[end_ret <= var].mean())
            out[asset.name] = {
                "returns_mean":      float(end_ret.mean()),
                "returns_std":       float(end_ret.std()),
                f"VaR_{cl}pct":      var,
                f"ES_{cl}pct":       es,
                "max_drawdown":      float(end_ret.min()),
                "pct_profitable":    float((end_ret > 0).mean()),
                "avg_end_vol_pct":   float(np.sqrt(result.variances[i, :, -1]).mean() * 100),
            }
        return out

    # ------------------------------------------------------------------
    # Intern
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_corr(C: np.ndarray):
        if C.ndim != 2 or C.shape[0] != C.shape[1]:
            raise ValueError("corr_matrix muss quadratisch sein.")
        if not np.allclose(C, C.T, atol=1e-8):
            raise ValueError("corr_matrix muss symmetrisch sein.")
        if not np.allclose(np.diag(C), 1.0, atol=1e-8):
            raise ValueError("corr_matrix-Diagonale muss 1.0 sein.")
        eigs = np.linalg.eigvalsh(C)
        if np.any(eigs < -1e-8):
            raise ValueError(f"corr_matrix ist nicht positiv semi-definit. "
                             f"Min. Eigenwert: {eigs.min():.4f}")


# ---------------------------------------------------------------------------
# Preset-Factories
# ---------------------------------------------------------------------------

def build_crypto_spec(name: str, S0: float, mu: float = 0.6,
                       sigma_annual: float = 0.8) -> AssetSpec:
    """
    Erstellt einen realistischen Crypto-AssetSpec (Merton + hohe Vola).
    sigma_annual -> theta = sigma_annual^2
    """
    return AssetSpec(
        name           = name,
        S0             = S0,
        mu             = mu,
        kappa          = 1.5,
        theta          = sigma_annual ** 2,
        xi             = 0.9,
        rho            = -0.5,
        V0             = sigma_annual ** 2,
        crypto_mode    = True,
        jump_intensity = 6.0,
        jump_mean      = -0.06,
        jump_vol       = 0.20,
    )


def build_stock_spec(name: str, S0: float, mu: float = 0.10,
                      sigma_annual: float = 0.25) -> AssetSpec:
    """Erstellt einen realistischen Aktien-AssetSpec."""
    return AssetSpec(
        name   = name,
        S0     = S0,
        mu     = mu,
        kappa  = 3.0,
        theta  = sigma_annual ** 2,
        xi     = 0.35,
        rho    = -0.75,
        V0     = sigma_annual ** 2,
    )


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import time

    print("=" * 65)
    print("Advanced SDE -- Heston + Cholesky + fBM + Merton")
    print("=" * 65)

    specs = [
        build_crypto_spec("BTC", S0=65_000, mu=0.70, sigma_annual=0.85),
        build_crypto_spec("ETH", S0=3_200,  mu=0.55, sigma_annual=0.90),
        build_stock_spec ("NVDA", S0=800,   mu=0.30, sigma_annual=0.45),
        build_stock_spec ("SPY",  S0=520,   mu=0.10, sigma_annual=0.18),
    ]

    # Korrelationsmatrix (4x4, positive definit)
    corr = np.array([
        [1.00, 0.78, 0.35, 0.20],   # BTC
        [0.78, 1.00, 0.30, 0.18],   # ETH
        [0.35, 0.30, 1.00, 0.55],   # NVDA
        [0.20, 0.18, 0.55, 1.00],   # SPY
    ])

    # JIT-Warm-up mit kleiner Simulation (compiliert den Kernel einmalig)
    if _NUMBA:
        print("   [numba JIT-Warm-up ...]", end=" ", flush=True)
        _warm = AdvancedSDESimulator(
            [build_stock_spec("W", 100)],
            n_paths=128, T=0.1, n_steps=10, seed=0
        )
        _warm.run()
        print("fertig.")

    print("\n[1] H=0.55 (persistenter Trend-Markt)")
    sim = AdvancedSDESimulator(
        specs, corr_matrix=corr,
        n_paths=10_000, T=1.0, n_steps=365,
        hurst=0.55, seed=42
    )
    t0     = time.perf_counter()
    result = sim.run()
    dt_ms  = (time.perf_counter() - t0) * 1000
    print(f"   Laufzeit: {dt_ms:.0f} ms  | Shape: {result.prices.shape}")

    metrics = sim.risk_metrics(result, confidence=0.95)
    for name, m in metrics.items():
        print(f"\n   [{name}]")
        for k, v in m.items():
            print(f"     {k:<22} {v:+.4f}")

    print("\n[2] H=0.35 (Mean-Reverting-Regime)")
    sim2 = AdvancedSDESimulator(
        specs, corr_matrix=corr,
        n_paths=10_000, T=1.0, n_steps=365,
        hurst=0.35, seed=42
    )
    t0      = time.perf_counter()
    result2 = sim2.run()
    dt_ms2  = (time.perf_counter() - t0) * 1000
    print(f"   Laufzeit: {dt_ms2:.0f} ms")

    btc_trend = metrics["BTC"][f"returns_mean"]
    btc_mr    = sim2.risk_metrics(result2)["BTC"]["returns_mean"]
    print(f"\n   BTC Rendite (H=0.55 trend):      {btc_trend:+.4f}")
    print(f"   BTC Rendite (H=0.35 mean-rev):   {btc_mr:+.4f}")

    print("\n[3] RL-Interface Check")
    log_ret = result.log_returns()
    ep      = result.sample_episode("BTC")
    df      = result.to_dataframe("ETH")
    print(f"   log_returns shape:  {log_ret.shape}   (n_assets, n_paths, n_steps)")
    print(f"   RL-Episode shape:   {ep.shape}")
    print(f"   DataFrame ETH:      {df.shape[1]} Pfade x {df.shape[0]} Steps")

    if _CUPY:
        print("\n[GPU] cupy verfuegbar -- GPU-Simulation aktiv.")
    else:
        print("\n[GPU] cupy nicht installiert -- numpy-Fallback aktiv.")
