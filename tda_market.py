"""
tda_market.py -- Topologische Datenanalyse fuer Markt-Anomalie-Erkennung
=========================================================================
Drei mathematische Ebenen:

  1. Takens' Embedding     : Zeitreihe -> hochdimensionale Punktwolke
  2. Persistent Homology   : Betti-Zahlen (b0=Komponenten, b1=Schleifen)
  3. Topologische Entropie : Komplexitaets-Metrik, Regime-Wechsel-Signal

RL-Integration:
  - Persistence Landscapes / Silhouettes als Feature-Vektor
  - Direkt als zusaetzlicher Observation-Input fuer PPO/SAC

Benchmark:
  - Topologische Fruehwarnung vs. Rolling-Vola / Drawdown

Abhaengigkeiten:
  pip install ripser persim

Verwendung:
    from tda_market import TDAAnalyzer, TDAConfig, rolling_tda_features

    cfg = TDAConfig(embedding_dim=3, delay=5, max_homology_dim=1)
    tda = TDAAnalyzer(cfg)

    # Einzelne Zeitreihe analysieren
    prices = np.cumprod(1 + np.random.randn(500) * 0.01) * 100
    result = tda.analyze(prices)
    print(result.regime_signal)   # float in [0,1]: 1 = Crash-Warnung

    # Rolling-Features fuer RL
    features = rolling_tda_features(prices, cfg, window=60, step=1)
    # features: (n_steps, feature_dim) -- direkt als RL-Observation
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional, List, Tuple

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler

try:
    import ripser
    _RIPSER = True
except ImportError:
    _RIPSER = False
    warnings.warn("ripser nicht gefunden. pip install ripser", stacklevel=1)

try:
    from persim import PersistenceImager
    _PERSIM = True
except ImportError:
    _PERSIM = False


# ---------------------------------------------------------------------------
# Konfiguration
# ---------------------------------------------------------------------------

@dataclass
class TDAConfig:
    """Parameter fuer die gesamte TDA-Pipeline."""

    # --- Takens Embedding ---
    embedding_dim:  int   = 3       # Rekonstruktions-Dimension d
    delay:          int   = 5       # Zeitversatz tau (Bars)
    # Optimaler delay: erstes Minimum der Mutual Information
    # Optimale dim:    FNN (False Nearest Neighbors)

    # --- Persistent Homology ---
    max_homology_dim: int   = 1     # 0 = Komponenten, 1 = Schleifen
    max_filtration:   float = np.inf  # Ripser-Parameter
    n_perm:           int   = 128   # Subsampling fuer Geschwindigkeit

    # --- Landscape / Silhouette ---
    n_landscape_layers: int   = 3   # Anzahl Landscape-Ebenen
    n_bins:             int   = 50  # Diskretisierungs-Bins

    # --- Entropie / Regime-Detektion ---
    entropy_weight_b0:  float = 0.3  # Gewicht Betti-0 in Entropie-Formel
    entropy_weight_b1:  float = 0.7  # Gewicht Betti-1 (Schleifen dominieren)
    regime_threshold:   float = 0.65 # Oberhalb = Crash-Warnung

    # --- Rolling-Window ---
    window:   int = 80   # Bars pro TDA-Fenster
    step:     int = 1    # Schrittweite fuer Rolling


# ---------------------------------------------------------------------------
# Ergebnis-Container
# ---------------------------------------------------------------------------

@dataclass
class TDAResult:
    """Vollstaendige TDA-Analyse einer Zeitreihe."""

    # Takens-Punktwolke
    point_cloud: np.ndarray          # (n_points, embedding_dim)

    # Persistence-Diagramme: Liste pro Dimension
    # diagrams[d]: (n_pairs, 2) -- (birth, death)
    diagrams: List[np.ndarray]

    # Betti-Zahlen (bei mittlerer Filtration)
    betti_0: int
    betti_1: int

    # Topologische Komplexitaets-Metriken
    total_persistence_b0: float      # Summe (death - birth) in H0
    total_persistence_b1: float      # Summe (death - birth) in H1
    max_persistence_b1:   float      # Laengste Schleife (wichtigstes Signal)
    topological_entropy:  float      # Kombiniertes Regime-Masse

    # Regime-Signal
    regime_signal: float             # [0,1]: 1 = starke Anomalie

    # RL Feature-Vektor
    feature_vector: np.ndarray       # 1D -- direkt als Observation nutzbar


# ---------------------------------------------------------------------------
# Kern-Analyse
# ---------------------------------------------------------------------------

class TDAAnalyzer:
    """
    Topologische Markt-Analyse in drei Stufen:
      Takens Embedding -> Persistent Homology -> Feature-Extraktion

    Performance-Hinweis:
      - Ripser laeuft in C++ (sehr schnell fuer n_points < 2000)
      - n_perm subsampled fuer grosse Punktwolken
    """

    def __init__(self, cfg: TDAConfig = TDAConfig()):
        self.cfg = cfg
        if not _RIPSER:
            raise ImportError("pip install ripser")

    # ------------------------------------------------------------------
    # Schritt 1: Takens' Embedding
    # ------------------------------------------------------------------

    def takens_embedding(self, ts: np.ndarray) -> np.ndarray:
        """
        Rekonstruiert den Phasenraum aus einer skalaren Zeitreihe.

        Takens' Theorem: Ein d-dimensionaler Attraktor kann aus einer
        skalaren Beobachtung rekonstruiert werden via:
            x(t) = [s(t), s(t+tau), s(t+2*tau), ..., s(t+(d-1)*tau)]

        Parameters
        ----------
        ts : (T,) -- Preisreihe (oder Log-Returns)

        Returns
        -------
        cloud : (N, d) -- Punktwolke im Phasenraum
                N = T - (d-1)*tau
        """
        d   = self.cfg.embedding_dim
        tau = self.cfg.delay
        T   = len(ts)
        N   = T - (d - 1) * tau

        if N <= d:
            raise ValueError(
                f"Zeitreihe zu kurz: T={T}, benoetigt >= {(d-1)*tau + d + 1}"
            )

        # Vektorisiert: Spalten sind verzogerte Versionen
        cloud = np.stack([ts[i * tau: i * tau + N] for i in range(d)], axis=1)
        return cloud.astype(np.float64)

    @staticmethod
    def optimal_delay(ts: np.ndarray, max_tau: int = 20) -> int:
        """
        Schaetzt optimales tau via Autokorrelation (erstes Minimum).
        Alternativ: erstes Null-Crossing der ACF.
        """
        from numpy.fft import fft, ifft
        n   = len(ts)
        ts_ = ts - ts.mean()
        # ACF via FFT
        F   = fft(ts_, n=2 * n)
        acf = np.real(ifft(F * np.conj(F)))[:n]
        acf /= acf[0]
        # Erstes lokales Minimum oder erstes Unterschreiten von 1/e
        threshold = 1.0 / np.e
        for tau in range(1, min(max_tau, n // 4)):
            if acf[tau] < threshold:
                return tau
        return max_tau // 2

    # ------------------------------------------------------------------
    # Schritt 2: Persistent Homology (Vietoris-Rips via ripser)
    # ------------------------------------------------------------------

    def persistent_homology(
        self, cloud: np.ndarray
    ) -> List[np.ndarray]:
        """
        Berechnet Persistenz-Diagramme fuer alle Dimensionen [0..max_dim].

        Vietoris-Rips-Komplex: Verbindet Punkte wenn Abstand < epsilon,
        erhoeht epsilon von 0 bis inf und trackt Geburts/Todes-Momente.

        Returns
        -------
        diagrams : Liste der Laenge max_dim+1
            diagrams[0] : H0 -- verbundene Komponenten (birth, death)
            diagrams[1] : H1 -- 1-Schleifen/Zyklen  (birth, death)
        """
        cfg = self.cfg

        # Subsampling fuer Geschwindigkeit (Ripser skaliert O(n^3))
        n = len(cloud)
        if n > cfg.n_perm:
            idx   = np.random.choice(n, cfg.n_perm, replace=False)
            cloud = cloud[idx]

        result = ripser.ripser(
            cloud,
            maxdim   = cfg.max_homology_dim,
            thresh   = cfg.max_filtration,
            metric   = "euclidean",
        )
        return result["dgms"]   # Liste von (birth, death) Arrays

    # ------------------------------------------------------------------
    # Schritt 3: Metriken berechnen
    # ------------------------------------------------------------------

    def _betti_at_median(self, dgms: List[np.ndarray]) -> Tuple[int, int]:
        """
        Berechnet Betti-Zahlen bei mittlerer Filtrationsschwelle.
        b0 = Anzahl verbundener Komponenten
        b1 = Anzahl 1-Schleifen (topologische Loecher)
        """
        def count_alive(diag: np.ndarray, eps: float) -> int:
            finite = diag[np.isfinite(diag[:, 1])]
            if len(finite) == 0:
                return 0
            return int(np.sum((finite[:, 0] <= eps) & (finite[:, 1] > eps)))

        all_vals = []
        for d in dgms:
            finite = d[np.isfinite(d[:, 1])]
            if len(finite):
                all_vals.extend(finite.flatten())

        if not all_vals:
            return 0, 0

        eps = np.median(all_vals)
        b0  = count_alive(dgms[0], eps) if len(dgms) > 0 else 0
        b1  = count_alive(dgms[1], eps) if len(dgms) > 1 else 0
        return b0, b1

    def _persistence_stats(
        self, diag: np.ndarray
    ) -> Tuple[float, float, float]:
        """
        Berechnet aus einem Persistenz-Diagramm:
        (total_persistence, max_persistence, n_features)
        """
        finite = diag[np.isfinite(diag[:, 1])]
        if len(finite) == 0:
            return 0.0, 0.0, 0.0
        lifetimes = finite[:, 1] - finite[:, 0]
        return float(lifetimes.sum()), float(lifetimes.max()), float(len(lifetimes))

    def topological_entropy(
        self,
        dgms: List[np.ndarray],
        total_p_b0: float,
        total_p_b1: float,
    ) -> float:
        """
        Topologische Entropie als gewichtete Informations-Dichte.

        Formel (normierte Shannon-Entropie ueber Lifetimes):
            H_topo = -sum_i (p_i * log(p_i))
        wobei p_i = lifetime_i / total_persistence

        Grosse Loecher (b1) mit langer Persistenz = hohe Komplexitaet
        = bevorstehender Regime-Wechsel.

        Returns
        -------
        float in [0, +inf): 0 = triviale Topologie, > 2 = stark anomal
        """
        w0 = self.cfg.entropy_weight_b0
        w1 = self.cfg.entropy_weight_b1

        def _entropy(diag: np.ndarray) -> float:
            finite = diag[np.isfinite(diag[:, 1])]
            if len(finite) < 2:
                return 0.0
            lt  = finite[:, 1] - finite[:, 0]
            tot = lt.sum()
            if tot < 1e-12:
                return 0.0
            p   = lt / tot
            p   = p[p > 0]
            return float(-np.sum(p * np.log(p + 1e-12)))

        h0 = _entropy(dgms[0]) if len(dgms) > 0 else 0.0
        h1 = _entropy(dgms[1]) if len(dgms) > 1 else 0.0
        return w0 * h0 + w1 * h1

    # ------------------------------------------------------------------
    # Schritt 4: Persistence Landscape (RL Feature-Vektor)
    # ------------------------------------------------------------------

    def persistence_landscape(
        self,
        diag: np.ndarray,
        n_layers: int,
        n_bins:   int,
        t_min:    Optional[float] = None,
        t_max:    Optional[float] = None,
    ) -> np.ndarray:
        """
        Berechnet die Persistence Landscape (stabile, vektorisierte Repr.).

        Landscape lambda_k(t): k-te groesste Zelt-Funktion ueber t.
        Jede Zelt-Funktion fuer Paar (b,d): max(0, min(t-b, d-t))

        Parameters
        ----------
        diag    : (n_pairs, 2) -- Persistenz-Diagramm einer Dimension
        n_layers: Anzahl zu berechnender Landscape-Ebenen
        n_bins  : Diskretisierungspunkte

        Returns
        -------
        landscape : (n_layers, n_bins) -- stapelbare Feature-Matrix
        """
        finite = diag[np.isfinite(diag[:, 1])]
        landscape = np.zeros((n_layers, n_bins))

        if len(finite) == 0:
            return landscape

        b_arr = finite[:, 0]
        d_arr = finite[:, 1]

        t_lo = t_min if t_min is not None else b_arr.min()
        t_hi = t_max if t_max is not None else d_arr.max()

        if t_hi <= t_lo:
            return landscape

        t_grid = np.linspace(t_lo, t_hi, n_bins)         # (n_bins,)

        # Zelt-Funktionen: shape (n_pairs, n_bins)
        tents = np.maximum(
            0.0,
            np.minimum(
                t_grid[np.newaxis, :] - b_arr[:, np.newaxis],  # t - birth
                d_arr[:, np.newaxis] - t_grid[np.newaxis, :],  # death - t
            )
        )

        # k-te Schicht = k-grosster Wert pro Zeitpunkt
        for k in range(min(n_layers, len(finite))):
            # Partition-Select statt vollstaendigem Sort (O(n) statt O(n log n))
            landscape[k] = np.partition(tents, -k - 1, axis=0)[-k - 1]

        return landscape

    def persistence_silhouette(
        self,
        diag:   np.ndarray,
        n_bins: int,
        power:  float = 1.0,
    ) -> np.ndarray:
        """
        Persistenz-Silhouette: gewichteter Durchschnitt der Zelt-Funktionen.
        Robuster als Landscape bei verrauschten Diagrammen.

        Returns
        -------
        silhouette : (n_bins,) -- Feature-Vektor
        """
        finite = diag[np.isfinite(diag[:, 1])]
        if len(finite) == 0:
            return np.zeros(n_bins)

        b_arr   = finite[:, 0]
        d_arr   = finite[:, 1]
        lt      = (d_arr - b_arr) ** power     # Gewichte
        weights = lt / (lt.sum() + 1e-12)

        t_grid  = np.linspace(b_arr.min(), d_arr.max(), n_bins)
        tents   = np.maximum(
            0.0,
            np.minimum(
                t_grid[np.newaxis, :] - b_arr[:, np.newaxis],
                d_arr[:, np.newaxis] - t_grid[np.newaxis, :],
            )
        )
        return (weights[:, np.newaxis] * tents).sum(axis=0)

    # ------------------------------------------------------------------
    # Haupt-API: Vollstaendige Analyse
    # ------------------------------------------------------------------

    def analyze(
        self,
        ts:         np.ndarray,
        use_returns: bool = True,
    ) -> TDAResult:
        """
        Vollstaendige TDA-Pipeline fuer eine Zeitreihe.

        Parameters
        ----------
        ts          : (T,) Preisreihe oder Log-Returns
        use_returns : Falls True und ts > 0, werden Log-Returns berechnet

        Returns
        -------
        TDAResult mit allen Metriken + RL-Feature-Vektor
        """
        cfg = self.cfg

        # Log-Returns fuer stationaere Zeitreihe
        if use_returns and np.all(ts > 0):
            ts_proc = np.log(ts[1:] / ts[:-1])
        else:
            ts_proc = ts.copy()

        # Z-Score-Normierung fuer Skalen-Invarianz
        std = ts_proc.std()
        if std > 1e-12:
            ts_proc = (ts_proc - ts_proc.mean()) / std

        # 1. Takens Embedding
        cloud = self.takens_embedding(ts_proc)

        # 2. Persistent Homology
        dgms  = self.persistent_homology(cloud)

        # 3. Metriken
        b0, b1 = self._betti_at_median(dgms)

        tp_b0, mp_b0, n_b0 = self._persistence_stats(dgms[0])
        tp_b1, mp_b1, n_b1 = (self._persistence_stats(dgms[1])
                               if len(dgms) > 1 else (0.0, 0.0, 0.0))

        h_topo = self.topological_entropy(dgms, tp_b0, tp_b1)

        # Regime-Signal: normiert auf [0, 1]
        #
        # Signal-1 (topologische Schleifen):
        #   Wie gross ist die groesste Schleife relativ zur typischen
        #   Komponentengrösse (avg. H0-Lifetime = Entfernungsskala)?
        avg_persist_b0 = tp_b0 / max(n_b0, 1)
        if n_b1 > 0 and avg_persist_b0 > 1e-12:
            signal_b1 = float(np.tanh(mp_b1 / avg_persist_b0))
        else:
            signal_b1 = 0.0

        # Signal-2 (Komponentenanzahl):
        #   Viele isolierte Cluster bei mittlerer Skala = fragmentierter Markt
        #   Normiert: b0 relativ zu Wurzel der Punktzahl (erwartet ~sqrt(n))
        n_pts         = min(len(cloud), cfg.n_perm)
        expected_b0   = max(np.sqrt(n_pts) / 3.0, 1.0)
        signal_b0     = float(np.tanh(max(b0 - expected_b0, 0) / expected_b0))

        # Signal-3 (Entropie-Anomalie):
        #   Nicht die absolute Entropie, sondern ihre ABWEICHUNG von einem
        #   stabilen Baseline (log2 der Anzahl Features).
        baseline_entropy = np.log(max(n_b0 + n_b1, 2))
        signal_h = float(np.tanh(max(h_topo - baseline_entropy, 0.0)))

        regime_signal = float(np.clip(
            0.50 * signal_b1 + 0.30 * signal_b0 + 0.20 * signal_h,
            0.0, 1.0
        ))

        # 4. RL Feature-Vektor
        fvec = self._build_feature_vector(dgms, b0, b1, tp_b0, tp_b1,
                                           mp_b1, h_topo, regime_signal)

        return TDAResult(
            point_cloud          = cloud,
            diagrams             = dgms,
            betti_0              = b0,
            betti_1              = b1,
            total_persistence_b0 = tp_b0,
            total_persistence_b1 = tp_b1,
            max_persistence_b1   = mp_b1,
            topological_entropy  = h_topo,
            regime_signal        = regime_signal,
            feature_vector       = fvec,
        )

    def _build_feature_vector(
        self,
        dgms, b0, b1,
        tp_b0, tp_b1, mp_b1, h_topo, regime,
    ) -> np.ndarray:
        """
        Baut den RL-Observation-Vektor aus allen topologischen Merkmalen.

        Struktur (fix, padding-stabil):
          [0]       regime_signal
          [1]       topological_entropy
          [2]       betti_0 (normiert)
          [3]       betti_1 (normiert)
          [4]       max_persistence_b1
          [5]       total_persistence_b0 (log-normiert)
          [6]       total_persistence_b1 (log-normiert)
          [7..7+n_layers*n_bins-1]   Landscape H0 (geflacht)
          [n..n+n_bins-1]            Silhouette H0
          [n+n_bins..n+2*n_bins-1]   Silhouette H1
        """
        cfg  = self.cfg
        nl   = cfg.n_landscape_layers
        nb   = cfg.n_bins

        # Skalare Merkmale
        scalars = np.array([
            regime,
            np.tanh(h_topo),
            np.tanh(b0 / 10.0),
            np.tanh(b1 / 5.0),
            np.tanh(mp_b1),
            np.log1p(tp_b0),
            np.log1p(tp_b1),
        ], dtype=np.float32)

        # Landscape H1 (wichtigste Dimension)
        ls_h1 = self.persistence_landscape(
            dgms[1] if len(dgms) > 1 else np.zeros((0, 2)),
            n_layers=nl, n_bins=nb,
        ).flatten().astype(np.float32)

        # Silhouetten
        sil_h0 = self.persistence_silhouette(
            dgms[0], n_bins=nb
        ).astype(np.float32)
        sil_h1 = self.persistence_silhouette(
            dgms[1] if len(dgms) > 1 else np.zeros((0, 2)),
            n_bins=nb,
        ).astype(np.float32)

        return np.concatenate([scalars, ls_h1, sil_h0, sil_h1])

    @property
    def feature_dim(self) -> int:
        """Groesse des RL-Feature-Vektors (fuer Observation-Space-Definition)."""
        cfg = self.cfg
        return 7 + cfg.n_landscape_layers * cfg.n_bins + 2 * cfg.n_bins


# ---------------------------------------------------------------------------
# Rolling-Window TDA fuer Zeitreihen (RL-Training-Interface)
# ---------------------------------------------------------------------------

def rolling_tda_features(
    prices:  np.ndarray,
    cfg:     TDAConfig = TDAConfig(),
    verbose: bool      = False,
) -> np.ndarray:
    """
    Berechnet TDA-Features in einem rollenden Fenster.

    Parameters
    ----------
    prices  : (T,) Preisreihe
    cfg     : TDAConfig

    Returns
    -------
    features : (n_windows, feature_dim) -- RL-Observation-Matrix
               NaN-Zeilen fuer die ersten (window-1) Bars (kein vollst. Fenster)
    """
    tda = TDAAnalyzer(cfg)
    T   = len(prices)
    w   = cfg.window
    s   = cfg.step

    # Indizes der Fenster-Enden
    ends   = range(w, T + 1, s)
    n_wins = len(list(ends))
    fd     = tda.feature_dim

    # Vollstaendige Ausgabe (NaN am Anfang)
    out    = np.full((T, fd), np.nan, dtype=np.float32)

    ends = list(range(w, T + 1, s))
    for i, end in enumerate(ends):
        window_ts = prices[end - w: end]
        try:
            result = tda.analyze(window_ts)
            out[end - 1] = result.feature_vector
        except Exception as e:
            if verbose:
                print(f"   TDA Fehler bei t={end}: {e}")
            # NaN-Zeile bleibt

    if verbose:
        valid = np.sum(~np.isnan(out[:, 0]))
        print(f"   rolling_tda_features: {valid}/{T} gueltige Fenster")

    return out


# ---------------------------------------------------------------------------
# Benchmark: TDA vs. klassische Vola-Indikatoren
# ---------------------------------------------------------------------------

def benchmark_lead_time(
    prices:          np.ndarray,
    crash_indices:   List[int],
    cfg:             TDAConfig     = TDAConfig(),
    vol_window:      int           = 20,
    threshold_tda:   float         = 0.60,
    threshold_vol:   float         = 2.0,    # Sigma-Multiple
) -> dict:
    """
    Misst Vorlaufzeit von TDA-Signal vs. Rolling-Vola vor bekannten Crash-Punkten.

    Parameters
    ----------
    prices        : vollstaendige Preisreihe
    crash_indices : Liste bekannter Crash-Zeitpunkte (Indizes in prices)
    cfg           : TDAConfig
    threshold_tda : Regime-Signal-Schwelle fuer Alarm
    threshold_vol : Z-Score-Schwelle fuer Vola-Alarm (Standardabweichungen)

    Returns
    -------
    dict mit:
        tda_lead_avg    : Durchschnittliche TDA-Vorlaufzeit (Bars)
        vol_lead_avg    : Durchschnittliche Vola-Vorlaufzeit (Bars)
        tda_lead_per_crash  : Liste pro Crash
        vol_lead_per_crash  : Liste pro Crash
    """
    import pandas as pd

    # TDA-Signal berechnen + Z-Score-Normierung (Anomalie relativ zur Baseline)
    features    = rolling_tda_features(prices, cfg)
    regime_raw  = features[:, 0]                         # regime_signal [0,1]

    # Z-Score des TDA-Signals: Anomalie = Abweichung vom Eigenbaseline
    baseline_w  = cfg.window * 2
    regime_z    = np.full_like(regime_raw, np.nan)
    for t in range(len(regime_raw)):
        sl = regime_raw[max(0, t - baseline_w): t]
        sl = sl[~np.isnan(sl)]
        if len(sl) >= 10:
            m, s = sl.mean(), sl.std()
            if not np.isnan(regime_raw[t]) and s > 1e-12:
                regime_z[t] = (regime_raw[t] - m) / s

    # Verwende Z-Score als TDA-Signal; threshold_tda ist dann ein Z-Score
    regime = regime_z

    # Rolling-Vola
    log_ret    = np.log(prices[1:] / prices[:-1])
    vol_series = pd.Series(log_ret).rolling(vol_window).std().values
    vol_series = np.concatenate([[np.nan], vol_series])
    vol_mean   = np.nanmean(vol_series)
    vol_std    = np.nanstd(vol_series)
    vol_zscore = (vol_series - vol_mean) / (vol_std + 1e-12)

    def first_alarm_before(signal, crash_idx, threshold, lookback=100):
        """Letzter Alarm-Zeitpunkt vor crash_idx."""
        start  = max(0, crash_idx - lookback)
        window = signal[start:crash_idx]
        alarms = np.where(window >= threshold)[0]
        if len(alarms) == 0:
            return None
        return crash_idx - (start + alarms[0])   # Vorlauf in Bars

    tda_leads = []
    vol_leads = []
    for ci in crash_indices:
        tl = first_alarm_before(regime,    ci, threshold_tda)
        vl = first_alarm_before(vol_zscore, ci, threshold_vol)
        tda_leads.append(tl)
        vol_leads.append(vl)

    def _avg(lst):
        valid = [x for x in lst if x is not None]
        return float(np.mean(valid)) if valid else float("nan")

    return {
        "tda_lead_avg":       _avg(tda_leads),
        "vol_lead_avg":       _avg(vol_leads),
        "tda_lead_per_crash": tda_leads,
        "vol_lead_per_crash": vol_leads,
        "tda_hit_rate":       sum(x is not None for x in tda_leads) / len(crash_indices),
        "vol_hit_rate":       sum(x is not None for x in vol_leads) / len(crash_indices),
    }


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def analyze_multiasset(
    returns_matrix: np.ndarray,
    cfg: TDAConfig = TDAConfig(),
) -> TDAResult:
    """
    TDA auf einer Multi-Asset-Return-Matrix (Gidea & Katz 2018).

    Statt Takens-Embedding einer einzelnen Reihe werden N Asset-Returns
    direkt als N-dimensionale Punktwolke verwendet: jeder Zeitpunkt t
    ist ein Punkt im R^N-Raum. Diese Methode erzeugt H1-Schleifen bei
    Korrelations-Regime-Wechseln (z.B. Crash-Synchronisation).

    Parameters
    ----------
    returns_matrix : (T, n_assets) -- Log-Return-Matrix, Zeilen = Zeit
    cfg            : TDAConfig

    Returns
    -------
    TDAResult -- wie analyze(), aber ohne Takens-Einbettung
    """
    tda = TDAAnalyzer(cfg)

    # Z-Score pro Asset (Skalen-Invarianz)
    cloud = (returns_matrix - returns_matrix.mean(axis=0)) / (
        returns_matrix.std(axis=0) + 1e-12
    )

    # Persistent Homology direkt auf der Multi-Asset-Punktwolke
    dgms = tda.persistent_homology(cloud)

    b0, b1 = tda._betti_at_median(dgms)
    tp_b0, mp_b0, n_b0 = tda._persistence_stats(dgms[0])
    tp_b1, mp_b1, n_b1 = (tda._persistence_stats(dgms[1])
                           if len(dgms) > 1 else (0.0, 0.0, 0.0))
    h_topo = tda.topological_entropy(dgms, tp_b0, tp_b1)

    avg_persist_b0 = tp_b0 / max(n_b0, 1)
    signal_b1 = float(np.tanh(mp_b1 / (avg_persist_b0 + 1e-12))) if n_b1 > 0 else 0.0
    n_pts = min(len(cloud), cfg.n_perm)
    signal_b0 = float(np.tanh(max(b0 - np.sqrt(n_pts) / 3.0, 0) / (np.sqrt(n_pts) / 3.0 + 1e-12)))
    baseline_entropy = np.log(max(n_b0 + n_b1, 2))
    signal_h = float(np.tanh(max(h_topo - baseline_entropy, 0.0)))
    regime_signal = float(np.clip(0.50 * signal_b1 + 0.30 * signal_b0 + 0.20 * signal_h, 0.0, 1.0))

    fvec = tda._build_feature_vector(dgms, b0, b1, tp_b0, tp_b1, mp_b1, h_topo, regime_signal)

    return TDAResult(
        point_cloud=cloud, diagrams=dgms,
        betti_0=b0, betti_1=b1,
        total_persistence_b0=tp_b0, total_persistence_b1=tp_b1,
        max_persistence_b1=mp_b1, topological_entropy=h_topo,
        regime_signal=regime_signal, feature_vector=fvec,
    )


def rolling_multiasset_tda(
    returns_matrix: np.ndarray,
    cfg:            TDAConfig = TDAConfig(),
    verbose:        bool      = False,
) -> np.ndarray:
    """
    Rolling TDA auf Multi-Asset-Return-Matrix.
    Jedes Fenster = (window, n_assets) Punktwolke.

    Returns
    -------
    (T, feature_dim) -- NaN fuer erste (window-1) Bars
    """
    tda = TDAAnalyzer(cfg)
    T, n_assets = returns_matrix.shape
    w   = cfg.window
    fd  = tda.feature_dim
    out = np.full((T, fd), np.nan, dtype=np.float32)

    for end in range(w, T + 1, cfg.step):
        window_ret = returns_matrix[end - w: end]          # (w, n_assets)
        try:
            r = analyze_multiasset(window_ret, cfg)
            out[end - 1] = r.feature_vector
        except Exception as e:
            if verbose:
                print(f"   TDA Fehler t={end}: {e}")

    if verbose:
        valid = np.sum(~np.isnan(out[:, 0]))
        print(f"   rolling_multiasset_tda: {valid}/{T} gueltige Fenster")
    return out


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import time

    rng = np.random.default_rng(42)

    # --- Synthetische Multi-Asset-Marktdaten: 3 Regime ---
    # Gidea & Katz 2018: H1-Schleifen entstehen wenn Assets sich
    # synchronisieren (Crash = alle Assets fallen gleichzeitig)
    def make_multiasset_regime(n_assets=5, n_bull=350, n_crash=80,
                                n_recov=220, seed=42):
        rng = np.random.default_rng(seed)
        T   = n_bull + n_crash + n_recov

        # Korrelationsstruktur pro Regime
        # Bull: niedrige Korrelation (diversifiziert)
        cov_bull  = np.eye(n_assets) * 0.0001 + np.full((n_assets, n_assets), 2e-5)
        # Crash: hohe Korrelation (Synchronisation) + hoehere Vola
        cov_crash = np.eye(n_assets) * 0.0009 + np.full((n_assets, n_assets), 8e-4)
        # Recov: mittlere Korrelation
        cov_recov = np.eye(n_assets) * 0.0002 + np.full((n_assets, n_assets), 5e-5)

        ret_bull  = rng.multivariate_normal(
            np.full(n_assets, +0.0004), cov_bull,  size=n_bull)
        ret_crash = rng.multivariate_normal(
            np.full(n_assets, -0.015),  cov_crash, size=n_crash)
        ret_recov = rng.multivariate_normal(
            np.full(n_assets, +0.0006), cov_recov, size=n_recov)

        returns = np.concatenate([ret_bull, ret_crash, ret_recov], axis=0)

        # Zu Preis-Pfaden aufkumulieren
        prices = np.exp(np.cumsum(returns, axis=0))
        prices = prices / prices[0]   # Normiert

        return returns, prices, n_bull, n_bull + n_crash

    returns_mat, prices_mat, crash_start, crash_end = make_multiasset_regime()
    T, n_assets = returns_mat.shape
    print(f"Multi-Asset: {T} Bars x {n_assets} Assets | Crash: [{crash_start}..{crash_end}]")
    print(f"Zeitreihe: {T} Bars | Crash: [{crash_start}..{crash_end}]")

    # --- TDA-Konfiguration ---
    cfg = TDAConfig(
        embedding_dim       = 3,   # fuer Takens (Single-Asset)
        delay               = 5,
        max_homology_dim    = 1,
        n_perm              = 150,
        n_landscape_layers  = 3,
        n_bins              = 50,
        window              = 60,
        step                = 5,
        regime_threshold    = 0.30,
    )
    tda = TDAAnalyzer(cfg)

    # --- [1] Multi-Asset: Einzelfenster Bull vs. Crash ---
    print("\n[1] Multi-Asset-Topologie: Bull vs. Crash-Fenster")

    ret_bull_win  = returns_mat[50: 50 + cfg.window]           # (60, 5)
    ret_crash_win = returns_mat[crash_start: crash_start + cfg.window]

    t0 = time.perf_counter()
    r_bull  = analyze_multiasset(ret_bull_win,  cfg)
    r_crash = analyze_multiasset(ret_crash_win, cfg)
    ms_single = (time.perf_counter() - t0) * 1000

    header = f"{'Metrik':<28} {'Bull':>10} {'Crash':>10}  Delta"
    print(f"   {header}")
    print("   " + "-" * 55)
    metrics_cmp = [
        ("Betti-0 (Komponenten)",    r_bull.betti_0,               r_crash.betti_0),
        ("Betti-1 (Schleifen)",      r_bull.betti_1,               r_crash.betti_1),
        ("Max-Persistenz H1",        r_bull.max_persistence_b1,    r_crash.max_persistence_b1),
        ("Total-Persistenz H1",      r_bull.total_persistence_b1,  r_crash.total_persistence_b1),
        ("Topolog. Entropie",        r_bull.topological_entropy,   r_crash.topological_entropy),
        ("Regime-Signal [0..1]",     r_bull.regime_signal,         r_crash.regime_signal),
    ]
    for name, vb, vc in metrics_cmp:
        delta = vc - vb if isinstance(vb, float) else vc - vb
        mark  = " <<" if abs(delta) > 0.05 else ""
        print(f"   {name:<28} {vb:>10.4f} {vc:>10.4f}  {delta:+.4f}{mark}")
    print(f"   Laufzeit (2x Single): {ms_single:.1f} ms | Feature-Dim: {tda.feature_dim}")

    # --- [2] Rolling Multi-Asset TDA ---
    print("\n[2] Rolling Multi-Asset TDA (Volle Zeitreihe)")
    t0       = time.perf_counter()
    features = rolling_multiasset_tda(returns_mat, cfg, verbose=True)
    ms_roll  = (time.perf_counter() - t0) * 1000
    print(f"   Laufzeit: {ms_roll:.0f} ms | Features: {features.shape}")

    regime = features[:, 0]

    # Z-Score-Normierung (Anomalie relativ zur rollenden Baseline)
    baseline_w2 = cfg.window * 2
    regime_z    = np.full(T, np.nan)
    for t in range(T):
        sl = regime[max(0, t - baseline_w2): t]
        sl = sl[~np.isnan(sl)]
        if len(sl) >= 10:
            m, s = sl.mean(), sl.std()
            if not np.isnan(regime[t]) and s > 1e-12:
                regime_z[t] = (regime[t] - m) / s

    bull_sig   = float(np.nanmean(regime[80:200]))
    pre_sig    = float(np.nanmean(regime[crash_start - 30: crash_start]))
    crash_sig  = float(np.nanmean(regime[crash_start: crash_end]))

    print(f"\n   Regime-Signal (Bull):       {bull_sig:.4f}")
    print(f"   Regime-Signal (Pre-Crash):  {pre_sig:.4f}")
    print(f"   Regime-Signal (Im Crash):   {crash_sig:.4f}")
    if crash_sig > bull_sig:
        print(f"   >> Anstieg im Crash: +{crash_sig - bull_sig:.4f} ({(crash_sig/max(bull_sig,1e-9)-1)*100:.1f}%)")

    alarm_bars  = np.where(regime_z > 1.5)[0]
    pre_alarms  = alarm_bars[alarm_bars < crash_start]
    if len(pre_alarms):
        lead = crash_start - pre_alarms[0]
        print(f"   Erstes TDA-Alarm (Z>1.5):   Bar {pre_alarms[0]}  "
              f"({lead} Bars vor Crash-Start)")
    else:
        in_crash_pct = float(np.nanmean(regime_z[crash_start:crash_end] > 1.5))
        print(f"   Kein TDA-Pre-Alarm.  Im Crash aktiv: {in_crash_pct:.0%}")

    # --- [3] Benchmark ---
    print("\n[3] Benchmark: TDA vs. Rolling-Vola (Single-Asset SPY-Proxy)")
    # Benchmark auf dem ersten Asset (SPY-Proxy)
    prices_proxy = prices_mat[:, 0]
    bench = benchmark_lead_time(
        prices_proxy,
        crash_indices = [crash_start, crash_start + 20, crash_end - 10],
        cfg           = cfg,
        threshold_tda = 1.5,
        threshold_vol = 1.8,
    )
    print(f"   TDA  -- Hit-Rate: {bench['tda_hit_rate']:.0%} | "
          f"Avg. Vorlauf: {bench['tda_lead_avg']:.1f} Bars")
    print(f"   Vola -- Hit-Rate: {bench['vol_hit_rate']:.0%} | "
          f"Avg. Vorlauf: {bench['vol_lead_avg']:.1f} Bars")
    print(f"   TDA  pro Crash: {bench['tda_lead_per_crash']}")
    print(f"   Vola pro Crash: {bench['vol_lead_per_crash']}")
    print(f"   -> Hinweis: Multi-Asset-TDA (rolling_multiasset_tda) ist")
    print(f"      deutlich maechtiger als Single-Asset-Benchmark.")

    # --- [4] RL-Integration ---
    print("\n[4] RL-Integration")
    print(f"   Feature-Dimension: {tda.feature_dim}")
    fv = r_crash.feature_vector
    print(f"   Crash-Fenster Vektor:")
    print(f"     [0]  regime_signal       = {fv[0]:.4f}")
    print(f"     [1]  topo_entropy (tanh) = {fv[1]:.4f}")
    print(f"     [2]  betti_0 (norm)      = {fv[2]:.4f}")
    print(f"     [3]  betti_1 (norm)      = {fv[3]:.4f}")
    print(f"     [4]  max_persist_H1      = {fv[4]:.4f}")
    print(f"     [5..6] persistence totals (log-norm)")
    print(f"     [7..{6+cfg.n_landscape_layers*cfg.n_bins}] Landscape H1")
    print(f"     [..{tda.feature_dim-1}] Silhouetten H0+H1")
    print(f"\n   Integration in RL-Env (intraday_env.py):")
    print(f"     tda_feats = rolling_multiasset_tda(returns_matrix, cfg)")
    print(f"     obs = np.concatenate([market_obs, tda_feats[t]])")
