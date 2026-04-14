#!/usr/bin/env python3
"""
regime_detector.py  --  Unsupervised Market Regime Detection via HMM
=====================================================================
Klassifiziert jeden Handelstag in eines von 4 Markt-Regimes:
  bull     -- Aufwaertstrend, niedrige Volatilitaet
  sideways -- Seitwaetrtsmarkt, moderate Volatilitaet
  bear     -- Abwaertstrend, erhoehte Volatilitaet
  crash    -- Akuter Crash, sehr hohe Volatilitaet

Methode: Gaussian Hidden Markov Model (hmmlearn) -- vollstaendig unsupervised.
Features (8 Dimensionen):
  1. SPY EMA50/EMA200 Verhaeltnis (Golden/Death-Cross)
  2. VIXY normiert (Angst-Level: VIXY / 20d-Mittel)
  3. VIXY 5d-Momentum
  4. SPY Drawdown vom 252d-Hoch
  5. SPY 21d-Return (Trend-Staerke)
  6. SPY 5d-Return  (Kurzfristiger Momentum)
  7. HYG/LQD Credit-Spread-Proxy  (optional)
  8. Market Breadth (% Ticker ueber 50d EMA, optional)

Labeling: Post-hoc -- nach HMM-Fit werden Zustaende basierend auf
  mittlerer SPY-Rendite + VIXY-Level als Bull/Bear/Sideways/Crash benannt.

Output: DataFrame mit taegl. Regime-Wahrscheinlichkeiten:
  prob_bull, prob_bear, prob_sideways, prob_crash, regime (dominant)
"""

import warnings
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

try:
    from hmmlearn.hmm import GaussianHMM
    _HMM_OK = True
except ImportError:
    _HMM_OK = False
    print("[regime] WARN: hmmlearn nicht installiert -> pip install hmmlearn")

try:
    from sklearn.preprocessing import StandardScaler
    _SKL_OK = True
except ImportError:
    _SKL_OK = False

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

REGIME_NAMES   = ["bull", "bear", "sideways", "crash", "risk_off"]
N_STATES       = 4
MIN_WARMUP_DAYS = 200   # EMA200 braucht 200 Tage

FEATURE_NAMES = [
    "spy_ema50_200_ratio",
    "vixy_norm",
    "vixy_5d_chg",
    "spy_drawdown",
    "spy_ret_21d",
    "spy_ret_5d",
    "hyg_lqd_ratio",
    "breadth",
    # Stufe 5: Cross-Asset Erweiterungen (optional)
    "dxy_proxy_5d",
    "gold_trend_5d",
    "btc_momentum_5d",
]


def _ema_series(prices: np.ndarray, period: int) -> np.ndarray:
    if len(prices) < period:
        return np.full(len(prices), np.nan)
    k = 2.0 / (period + 1.0)
    result = np.full(len(prices), np.nan)
    result[period - 1] = prices[:period].mean()
    for i in range(period, len(prices)):
        result[i] = prices[i] * k + result[i - 1] * (1.0 - k)
    return result


def _normalize_index(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Gibt normalisierten (ohne TZ, ohne Uhrzeit) Index zurueck."""
    idx = df.index
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


class RegimeDetector:
    """
    Gaussian HMM Regime-Detektor.
    Trainiert unsupervised auf Marktdaten, beschriftet Zustaende post-hoc.
    """

    def __init__(self, n_states: int = N_STATES, random_state: int = 42):
        self.n_states            = n_states
        self.random_state        = random_state
        self.model: Optional["GaussianHMM"] = None
        self.scaler: Optional["StandardScaler"] = None
        self.state_to_regime: dict[int, str] = {}
        self._is_fitted          = False
        self._use_cross_asset    = False   # Wird in _build_feature_matrix gesetzt

    # ── Feature-Berechnung ──────────────────────────────────────────────────

    def _build_feature_matrix(
        self,
        market_bars:  dict[str, pd.DataFrame],
        ticker_bars:  Optional[dict[str, pd.DataFrame]] = None,
    ) -> tuple[np.ndarray, pd.DatetimeIndex]:
        """
        Baut [n_days x 8] (oder [n_days x 11] mit Cross-Asset) Feature-Matrix.

        Optionale Extra-Features (Stufe 5) werden aktiviert wenn die Keys
        'EURUSD=X', 'GC=F' und 'BTC-USD' in market_bars (oder ticker_bars) enthalten sind.
        """
        spy_df  = market_bars.get("SPY")
        vixy_df = market_bars.get("VIXY")
        hyg_df  = market_bars.get("HYG")
        lqd_df  = market_bars.get("LQD")

        # Extra-Bars fuer Stufe-5-Features (aus market_bars oder ticker_bars)
        def _get_extra(key: str):
            df = market_bars.get(key)
            if df is None and ticker_bars:
                df = ticker_bars.get(key)
            return df

        eurusd_df = _get_extra("EURUSD=X")
        gc_df     = _get_extra("GC=F")
        btc_df    = _get_extra("BTC-USD")
        self._use_cross_asset = (eurusd_df is not None and
                                  gc_df     is not None and
                                  btc_df    is not None)

        if spy_df is None or spy_df.empty:
            raise ValueError("SPY-Bars erforderlich fuer Regime-Detektor.")

        spy_idx    = _normalize_index(spy_df)
        spy_closes = spy_df["close"].values.astype(float)
        n          = len(spy_closes)

        ema50  = _ema_series(spy_closes, 50)
        ema200 = _ema_series(spy_closes, 200)

        # VIXY auf SPY-Index ausrichten (Forward-Fill fehlende Tage)
        vixy_closes = np.full(n, np.nan)
        if vixy_df is not None and not vixy_df.empty:
            v_idx = _normalize_index(vixy_df)
            v_map = {ts: v for ts, v in zip(v_idx, vixy_df["close"].values.astype(float))}
            for i, ts in enumerate(spy_idx):
                vixy_closes[i] = v_map.get(ts, np.nan)
            last = np.nan
            for i in range(n):
                if not np.isnan(vixy_closes[i]):
                    last = vixy_closes[i]
                elif not np.isnan(last):
                    vixy_closes[i] = last

        # HYG und LQD auf SPY-Index ausrichten
        def _align_to_spy(df_src) -> np.ndarray:
            arr = np.full(n, np.nan)
            if df_src is not None and not df_src.empty:
                s_idx = _normalize_index(df_src)
                s_map = {ts: v for ts, v in zip(s_idx, df_src["close"].values.astype(float))}
                for i, ts in enumerate(spy_idx):
                    arr[i] = s_map.get(ts, np.nan)
            return arr

        hyg_closes = _align_to_spy(hyg_df)
        lqd_closes = _align_to_spy(lqd_df)

        # Stufe-5: Cross-Asset Arrays (nur wenn alle drei verfuegbar)
        eurusd_arr = _align_to_spy(eurusd_df) if self._use_cross_asset else None
        gc_arr     = _align_to_spy(gc_df)     if self._use_cross_asset else None
        btc_arr    = _align_to_spy(btc_df)    if self._use_cross_asset else None

        # Market Breadth vorberechnen
        breadth_by_date: dict = {}
        if ticker_bars:
            for sym, df in ticker_bars.items():
                if df is None or len(df) < 55:
                    continue
                c   = df["close"].values.astype(float)
                e50 = _ema_series(c, 50)
                t_idx = _normalize_index(df)
                for i, d in enumerate(t_idx):
                    if i < 49 or np.isnan(e50[i]):
                        continue
                    if d not in breadth_by_date:
                        breadth_by_date[d] = [0, 0]
                    breadth_by_date[d][1] += 1
                    if c[i] > e50[i]:
                        breadth_by_date[d][0] += 1
            breadth_by_date = {d: v[0] / max(v[1], 1) for d, v in breadth_by_date.items()}

        rows_idx  = []
        rows_data = []

        for i in range(n):
            if i < MIN_WARMUP_DAYS:
                continue

            ts = spy_idx[i]

            # 1. EMA Ratio
            e50v, e200v = ema50[i], ema200[i]
            ema_ratio = (e50v / e200v - 1.0) if (not np.isnan(e50v) and not np.isnan(e200v) and e200v > 0) else 0.0

            # 2 + 3. VIXY
            vx = vixy_closes[i]
            vx_ma20 = float(np.nanmean(vixy_closes[max(0, i - 19):i + 1]))
            vixy_norm = vx / vx_ma20 if (not np.isnan(vx) and vx_ma20 > 0) else 1.0
            vixy_5d = 0.0
            if i >= 5 and not np.isnan(vixy_closes[i - 5]) and vixy_closes[i - 5] > 0:
                vixy_5d = vx / vixy_closes[i - 5] - 1.0 if not np.isnan(vx) else 0.0

            # 4. SPY Drawdown
            hi252   = float(spy_closes[max(0, i - 251):i + 1].max())
            spy_dd  = spy_closes[i] / hi252 - 1.0 if hi252 > 0 else 0.0

            # 5 + 6. SPY Returns
            spy_r21 = spy_closes[i] / spy_closes[i - 21] - 1.0 if i >= 21 else 0.0
            spy_r5  = spy_closes[i] / spy_closes[i - 5]  - 1.0 if i >= 5  else 0.0

            # 7. Credit Spread (HYG/LQD)
            h, l = hyg_closes[i], lqd_closes[i]
            hyg_lqd = h / l - 1.0 if (not np.isnan(h) and not np.isnan(l) and l > 0) else 0.0

            # 8. Breadth
            breadth = float(breadth_by_date.get(ts, 0.5))

            # 9-11. Cross-Asset Erweiterungen (Stufe 5) -- nur wenn Daten vorhanden
            if self._use_cross_asset:
                # 9. DXY-Proxy: 5d-Change von 1/EURUSD
                if i >= 5:
                    eu_now  = eurusd_arr[i]
                    eu_prev = eurusd_arr[i - 5]
                    if (not np.isnan(eu_now) and not np.isnan(eu_prev)
                            and eu_now > 0 and eu_prev > 0):
                        dxy_proxy_5d = (1.0 / eu_now) / (1.0 / eu_prev) - 1.0
                    else:
                        dxy_proxy_5d = 0.0
                else:
                    dxy_proxy_5d = 0.0

                # 10. Gold 5d-Return
                if i >= 5:
                    g_now  = gc_arr[i]
                    g_prev = gc_arr[i - 5]
                    gold_trend_5d = (g_now / g_prev - 1.0
                                     if (not np.isnan(g_now) and not np.isnan(g_prev)
                                         and g_prev > 0)
                                     else 0.0)
                else:
                    gold_trend_5d = 0.0

                # 11. BTC 5d-Momentum
                if i >= 5:
                    b_now  = btc_arr[i]
                    b_prev = btc_arr[i - 5]
                    btc_momentum_5d = (b_now / b_prev - 1.0
                                       if (not np.isnan(b_now) and not np.isnan(b_prev)
                                           and b_prev > 0)
                                       else 0.0)
                else:
                    btc_momentum_5d = 0.0

                rows_idx.append(ts)
                rows_data.append([ema_ratio, vixy_norm, vixy_5d, spy_dd,
                                   spy_r21, spy_r5, hyg_lqd, breadth,
                                   dxy_proxy_5d, gold_trend_5d, btc_momentum_5d])
            else:
                rows_idx.append(ts)
                rows_data.append([ema_ratio, vixy_norm, vixy_5d, spy_dd,
                                   spy_r21, spy_r5, hyg_lqd, breadth])

        if not rows_data:
            raise ValueError(
                f"Zu wenig Daten fuer Regime-Detektor "
                f"(mind. {MIN_WARMUP_DAYS} Handelstage noetig)."
            )

        X = np.array(rows_data, dtype=float)
        # NaN durch Spaltenmittel ersetzen
        for j in range(X.shape[1]):
            mask = np.isnan(X[:, j])
            if mask.any():
                X[mask, j] = float(np.nanmean(X[:, j]))

        return X, pd.DatetimeIndex(rows_idx)

    # ── Fit ─────────────────────────────────────────────────────────────────

    def fit(
        self,
        market_bars: dict[str, pd.DataFrame],
        ticker_bars: Optional[dict[str, pd.DataFrame]] = None,
        verbose:     bool = True,
    ) -> "RegimeDetector":
        """Trainiert HMM auf historischen Marktdaten."""
        if not _HMM_OK:
            raise ImportError("hmmlearn erforderlich: pip install hmmlearn")
        if not _SKL_OK:
            raise ImportError("scikit-learn erforderlich: pip install scikit-learn")

        X, date_idx = self._build_feature_matrix(market_bars, ticker_bars)

        self.scaler = StandardScaler()
        X_sc = self.scaler.fit_transform(X)

        # Mehrfacher Restart -> bestes Log-Likelihood
        best_model, best_score = None, -np.inf
        for seed in range(8):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                hmm = GaussianHMM(
                    n_components=self.n_states,
                    covariance_type="diag",
                    n_iter=200,
                    tol=1e-3,
                    random_state=self.random_state + seed,
                    verbose=False,
                )
                try:
                    hmm.fit(X_sc)
                    sc = hmm.score(X_sc)
                    if sc > best_score:
                        best_score, best_model = sc, hmm
                except Exception:
                    pass

        if best_model is None:
            raise RuntimeError("HMM-Training fehlgeschlagen.")

        self.model = best_model
        hidden = self.model.predict(X_sc)
        self._label_states(X, hidden)
        self._is_fitted = True

        if verbose:
            print(f"\n  [Regime] HMM trainiert: {self.n_states} Zustaende, "
                  f"{len(X)} Tage, Score={best_score:.1f}")
            counts = {}
            for s in hidden:
                counts[s] = counts.get(s, 0) + 1
            for s, name in sorted(self.state_to_regime.items()):
                pct = counts.get(s, 0) / len(hidden)
                print(f"  [Regime]   State {s} -> {name:<10}  "
                      f"({counts.get(s, 0)} Tage, {pct:.1%})")

        return self

    def _label_states(self, X: np.ndarray, hidden: np.ndarray) -> None:
        """
        Post-hoc State-Labeling.
        Score = mean(spy_ret_21d) - (mean(vixy_norm) - 1)
        Hoechster Score = Bull, Niedrigster = Crash.
        Mittlere zwei: niedrigeres VIXY = Sideways, hoeheres = Bear.
        """
        stats: dict[int, dict] = {}
        for s in range(self.n_states):
            m = hidden == s
            stats[s] = {
                "spy_ret":  float(X[m, 4].mean()) if m.sum() > 0 else 0.0,
                "vixy":     float(X[m, 1].mean()) if m.sum() > 0 else 1.0,
                "spy_dd":   float(X[m, 3].mean()) if m.sum() > 0 else 0.0,
            }

        scores  = {s: v["spy_ret"] - (v["vixy"] - 1.0) for s, v in stats.items()}
        ranked  = sorted(scores.keys(), key=lambda s: scores[s], reverse=True)

        self.state_to_regime = {}
        self.state_to_regime[ranked[0]]  = "bull"
        self.state_to_regime[ranked[-1]] = "crash"

        mid = ranked[1:-1]
        if len(mid) == 0:
            pass
        elif len(mid) == 1:
            self.state_to_regime[mid[0]] = "sideways"
        else:
            by_vixy = sorted(mid, key=lambda s: stats[s]["vixy"])
            self.state_to_regime[by_vixy[0]]  = "sideways"
            self.state_to_regime[by_vixy[-1]] = "bear"
            for extra in by_vixy[1:-1]:
                self.state_to_regime[extra] = "bear"  # Mehrere mittlere -> alle Bear

    # ── Predict ─────────────────────────────────────────────────────────────

    def predict(
        self,
        market_bars: dict[str, pd.DataFrame],
        ticker_bars: Optional[dict[str, pd.DataFrame]] = None,
    ) -> pd.DataFrame:
        """
        Berechnet taegl. Regime-Wahrscheinlichkeiten (Posterior HMM).

        Returns:
            DataFrame(index=date, columns=[prob_bull, prob_bear,
                                            prob_sideways, prob_crash, regime])
        """
        if not self._is_fitted:
            raise RuntimeError("RegimeDetector muss zuerst gefittet werden (.fit()).")

        X, date_idx = self._build_feature_matrix(market_bars, ticker_bars)
        X_sc = self.scaler.transform(X)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, posteriors = self.model.score_samples(X_sc)   # [n x n_states]

        n = len(date_idx)
        prob_bull     = np.zeros(n)
        prob_bear     = np.zeros(n)
        prob_sideways = np.zeros(n)
        prob_crash    = np.zeros(n)

        regime_probs = {
            "bull":     prob_bull,
            "bear":     prob_bear,
            "sideways": prob_sideways,
            "crash":    prob_crash,
        }

        for state_idx in range(self.n_states):
            name = self.state_to_regime.get(state_idx, "sideways")
            regime_probs[name] += posteriors[:, state_idx]

        df = pd.DataFrame({
            "prob_bull":     prob_bull,
            "prob_bear":     prob_bear,
            "prob_sideways": prob_sideways,
            "prob_crash":    prob_crash,
        }, index=date_idx)

        cols = ["prob_bull", "prob_bear", "prob_sideways", "prob_crash"]
        df["regime"] = df[cols].idxmax(axis=1).str.replace("prob_", "")

        # ── Risk-Off Post-Processing (Stufe 5) ───────────────────────────────
        # Extrahiere Rohwerte aus Feature-Matrix fuer Risk-Off-Bedingungen
        # Spalten-Indizes: spy_r5=5, vixy_norm=1
        spy_r5_arr    = X[:, 5]   # SPY 5d Return
        vixy_norm_arr = X[:, 1]   # VIXY normiert

        # Gold / DXY / BTC nur wenn Cross-Asset-Modus aktiv
        if self._use_cross_asset and X.shape[1] >= 11:
            gold_5d_arr = X[:, 9]    # gold_trend_5d
            dxy_5d_arr  = X[:, 8]    # dxy_proxy_5d
            btc_5d_arr  = X[:, 10]   # btc_momentum_5d
        else:
            gold_5d_arr = np.zeros(len(X))
            dxy_5d_arr  = np.zeros(len(X))
            btc_5d_arr  = np.zeros(len(X))

        # Risk-Off: Gold steigt, Dollar steigt, Aktien fallen, Crypto faellt
        risk_off_mask = (
            (gold_5d_arr > 0.015) &   # Gold +1.5%
            (dxy_5d_arr  > 0.005) &   # DXY  +0.5%
            (spy_r5_arr  < -0.015) &  # SPY  -1.5%
            (btc_5d_arr  < -0.02)     # BTC  -2.0%
        )

        # prob_risk_off: kontinuierlicher Score [0,1]
        prob_risk_off = np.clip(
            (gold_5d_arr / 0.03 + dxy_5d_arr / 0.01
             - spy_r5_arr / 0.03 - btc_5d_arr / 0.04) / 4.0,
            0.0, 1.0
        )

        df["risk_off"]      = risk_off_mask
        df["prob_risk_off"] = prob_risk_off

        # Regime-Label auf "risk_off" ueberschreiben wenn Bedingung erfuellt
        df.loc[risk_off_mask, "regime"] = "risk_off"

        return df

    # ── Persistenz ──────────────────────────────────────────────────────────

    def save(self, path: str = "models/regime_detector.pkl") -> None:
        p = Path(path)
        p.parent.mkdir(exist_ok=True)
        with open(p, "wb") as f:
            pickle.dump({
                "model":             self.model,
                "scaler":            self.scaler,
                "state_to_regime":   self.state_to_regime,
                "n_states":          self.n_states,
                "_is_fitted":        self._is_fitted,
                "_use_cross_asset":  self._use_cross_asset,
            }, f)

    def load(self, path: str = "models/regime_detector.pkl") -> bool:
        p = Path(path)
        if not p.exists():
            return False
        with open(p, "rb") as f:
            state = pickle.load(f)
        for k, v in state.items():
            setattr(self, k, v)
        return True


# ── Stufe 5: CrossAssetRegimeDetector ────────────────────────────────────────

class CrossAssetRegimeDetector(RegimeDetector):
    """
    Erweiterter Regime-Detektor mit Cross-Asset-Features (Stufe 5).

    Erbt von RegimeDetector und erweitert _build_feature_matrix um:
      - DXY-Proxy    (1/EURUSD 5d-Change)
      - Gold-Trend   (GC=F 5d-Return)
      - BTC-Momentum (BTC-USD 5d-Return)

    Vollstaendig rueckwaerts-kompatibel: Wenn EURUSD=X / GC=F / BTC-USD
    nicht in den uebergebenen Bars vorhanden sind, faellt der Detektor
    automatisch auf den Standard-8-Feature-Modus zurueck.

    Auch das Risk-Off-Postprocessing in predict() ist immer aktiv
    (verwendet Null-Arrays wenn Cross-Asset-Daten fehlen).
    """

    def __init__(self, n_states: int = N_STATES, random_state: int = 42):
        super().__init__(n_states=n_states, random_state=random_state)

    def save(self, path: str = "models/cross_asset_regime_detector.pkl") -> None:
        """Speichert Modell (nutzt Standard-Methode mit anderem Default-Pfad)."""
        super().save(path=path)

    def load(self, path: str = "models/cross_asset_regime_detector.pkl") -> bool:
        """Laedt Modell (nutzt Standard-Methode mit anderem Default-Pfad)."""
        return super().load(path=path)
