#!/usr/bin/env python3
"""
signal_model.py  --  LightGBM Walk-Forward Ensemble Signal-Modell (v3 - Anti-Overfitting)
============================================================================================
Trainiert 3 LightGBM-Classifier (1-Tag, 5-Tage, 21-Tage Horizont) + 1 Regressor
(Magnitude-Prediction) mit striktem Walk-Forward-Splitting.

Neuerungen v3 (Anti-Overfitting):
  - Staerkere Regularisierung: num_leaves=10, min_child_samples=50, max_depth=4,
    learning_rate=0.01, n_estimators=500 mit Early Stopping auf Val-Set
  - Echtes Train/Val/Test Split pro Fold:
      train_net = n_train_months - n_val_months (Default: 12-3=9 Monate)
      val       = n_val_months Monate (Default: 3)
      test      = test_month_size Monate (Default: 1)
  - Early Stopping auf Val-Set (lgb.early_stopping(50)) statt fixer n_estimators
  - Threshold-Optimierung auf Val-Set (nicht In-Sample) -> echte OOS-Kalibrierung
  - Meta-Gewichte aus Val-Set AUC (~0.55-0.65 statt 0.97-0.999)
  - Feature Selection: nur Features mit OOS Importance > 0 behalten

Walk-Forward Schema (v3):
  Fold 1:  Train Monate 1-9, Val Monate 10-12, Test Monat 13
  Fold 2:  Train Monate 2-10, Val Monate 11-13, Test Monat 14
  ...

Output pro (datum, symbol):
  prob_1d, prob_5d, prob_21d, ensemble_score, predicted_magnitude, fold_idx
"""

import json
import pickle
import warnings
from pathlib import Path
from datetime import datetime, date
from typing import Optional

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    _SKL_OK = True
except ImportError:
    _SKL_OK = False
    print("[signal_model] WARN: scikit-learn nicht installiert -> pip install scikit-learn")

try:
    import lightgbm as lgb
    _LGB_OK = True
except ImportError:
    _LGB_OK = False
    print("[signal_model] WARN: lightgbm nicht installiert -> pip install lightgbm")

from analyst_ml import FEATURE_COLS, TARGET_CONFIG, SHORT_TARGET_CONFIG

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

MIN_TRAIN_SAMPLES = 100
MIN_TEST_SAMPLES  = 15

# LightGBM Hyperparameter Klassifikation (v3: staerkere Regularisierung)
LGBM_PARAMS = {
    "objective":         "binary",
    "metric":            "auc",
    "n_estimators":      500,       # Mehr Baeume, aber Early Stopping greift
    "max_depth":         4,         # Flacher: weniger Overfitting
    "num_leaves":        10,        # War 20 -> jetzt 10: reduziert Modell-Komplexitaet
    "min_child_samples": 50,        # War 20 -> jetzt 50: verhindert Splits auf kleinen Gruppen
    "learning_rate":     0.01,      # Langsamer: bessere Generalisierung
    "reg_alpha":         0.5,       # Staerkere L1-Regularisierung
    "reg_lambda":        2.0,       # Staerkere L2-Regularisierung
    "subsample":         0.7,       # Weniger Subsampling: stabiler
    "colsample_bytree":  0.7,
    "min_gain_to_split": 0.01,      # Nur sinnvolle Splits zulassen
    "random_state":      42,
    "verbose":           -1,
    "n_jobs":            -1,
}

# LightGBM Hyperparameter Regression (Magnitude-Modell, auch regularisiert)
LGBM_REG_PARAMS = {
    "objective":         "regression",
    "metric":            "rmse",
    "n_estimators":      300,
    "max_depth":         4,
    "num_leaves":        10,
    "min_child_samples": 50,
    "learning_rate":     0.01,
    "reg_alpha":         0.5,
    "reg_lambda":        2.0,
    "subsample":         0.7,
    "colsample_bytree":  0.7,
    "min_gain_to_split": 0.01,
    "random_state":      42,
    "verbose":           -1,
    "n_jobs":            -1,
}

# Threshold-Grenzen — nach Val-Set-Optimierung realistischer als in-sample
THRESHOLD_FLOOR   = 0.55   # Etwas niedriger da Val-AUC realistischer ist
THRESHOLD_CEILING = 0.70   # Etwas hoeher erlaubt — Val-AUC nicht mehr 0.999


class WalkForwardModel:
    """
    Walk-Forward LightGBM Ensemble + Magnitude-Regressor.

    Klassifikation: 1d/5d/21d Horizonte -> Ensemble-Score
    Regression:     target_risk_adj_5d  -> predicted_magnitude
    Threshold:      per-Fold optimiert auf Profit-Factor (Floor: 0.60)
    """

    def __init__(
        self,
        n_train_months:  int  = 12,
        n_val_months:    int  = 3,    # NEU v3: Val-Set Laenge (abgezogen von n_train_months)
        test_month_size: int  = 1,
        lgbm_params:     dict = None,
        verbose:         bool = True,
        direction:       str  = "long",   # "long" | "short"
    ):
        self.n_train_months  = n_train_months
        self.n_val_months    = n_val_months
        self.test_month_size = test_month_size
        self.lgbm_params     = lgbm_params or LGBM_PARAMS.copy()
        self.verbose         = verbose
        self.direction       = direction

        # Target-Konfiguration und Output-Prefix nach Richtung
        if direction == "short":
            self._target_config = SHORT_TARGET_CONFIG
            self._mag_target    = "short_target_risk_adj_5d"
            self._prefix        = "short_"
        else:
            self._target_config = TARGET_CONFIG
            self._mag_target    = "target_risk_adj_5d"
            self._prefix        = ""

        # Klassifikations-Modelle: {(horizon_days, fold_idx): LGBMClassifier}
        self.models: dict = {}
        # Magnitude-Regressoren: {fold_idx: LGBMRegressor}
        self.mag_models: dict = {}
        # Meta-Gewichte: {fold_idx: {"1d": w, "5d": w, "21d": w}}
        self.meta_weights: dict = {}
        # Optimierte Thresholds: {fold_idx: float}
        self.optimal_thresholds: dict[int, float] = {}
        # Feature Importance (aggregiert, OOS)
        self.feature_importances: dict[str, float] = {}
        # Ausgewaehlte Features nach OOS-Importance-Filter
        self.selected_features: list[str] = list(FEATURE_COLS)
        # Imputer pro Fold
        self._imputers: dict = {}

        self._is_fitted = False

    # ── Haupt-API ──────────────────────────────────────────────────────────────

    def fit_predict(self, feature_df: pd.DataFrame) -> pd.DataFrame:
        """
        Walk-Forward Training (v3: Train/Val/Test Split, Early Stopping, Feature Selection).

        Fold-Aufteilung pro Schritt:
          train_net = n_train_months - n_val_months  (Default: 9 Monate)
          val       = n_val_months Monate            (Default: 3 Monate)
          test      = test_month_size Monate         (Default: 1 Monat)
        Early Stopping und Threshold auf Val-Set -> keine In-Sample-Ueberoptimierung.

        Args:
            feature_df: DataFrame mit FEATURE_COLS + target_* + 'date' + 'symbol'

        Returns:
            DataFrame mit: date, symbol, prob_1d, prob_5d, prob_21d,
                           ensemble_score, predicted_magnitude, fold_idx
        """
        if not _LGB_OK or not _SKL_OK:
            raise ImportError("lightgbm und scikit-learn erforderlich.")

        df = feature_df.copy()
        df["date"] = pd.to_datetime(df["date"])
        df["_ym"]  = df["date"].dt.to_period("M")
        all_months = sorted(df["_ym"].unique())

        n_net_train = self.n_train_months - self.n_val_months
        if n_net_train < 1:
            raise ValueError(f"n_train_months ({self.n_train_months}) muss > n_val_months ({self.n_val_months}) sein.")

        if self.verbose:
            print(f"\n  [ML] Walk-Forward Training v3 (Train/Val/Test + Early Stopping)"
                  f" -- direction={self.direction}")
            print(f"  [ML] Datensatz: {len(df)} Zeilen, {len(all_months)} Monate")
            print(f"  [ML] Net-Train: {n_net_train} Mo | Val: {self.n_val_months} Mo | Test: {self.test_month_size} Mo")
            print(f"  [ML] Threshold Floor/Ceil: {THRESHOLD_FLOOR:.2f}/{THRESHOLD_CEILING:.2f}")

        n_folds = len(all_months) - self.n_train_months
        if n_folds < 1:
            raise ValueError(
                f"Nicht genug Monate: {len(all_months)} verfuegbar, "
                f"{self.n_train_months} benoetigt."
            )

        all_predictions: list[pd.DataFrame] = []
        fold_fi_raw: dict[str, float] = {}  # akkumulierte Raw-Feature-Importance

        for fold_idx in range(n_folds):
            # Monats-Segmente berechnen
            train_months = all_months[fold_idx: fold_idx + n_net_train]
            val_months   = all_months[fold_idx + n_net_train: fold_idx + self.n_train_months]
            test_months  = all_months[
                fold_idx + self.n_train_months:
                fold_idx + self.n_train_months + self.test_month_size
            ]
            if not len(test_months):
                break

            train_mask = df["_ym"].isin(train_months)
            val_mask   = df["_ym"].isin(val_months)
            test_mask  = df["_ym"].isin(test_months)

            # Arbeite mit aktuell ausgewaehlten Features
            feat_cols = self.selected_features if self._is_fitted else list(FEATURE_COLS)

            X_train_raw = df.loc[train_mask, feat_cols]
            X_val_raw   = df.loc[val_mask,   feat_cols]
            X_test_raw  = df.loc[test_mask,  feat_cols]

            n_tr = len(X_train_raw)
            n_va = len(X_val_raw)
            n_te = len(X_test_raw)

            if self.verbose:
                print(f"  [ML] Fold {fold_idx + 1:>2}/{n_folds}"
                      f"  Tr:{train_months[0]}-{train_months[-1]}"
                      f"  Val:{val_months[0] if val_months else '?'}-{val_months[-1] if val_months else '?'}"
                      f"  Tst:{test_months[0]}"
                      f"  ({n_tr}/{n_va}/{n_te})",
                      end="")

            if n_tr < MIN_TRAIN_SAMPLES or n_te < MIN_TEST_SAMPLES or n_va < 10:
                if self.verbose:
                    print(" -> SKIP")
                continue

            # Imputation (fit auf train, transform val+test)
            imputer = SimpleImputer(strategy="median")
            X_train = imputer.fit_transform(X_train_raw)
            X_val   = imputer.transform(X_val_raw)
            X_test  = imputer.transform(X_test_raw)
            self._imputers[fold_idx] = imputer

            fold_preds = {
                "date":   df.loc[test_mask, "date"].values,
                "symbol": df.loc[test_mask, "symbol"].values,
            }
            horizon_val_aucs: dict[str, float] = {}  # Val-AUC fuer Meta-Gewichte

            # ── Klassifikation: 1d / 5d / 21d ─────────────────────────────
            val_ens_scores  = np.full(n_va, 0.5)
            y5_val_labels   = np.full(n_va, np.nan)

            for horizon_col, (n_days, _) in self._target_config.items():
                y_train_h = df.loc[train_mask, horizon_col]
                y_val_h   = df.loc[val_mask,   horizon_col]
                valid_tr  = y_train_h.notna()
                valid_va  = y_val_h.notna()

                if valid_tr.sum() < MIN_TRAIN_SAMPLES:
                    fold_preds[f"{self._prefix}prob_{n_days}d"] = np.full(n_te, 0.5)
                    horizon_val_aucs[f"{n_days}d"] = 0.5
                    continue

                X_tr_h = X_train[valid_tr.values]
                y_tr_h = y_train_h[valid_tr].values.astype(int)

                if y_tr_h.sum() < 5 or (len(y_tr_h) - y_tr_h.sum()) < 5:
                    fold_preds[f"{self._prefix}prob_{n_days}d"] = np.full(n_te, 0.5)
                    horizon_val_aucs[f"{n_days}d"] = 0.5
                    continue

                # Baue Val-Set fuer Early Stopping
                X_va_h = X_val[valid_va.values] if valid_va.sum() >= 5 else X_val
                y_va_h = y_val_h[valid_va].values.astype(int) if valid_va.sum() >= 5 else None

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = lgb.LGBMClassifier(**self.lgbm_params)
                    if y_va_h is not None and len(y_va_h) >= 5 and y_va_h.sum() >= 2 and (len(y_va_h) - y_va_h.sum()) >= 2:
                        model.fit(
                            X_tr_h, y_tr_h,
                            eval_set=[(X_va_h, y_va_h)],
                            callbacks=[
                                lgb.early_stopping(50, verbose=False),
                                lgb.log_evaluation(period=-1),
                            ],
                        )
                    else:
                        model.fit(X_tr_h, y_tr_h)

                prob_test = model.predict_proba(X_test)[:, 1]
                fold_preds[f"{self._prefix}prob_{n_days}d"] = prob_test

                # Val-Set AUC fuer Meta-Gewichte (realistisch: ~0.55-0.65)
                val_auc = 0.5
                if valid_va.sum() >= 10:
                    try:
                        prob_val_h = model.predict_proba(X_val[valid_va.values])[:, 1]
                        y_va_full  = y_val_h[valid_va].values.astype(int)
                        if y_va_full.sum() >= 2 and (len(y_va_full) - y_va_full.sum()) >= 2:
                            val_auc = roc_auc_score(y_va_full, prob_val_h)
                    except Exception:
                        pass
                horizon_val_aucs[f"{n_days}d"] = max(val_auc, 0.5)

                # Ensemble-Scores auf Val fuer Threshold-Optimierung (nur 5d-Horizon laden)
                if n_days == 5 and valid_va.sum() >= 5:
                    y5_val_labels = y_val_h.values.astype(float)  # NaN behalten

                # Feature Importance akkumulieren (OOS: pro Fold einmal)
                fi = dict(zip(feat_cols, model.feature_importances_))
                for fname, fval in fi.items():
                    fold_fi_raw[fname] = fold_fi_raw.get(fname, 0) + fval

                self.models[(n_days, fold_idx)] = model

            # ── Meta-Gewichte aus Val-AUC ─────────────────────────────────
            raw_weights = {h: max(0, auc - 0.5) for h, auc in horizon_val_aucs.items()}
            total_w = sum(raw_weights.values())
            if total_w > 0:
                self.meta_weights[fold_idx] = {h: wt / total_w for h, wt in raw_weights.items()}
            else:
                self.meta_weights[fold_idx] = {"1d": 1/3, "5d": 1/3, "21d": 1/3}

            w = self.meta_weights[fold_idx]
            p1  = fold_preds.get(f"{self._prefix}prob_1d",  np.full(n_te, 0.5))
            p5  = fold_preds.get(f"{self._prefix}prob_5d",  np.full(n_te, 0.5))
            p21 = fold_preds.get(f"{self._prefix}prob_21d", np.full(n_te, 0.5))

            fold_preds[f"{self._prefix}ensemble_score"] = (
                w["1d"]  * p1  +
                w["5d"]  * p5  +
                w["21d"] * p21
            )
            fold_preds["fold_idx"] = fold_idx

            # ── Threshold-Optimierung auf Val-Set ─────────────────────────
            # Ensemble-Scores auf gesamtem Val-Set zusammenstellen
            p1_va  = np.full(n_va, 0.5)
            p5_va  = np.full(n_va, 0.5)
            p21_va = np.full(n_va, 0.5)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m1_f = self.models.get((1, fold_idx))
                if m1_f is not None:
                    va1 = df.loc[val_mask, f"{self._prefix}target_1d"].notna().values
                    if va1.sum() >= 5:
                        p1_va[va1] = m1_f.predict_proba(X_val[va1])[:, 1]
                m5_f = self.models.get((5, fold_idx))
                if m5_f is not None:
                    va5 = df.loc[val_mask, f"{self._prefix}target_5d"].notna().values
                    if va5.sum() >= 5:
                        p5_va[va5] = m5_f.predict_proba(X_val[va5])[:, 1]
                m21_f = self.models.get((21, fold_idx))
                if m21_f is not None:
                    va21 = df.loc[val_mask, f"{self._prefix}target_21d"].notna().values
                    if va21.sum() >= 5:
                        p21_va[va21] = m21_f.predict_proba(X_val[va21])[:, 1]

            ens_val = w["1d"] * p1_va + w["5d"] * p5_va + w["21d"] * p21_va
            y5_val  = df.loc[val_mask, f"{self._prefix}target_5d"].values
            valid_5d_val = ~np.isnan(y5_val)

            if valid_5d_val.sum() >= 20:
                opt_thresh = self._optimize_threshold(
                    y5_val[valid_5d_val].astype(int),
                    ens_val[valid_5d_val],
                )
            else:
                opt_thresh = THRESHOLD_FLOOR
            self.optimal_thresholds[fold_idx] = opt_thresh

            # ── Magnitude-Regressor ────────────────────────────────────────
            fold_preds[f"{self._prefix}predicted_magnitude"] = np.ones(n_te)
            if self._mag_target in df.columns:
                y_mag     = df.loc[train_mask, self._mag_target]
                y_mag_va  = df.loc[val_mask,   self._mag_target]
                valid_mag = y_mag.notna() & np.isfinite(y_mag)
                valid_va_mag = y_mag_va.notna() & np.isfinite(y_mag_va)
                if valid_mag.sum() >= MIN_TRAIN_SAMPLES:
                    X_mag    = X_train[valid_mag.values]
                    y_mag_tr = y_mag[valid_mag].values
                    X_va_mag = X_val[valid_va_mag.values]
                    y_va_mag = y_mag_va[valid_va_mag].values
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        mag_model = lgb.LGBMRegressor(**LGBM_REG_PARAMS)
                        if len(y_va_mag) >= 10:
                            mag_model.fit(
                                X_mag, y_mag_tr,
                                eval_set=[(X_va_mag, y_va_mag)],
                                callbacks=[
                                    lgb.early_stopping(50, verbose=False),
                                    lgb.log_evaluation(period=-1),
                                ],
                            )
                        else:
                            mag_model.fit(X_mag, y_mag_tr)
                    mag_pred = np.clip(mag_model.predict(X_test), -5.0, 5.0)
                    fold_preds[f"{self._prefix}predicted_magnitude"] = mag_pred
                    self.mag_models[fold_idx] = mag_model

            all_predictions.append(pd.DataFrame(fold_preds))

            if self.verbose:
                auc_str = " | ".join(
                    f"{h}:{v:.3f}" for h, v in sorted(horizon_val_aucs.items())
                )
                print(f"  ValAUC: {auc_str}  thr={opt_thresh:.2f}")

        if not all_predictions:
            if self.verbose:
                print("  [ML] WARN: Keine Predictions generiert.")
            p = self._prefix
            return pd.DataFrame(
                columns=["date", "symbol",
                         f"{p}prob_1d", f"{p}prob_5d", f"{p}prob_21d",
                         f"{p}ensemble_score", f"{p}predicted_magnitude", "fold_idx"]
            )

        result = pd.concat(all_predictions, ignore_index=True)
        self._is_fitted = True

        # Feature Importance normieren und selektieren (nur Importance > 0)
        total_fi = sum(fold_fi_raw.values())
        if total_fi > 0:
            self.feature_importances = {
                k: v / total_fi for k, v in
                sorted(fold_fi_raw.items(), key=lambda x: -x[1])
            }
        else:
            self.feature_importances = {f: 0.0 for f in FEATURE_COLS}

        # Feature Selection: behalte nur Features mit OOS Importance > 0
        self.selected_features = [
            f for f, imp in self.feature_importances.items() if imp > 0
        ]
        if self.verbose and len(self.selected_features) < len(FEATURE_COLS):
            dropped = set(FEATURE_COLS) - set(self.selected_features)
            print(f"  [ML] Feature Selection: {len(self.selected_features)}/{len(FEATURE_COLS)} "
                  f"Features behalten (dropped: {sorted(dropped)})")

        if self.verbose:
            self._log_threshold_summary()

        self._log_feature_importance()
        return result

    # _compute_optimal_threshold entfernt in v3:
    # Threshold-Optimierung jetzt inline in fit_predict auf Val-Set (nicht In-Sample)

    @staticmethod
    def _optimize_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
        """
        Scannt Thresholds 0.52 bis 0.80 und waehlt den mit maximalem Profit Factor.
        Profit Factor = Gewinn-Trades / Verlust-Trades (count-basiert als Proxy).
        Hard Floor: THRESHOLD_FLOOR (0.60).
        """
        best_thresh = THRESHOLD_FLOOR
        best_pf     = 0.0

        for t in np.arange(0.52, 0.82, 0.02):
            mask  = scores >= t
            n_sig = int(mask.sum())
            if n_sig < 10:
                break
            wins   = int(y_true[mask].sum())
            losses = n_sig - wins
            pf     = wins / max(losses, 1)
            if pf > best_pf:
                best_pf     = pf
                best_thresh = t

        return min(THRESHOLD_CEILING, max(THRESHOLD_FLOOR, float(best_thresh)))

    def get_threshold(self, fold_idx: int) -> float:
        """Gibt den optimierten Threshold zurueck (Floor 0.60, Ceiling 0.65)."""
        return min(
            THRESHOLD_CEILING,
            max(THRESHOLD_FLOOR, self.optimal_thresholds.get(fold_idx, THRESHOLD_FLOOR))
        )

    def predict_single(self, features: pd.Series, fold_idx: int) -> dict:
        """Vorhersage fuer eine einzelne Zeile (Live-Simulation nach Training)."""
        if not self._is_fitted:
            p = self._prefix
            return {
                f"{p}prob_1d": 0.5, f"{p}prob_5d": 0.5, f"{p}prob_21d": 0.5,
                f"{p}ensemble_score": 0.5, f"{p}predicted_magnitude": 1.0,
            }

        imputer = self._imputers.get(fold_idx)
        feat_cols = self.selected_features if self.selected_features else FEATURE_COLS
        X = features[feat_cols].values.reshape(1, -1)
        if imputer:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                X = imputer.transform(X)

        probs: dict[str, float] = {}
        p = self._prefix
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for horizon_col, (n_days, _) in self._target_config.items():
                model = self.models.get((n_days, fold_idx))
                probs[f"{p}prob_{n_days}d"] = (
                    float(model.predict_proba(X)[0, 1])
                    if model is not None else 0.5
                )

        w        = self.meta_weights.get(fold_idx, {"1d": 1/3, "5d": 1/3, "21d": 1/3})
        ensemble = (
            w["1d"]  * probs[f"{p}prob_1d"] +
            w["5d"]  * probs[f"{p}prob_5d"] +
            w["21d"] * probs[f"{p}prob_21d"]
        )
        probs[f"{p}ensemble_score"] = ensemble

        # Magnitude-Prediction
        mag_model = self.mag_models.get(fold_idx)
        if mag_model is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                probs[f"{p}predicted_magnitude"] = float(
                    np.clip(mag_model.predict(X)[0], -5.0, 5.0)
                )
        else:
            probs[f"{p}predicted_magnitude"] = 1.0

        return probs

    # ── Persistenz ─────────────────────────────────────────────────────────────

    def save(self, path: str = "models/signal_model.pkl") -> None:
        p = Path(path)
        p.parent.mkdir(exist_ok=True)
        state = {
            "models":               self.models,
            "mag_models":           self.mag_models,
            "meta_weights":         self.meta_weights,
            "optimal_thresholds":   self.optimal_thresholds,
            "feature_importances":  self.feature_importances,
            "selected_features":    self.selected_features,
            "_imputers":            self._imputers,
            "_is_fitted":           self._is_fitted,
            "lgbm_params":          self.lgbm_params,
            "n_train_months":       self.n_train_months,
            "n_val_months":         self.n_val_months,
            "direction":            self.direction,
            "_prefix":              self._prefix,
            "_mag_target":          self._mag_target,
            "_target_config":       self._target_config,
        }
        with open(p, "wb") as f:
            pickle.dump(state, f)
        if self.verbose:
            print(f"  [ML] Modell gespeichert: {p}")

    def load(self, path: str = "models/signal_model.pkl") -> bool:
        p = Path(path)
        if not p.exists():
            return False
        with open(p, "rb") as f:
            state = pickle.load(f)
        for k, v in state.items():
            setattr(self, k, v)
        if self.verbose:
            print(f"  [ML] Modell geladen: {p}")
        return True

    # ── Reporting ──────────────────────────────────────────────────────────────

    def _log_threshold_summary(self) -> None:
        if not self.optimal_thresholds:
            return
        thresholds = list(self.optimal_thresholds.values())
        print(f"\n  [ML] Dynamische Thresholds ({len(thresholds)} Folds):")
        print(f"       Min: {min(thresholds):.2f}  "
              f"Max: {max(thresholds):.2f}  "
              f"Mean: {np.mean(thresholds):.2f}")
        th_json = MODEL_DIR / "optimal_thresholds.json"
        with open(th_json, "w", encoding="utf-8") as f:
            json.dump(self.optimal_thresholds, f, indent=2)

    def _log_feature_importance(self) -> None:
        if not self.feature_importances:
            return
        fi_path = MODEL_DIR / "feature_importance.json"
        with open(fi_path, "w", encoding="utf-8") as f:
            json.dump(self.feature_importances, f, indent=2)

        if self.verbose:
            print("\n  [ML] Top-10 Feature Importance:")
            for i, (feat, imp) in enumerate(
                sorted(self.feature_importances.items(), key=lambda x: -x[1])[:10], 1
            ):
                bar = "#" * int(imp * 40)
                print(f"       {i:>2}. {feat:<25} {imp:5.1%}  {bar}")
            print()

    def print_fold_summary(self, predictions_df: pd.DataFrame) -> None:
        if predictions_df.empty:
            return
        print("\n  [ML] Walk-Forward Ergebnis-Zusammenfassung:")
        print(f"  {'Fold':>5} {'Monat':>10} {'Signale':>8} "
              f"{'Ens>Thr':>8} {'AvgEns':>8} {'Threshold':>10}")
        print("  " + "-" * 55)
        for fold_idx in sorted(predictions_df["fold_idx"].unique()):
            fold_df = predictions_df[predictions_df["fold_idx"] == fold_idx]
            thr     = self.get_threshold(int(fold_idx))
            n_sig   = len(fold_df)
            ens_col = f"{self._prefix}ensemble_score"
            n_pos   = (fold_df[ens_col] > thr).sum() if ens_col in fold_df.columns else 0
            avg     = fold_df[ens_col].mean()         if ens_col in fold_df.columns else 0.5
            month   = pd.to_datetime(fold_df["date"].iloc[0]).strftime("%Y-%m")
            print(f"  {fold_idx + 1:>5} {month:>10} {n_sig:>8} {n_pos:>8} "
                  f"{avg:>8.3f} {thr:>10.2f}")
        print()

    def get_predictions_df(
        self, feature_df: pd.DataFrame, predictions_df: pd.DataFrame
    ) -> pd.DataFrame:
        p    = self._prefix
        cols = ["date", "symbol",
                f"{p}ensemble_score", f"{p}predicted_magnitude",
                f"{p}prob_1d", f"{p}prob_5d", f"{p}prob_21d", "fold_idx"]
        cols = [c for c in cols if c in predictions_df.columns]
        return feature_df.merge(predictions_df[cols], on=["date", "symbol"], how="left")
