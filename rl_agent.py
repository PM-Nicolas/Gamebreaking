#!/usr/bin/env python3
"""
rl_agent.py  --  PPO Walk-Forward Reinforcement Learning Agent
==============================================================
Stufe 3: Deep Reinforcement Learning (Phase 3.0)

Trainiert einen PPO-Agenten (Stable Baselines3) mit Walk-Forward-Validierung
identisch zum ML-Modell in signal_model.py:
  - 3 Jahre Training, 1 Jahr Test (Fenster-Verschiebung: 1 Jahr)
  - 5 Seeds pro Fold, bestes Modell nach Sharpe auf Validation
  - 500k Timesteps pro Fold-Seed-Kombination

Ausgabe:
  models/rl_agent_fold_N.zip       -- bestes Modell pro Fold
  models/rl_vecnorm_fold_N.pkl     -- VecNormalize-Parameter
  backtest_results/rl_report.json  -- OOS-Performance aller Folds
  logs/rl_training_fold_N.log      -- Training-Logs

Aufruf:
  python rl_agent.py --tickers AAPL TSLA NVDA AMD GME AMC SAVA \\
         --start 2016-01-01 --end 2026-03-26

  python rl_agent.py --n-timesteps 100000 --n-seeds 2   # Schneller Test

Installation:
  pip install stable-baselines3 gymnasium shimmy
"""

from __future__ import annotations

import os
import sys
import json
import logging
import argparse
import traceback
import pickle
from datetime import datetime, date
from pathlib import Path
from typing import Optional, List, Dict, Tuple

import numpy as np
import pandas as pd

from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, str(Path(__file__).parent))

from analyst_ml import FeatureEngineer, FEATURE_COLS, inject_forecast_features
from regime_detector import RegimeDetector, CrossAssetRegimeDetector
from backtest_ml import (
    load_all_bars, build_features, _safe_print, compute_metrics,
    _print_comparison, RESULTS_DIR,
)
from trading_env import MultiTickerTradingEnv, EPISODE_DAYS

# Intraday (Stufe 5.1)
try:
    from intraday_data import IntradayDataLoader
    from intraday_env import IntradayTradingEnv
    _INTRADAY_OK = True
except ImportError:
    _INTRADAY_OK = False

# ── Pfade ────────────────────────────────────────────────────────────────────

MODELS_DIR = Path("models")
LOGS_DIR   = Path("logs")
MODELS_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# ── Konfiguration ─────────────────────────────────────────────────────────────

DEFAULT_N_TIMESTEPS = 500_000
DEFAULT_N_SEEDS     = 5
TRAIN_YEARS         = 3
VAL_MONTHS          = 6       # Letzte N Monate des Trainingsfensters als Validation
TEST_YEARS          = 1

PPO_HYPERPARAMS = {
    "learning_rate":      3e-4,
    "n_steps":            2048,
    "batch_size":         64,
    "n_epochs":           10,
    "gamma":              0.99,
    "gae_lambda":         0.95,
    "clip_range":         0.2,
    "ent_coef":           0.01,     # Exploration: 0.01, linear decay zu 0.001
    "vf_coef":            0.5,
    "max_grad_norm":      0.5,
    "policy_kwargs":      {"net_arch": [256, 256]},
}

# Intraday-spezifische PPO-Parameter (GPU-optimiert fuer Colab, CPU-kompatibel)
# Netz [256,128]: groesser wegen reduziertem obs_dim (33/Ticker, 20d-Episoden)
# n_steps=2048 fuer stabilere Value-Funktion bei 20-Tage-Episoden
# batch_size=512: GPU-Effizienz (CUDA-Matrizen in power-of-2 optimal)
INTRADAY_PPO_HYPERPARAMS = {
    "learning_rate":      3e-4,
    "n_steps":            2048,      # Laengere Rollouts fuer 20-Tage-Episoden
    "batch_size":         512,       # GPU-effizient; auf CPU: 256 genug
    "n_epochs":           5,         # Weniger Epochs: 2x schneller pro Update
    "gamma":              0.995,
    "gae_lambda":         0.95,
    "clip_range":         0.2,
    "ent_coef":           0.05,      # Hoeher (0.05): Curriculum-Phase 1 braucht Exploration
    "vf_coef":            0.5,
    "max_grad_norm":      0.5,
    "policy_kwargs":      {"net_arch": [256, 128]},  # Groesseres Netz fuer 20-Tage-Kontext
}
INTRADAY_N_ENVS = 4    # 4 parallele Envs -> bessere GPU-Auslastung

# Curriculum Learning: cost_scale Stufen 0.0 -> 0.1 -> 0.3 -> 0.7 -> 1.0
# Phase 1 (0.0): Agenent lernt grundlegende Marktstruktur ohne Kostenbestrafung
# Phase 2 (0.1): Leichte Kosten; erzwingt Selektivitaet
# Phase 3 (0.3): Mittlere Kosten; eliminiert schlechte Strategien
# Phase 4 (0.7): Hohe Kosten; nur echte Edges ueberleben
# Phase 5 (1.0): Volle realistische Kosten; finale Kalibrierung
CURRICULUM_COST_SCALES = [0.0, 0.1, 0.3, 0.7, 1.0]


# ── Logging Setup ─────────────────────────────────────────────────────────────

def _setup_logger(fold_idx: int, log_file: Optional[Path] = None) -> logging.Logger:
    name   = f"rl_fold_{fold_idx}"
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.handlers = []

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                             datefmt="%H:%M:%S")
    # Console
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    # File
    if log_file:
        fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


# ── Walk-Forward Folds generieren ─────────────────────────────────────────────

def get_wf_folds(
    start_year: int,
    end_year:   int,
    train_years: int = TRAIN_YEARS,
    test_years:  int = TEST_YEARS,
    anchor_year: Optional[int] = None,
) -> List[Dict]:
    """
    Generiert Walk-Forward-Folds als Liste von Dicts mit:
      train_start, train_end, val_start, test_start, test_end

    anchor_year: wenn gesetzt, ist die Fold-Nummer an dieses Jahr gebunden
                 (fold = train_start_year - anchor_year + 1), unabhaengig von
                 start_year. Mit anchor 2016: Test 2019 = Fold 1, Test 2018 =
                 Fold 0, Test 2015 = Fold -3. Ohne Anker: fortlaufend ab 1.
    """
    folds = []
    year = start_year
    while year + train_years + test_years <= end_year + 1:
        train_s = date(year, 1, 1)
        train_e = date(year + train_years - 1, 12, 31)
        # Validation = letzte VAL_MONTHS des Trainingsfensters
        val_s   = date(year + train_years - 1, 7, 1)   # ca. 6 Monate
        test_s  = date(year + train_years, 1, 1)
        test_e  = date(year + train_years + test_years - 1, 12, 31)
        folds.append({
            "fold":        (year - anchor_year + 1) if anchor_year is not None else len(folds) + 1,
            "train_start": train_s,
            "train_end":   train_e,
            "val_start":   val_s,
            "test_start":  test_s,
            "test_end":    test_e,
        })
        year += test_years   # Fenster um 1 Jahr verschieben
    return folds


def get_intraday_wf_folds(
    start_str:    str,
    end_str:      str,
    train_months: int = 9,
    test_months:  int = 3,
) -> List[Dict]:
    """
    Kuerzere Walk-Forward-Folds fuer Intraday-Training (9M Train / 3M Test).
    Benoetigt nur 12 Monate Daten fuer den ersten Fold.
    """
    from datetime import timedelta

    def add_months(d: date, m: int) -> date:
        month = d.month - 1 + m
        year  = d.year + month // 12
        month = month % 12 + 1
        import calendar
        day = min(d.day, calendar.monthrange(year, month)[1])
        return date(year, month, day)

    start = date.fromisoformat(start_str)
    end   = date.fromisoformat(end_str)

    folds = []
    t = start
    while True:
        train_s = t
        train_e = add_months(t, train_months) - timedelta(days=1)
        test_s  = train_e + timedelta(days=1)
        test_e  = add_months(test_s, test_months) - timedelta(days=1)

        if test_e > end:
            break

        # Validation = letzte 2 Monate des Trainingsfensters
        val_s = add_months(train_e, -2)

        folds.append({
            "fold":        len(folds) + 1,
            "train_start": train_s,
            "train_end":   train_e,
            "val_start":   val_s,
            "test_start":  test_s,
            "test_end":    test_e,
        })
        t = add_months(t, test_months)   # Fenster um test_months verschieben

    return folds


# ── Sharpe auf Validation auswerten ──────────────────────────────────────────

def _eval_sharpe(
    model,
    env_kwargs: dict,
    feature_df: pd.DataFrame,
    ticker_bars: dict,
    val_start:  date,
    val_end:    date,
    vec_norm_ref = None,
    logger: Optional[logging.Logger] = None,
) -> float:
    """Evaluiert ein PPO-Modell auf dem Validierungszeitraum, gibt Sharpe zurueck.

    Berechnet Sharpe aus taeglichen Equity-Returns eines einzelnen deterministischen
    Durchlaufs durch den gesamten Validation-Zeitraum.

    vec_norm_ref: VecNormalize aus dem Training — wird zum Normalisieren der
                  Validation-Obs verwendet (eval-Modus, kein Update der Stats).
    """
    try:
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        def make_val_env():
            return MultiTickerTradingEnv(
                feature_df      = feature_df,
                ticker_bars     = ticker_bars,
                tickers         = env_kwargs["tickers"],
                initial_capital = env_kwargs["initial_capital"],
                train_start     = val_start,
                train_end       = val_end,
            )

        vec = DummyVecEnv([make_val_env])

        # VecNormalize mit den Stats aus dem Training anwenden
        if vec_norm_ref is not None:
            val_norm = VecNormalize(vec, norm_obs=True, norm_reward=False,
                                    clip_obs=10.0)
            val_norm.obs_rms   = vec_norm_ref.obs_rms
            val_norm.ret_rms   = vec_norm_ref.ret_rms
            val_norm.training  = False   # Keine Stats-Updates
            eval_env = val_norm
        else:
            eval_env = vec

        # Einzelner deterministischer Durchlauf, taegliche Equity sammeln
        obs  = eval_env.reset()
        done = [False]
        daily_equity: List[float] = [env_kwargs["initial_capital"]]

        while not done[0]:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, infos = eval_env.step(action)
            eq = infos[0].get("equity", daily_equity[-1])
            daily_equity.append(eq)

        eval_env.close()

        # Sharpe aus taeglichen Returns berechnen
        eq_arr = np.array(daily_equity, dtype=float)
        eq_arr = np.maximum(eq_arr, 1.0)   # Division-by-zero Schutz
        daily_rets = np.diff(eq_arr) / eq_arr[:-1]
        daily_rets = daily_rets[np.isfinite(daily_rets)]

        if len(daily_rets) < 10:
            return 0.0

        std = float(np.std(daily_rets))
        if std < 1e-9:
            return 0.0
        sharpe = float(daily_rets.mean() / std * np.sqrt(252))
        return float(np.clip(sharpe, -10.0, 10.0))

    except Exception as e:
        if logger:
            logger.warning(f"  Val-Sharpe Fehler: {e}")
        return 0.0


# ── VecNormalize-Stats laden / Policy-Wrapper ────────────────────────────────
#
# Hintergrund (Fix 2026-09-03): PPO wird auf VecNormalize-normalisierten
# Observations trainiert (norm_obs=True). Bis dahin wurde in simulate_fold(),
# hybrid_strategy.RLPredictor und live_rl_trader das Modell mit ROHEN
# Observations gefuettert -> Val-Sharpe (normalisiert) positiv, OOS (roh)
# Kollaps. Ab jetzt laeuft jede Inferenz durch RLPolicy, die die im Training
# gespeicherten Stats (models/rl_vecnorm_fold_N.pkl) anwendet.

CANONICAL_START_YEAR = 2016   # Fold-Nummerierung ist an dieses Jahr gebunden


def vecnorm_path(fold_n: int) -> Path:
    return MODELS_DIR / f"rl_vecnorm_fold_{fold_n}.pkl"


def load_vecnorm_stats(fold_n: int):
    """
    Laedt das gepickelte VecNormalize-Objekt eines Folds (ohne Env, nur Stats).
    Eval-Modus: keine Stat-Updates, keine Reward-Normalisierung.
    None wenn keine Datei vorhanden.
    """
    import pickle
    p = vecnorm_path(fold_n)
    if not p.exists():
        return None
    with open(p, "rb") as f:
        vn = pickle.load(f)
    vn.training    = False
    vn.norm_reward = False
    return vn


class RLPolicy:
    """
    PPO-Modell + VecNormalize-Stats aus dem Training.
    predict() normalisiert die Observation exakt wie im Training und ist
    signaturkompatibel zu PPO.predict (obs, deterministic) -> (action, state).
    """

    def __init__(self, model, vec_norm=None, fold_n: Optional[int] = None):
        self.model    = model
        self.vec_norm = vec_norm
        self.fold_n   = fold_n

    @property
    def normalized(self) -> bool:
        return self.vec_norm is not None

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32)
        if self.vec_norm is None:
            return obs
        return self.vec_norm.normalize_obs(obs)

    def predict(self, obs, deterministic: bool = True):
        return self.model.predict(self.normalize(obs), deterministic=deterministic)

    @classmethod
    def load_paths(cls, model_path: Path, vecnorm_path_: Path, fold_n: Optional[int] = None,
                   device: str = "cpu") -> Optional["RLPolicy"]:
        """Laedt ein beliebiges (Modell, Stats)-Paar, z. B. Seed-Modelle *_seedK."""
        import pickle
        from stable_baselines3 import PPO
        if not Path(model_path).exists() or not Path(vecnorm_path_).exists():
            return None
        model = PPO.load(str(model_path), device=device)
        with open(vecnorm_path_, "rb") as f:
            vn = pickle.load(f)
        vn.training, vn.norm_reward = False, False
        if tuple(vn.obs_rms.mean.shape) != tuple(model.observation_space.shape):
            raise ValueError(f"{vecnorm_path_}: Shape passt nicht zu {model_path}")
        return cls(model, vn, fold_n)

    @classmethod
    def load(cls, fold_n: int, device: str = "cpu", strict: bool = True) -> Optional["RLPolicy"]:
        """
        Laedt Modell + Stats eines Folds. strict=True: Fehler wenn Stats fehlen
        oder nicht zur Obs-Dimension passen (ein Modell ohne seine Stats ist
        genau der alte Bug und darf nicht stillschweigend laufen).
        """
        from stable_baselines3 import PPO
        p = MODELS_DIR / f"rl_agent_fold_{fold_n}.zip"
        if not p.exists():
            return None
        model = PPO.load(str(p), device=device)
        vn    = load_vecnorm_stats(fold_n)
        if vn is None:
            if strict:
                raise FileNotFoundError(f"VecNormalize-Stats fehlen: {vecnorm_path(fold_n)}")
        else:
            shp = tuple(vn.obs_rms.mean.shape)
            if shp != tuple(model.observation_space.shape):
                msg = (f"Fold {fold_n}: VecNormalize-Shape {shp} passt nicht zum "
                       f"Modell {tuple(model.observation_space.shape)}")
                if strict:
                    raise ValueError(msg)
                _safe_print(f"  [RL] WARN: {msg} -> ohne Normalisierung")
                vn = None
        return cls(model, vn, fold_n)


# ── Einen Fold trainieren ─────────────────────────────────────────────────────

def train_fold(
    fold:            Dict,
    feature_df:      pd.DataFrame,
    ticker_bars:     Dict,
    tickers:         List[str],
    n_timesteps:     int = DEFAULT_N_TIMESTEPS,
    n_seeds:         int = DEFAULT_N_SEEDS,
    initial_capital: float = 10_000.0,
    logger:          Optional[logging.Logger] = None,
    asset_class_map: Optional[Dict[str, int]] = None,
    keep_all_seeds:  bool = False,
) -> Tuple[object, float]:
    """
    Trainiert PPO fuer einen Fold mit N Seeds.
    Gibt (best_model, best_val_sharpe) zurueck.
    keep_all_seeds: zusaetzlich jedes Seed-Modell + Stats als
                    rl_agent_fold_N_seedK.zip / rl_vecnorm_fold_N_seedK.pkl
                    sichern (fuer OOS-Streuung ueber Seeds, rl_honest_eval).
    """
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from stable_baselines3.common.callbacks import EvalCallback, BaseCallback

    if logger is None:
        logger = logging.getLogger("rl_fold")

    fold_n = fold["fold"]
    logger.info(f"Fold {fold_n}: Train {fold['train_start']} bis {fold['train_end']}, "
                f"Test {fold['test_start']} bis {fold['test_end']}")
    logger.info(f"  Seeds: {n_seeds}  |  Timesteps/Seed: {n_timesteps:,}")

    env_kwargs = {
        "tickers":         tickers,
        "initial_capital": initial_capital,
        "asset_class_map": asset_class_map or {},
    }

    best_model  = None
    best_sharpe = -np.inf
    seed_results: List[Dict] = []

    for seed_i in range(n_seeds):
        seed = 42 + seed_i * 7
        logger.info(f"  [Seed {seed_i+1}/{n_seeds}] PPO seed={seed} ...")

        # Training-Environment (zufaellige Starts innerhalb Trainingsfenster)
        def make_train_env(s=seed):
            return MultiTickerTradingEnv(
                feature_df      = feature_df,
                ticker_bars     = ticker_bars,
                train_start     = fold["train_start"],
                train_end       = fold["train_end"],
                seed            = s,
                **env_kwargs,
            )

        n_envs   = 4   # Parallel Environments
        vec_env  = DummyVecEnv([make_train_env] * n_envs)
        vec_norm = VecNormalize(vec_env, norm_obs=True, norm_reward=True,
                                clip_obs=10.0, clip_reward=10.0)

        # Entropy decay Callback
        class EntropyDecayCallback(BaseCallback):
            def __init__(self, start_coef=0.01, end_coef=0.001, total_steps=n_timesteps):
                super().__init__()
                self._start = start_coef
                self._end   = end_coef
                self._total = total_steps

            def _on_step(self) -> bool:
                progress = self.num_timesteps / self._total
                new_coef = self._start + (self._end - self._start) * progress
                self.model.ent_coef = new_coef
                return True

        model = PPO(
            "MlpPolicy",
            vec_norm,
            verbose=0,
            seed=seed,
            **PPO_HYPERPARAMS,
        )

        callbacks = [EntropyDecayCallback()]

        try:
            model.learn(
                total_timesteps  = n_timesteps,
                callback         = callbacks,
                progress_bar     = False,
                reset_num_timesteps = True,
            )
        except Exception as e:
            logger.warning(f"  [Seed {seed_i+1}] Training-Fehler: {e}")
            vec_norm.close()
            continue

        # Validation-Sharpe (mit VecNormalize-Stats aus Training)
        val_sharpe = _eval_sharpe(
            model, env_kwargs, feature_df, ticker_bars,
            val_start    = fold["val_start"],
            val_end      = fold["train_end"],
            vec_norm_ref = vec_norm,
            logger       = logger,
        )
        logger.info(f"  [Seed {seed_i+1}] Val-Sharpe: {val_sharpe:.3f}")
        seed_results.append({"seed": seed, "val_sharpe": val_sharpe})

        if keep_all_seeds:
            model.save(str(MODELS_DIR / f"rl_agent_fold_{fold_n}_seed{seed_i+1}"))
            vec_norm.save(str(MODELS_DIR / f"rl_vecnorm_fold_{fold_n}_seed{seed_i+1}.pkl"))

        if val_sharpe > best_sharpe:
            best_sharpe = val_sharpe
            best_model  = model
            # VecNormalize-Parameter speichern
            norm_path = MODELS_DIR / f"rl_vecnorm_fold_{fold_n}.pkl"
            vec_norm.save(str(norm_path))

        vec_norm.close()

    logger.info(f"  Fold {fold_n}: Bestes Val-Sharpe = {best_sharpe:.3f}")
    if keep_all_seeds:
        with open(MODELS_DIR / f"rl_fold_{fold_n}_seeds.json", "w", encoding="utf-8") as f:
            json.dump({"fold": fold_n, "n_seeds": n_seeds, "seeds": seed_results,
                       "best_val_sharpe": best_sharpe}, f, indent=1)

    # Modell speichern
    if best_model is not None:
        model_path = MODELS_DIR / f"rl_agent_fold_{fold_n}"
        best_model.save(str(model_path))
        logger.info(f"  Modell gespeichert: {model_path}.zip")

    return best_model, best_sharpe


# ── Test-Simulation fuer einen Fold ──────────────────────────────────────────

def simulate_fold(
    model,
    fold:            Dict,
    feature_df:      pd.DataFrame,
    ticker_bars:     Dict,
    tickers:         List[str],
    initial_capital: float = 10_000.0,
    asset_class_map: Optional[Dict[str, int]] = None,
    vec_norm=None,
    record_weights:  bool = False,
) -> Tuple[List[dict], float]:
    """
    Simuliert den RL-Agenten deterministisch auf dem Test-Zeitraum.

    model:          PPO-Modell oder RLPolicy. Ein rohes PPO-Modell wird mit
                    vec_norm bzw. den gespeicherten Stats des Folds in eine
                    RLPolicy verpackt (Observations werden wie im Training
                    normalisiert).
    record_weights: True -> jeder Log-Eintrag enthaelt "weights"
                    {symbol: Marktwert/Equity, Short negativ} nach Ausfuehrung
                    der Tagesaktionen (fuer rl_honest_eval.py).
    Returns: (equity_log, final_equity)
    """
    if model is None:
        return [], initial_capital

    if isinstance(model, RLPolicy):
        policy = model
    else:
        vn = vec_norm if vec_norm is not None else load_vecnorm_stats(fold["fold"])
        policy = RLPolicy(model, vn, fold["fold"])
    if not policy.normalized:
        _safe_print(f"  [RL] WARN Fold {fold['fold']}: Simulation OHNE VecNormalize-Stats "
                    f"(Modell sieht rohe Observations -- Ergebnis nicht aussagekraeftig)")

    env = MultiTickerTradingEnv(
        feature_df      = feature_df,
        ticker_bars     = ticker_bars,
        tickers         = tickers,
        initial_capital = initial_capital,
        train_start     = fold["test_start"],
        train_end       = fold["test_end"],
        asset_class_map = asset_class_map or {},
    )

    # Simulation: Episode ist genau der Testzeitraum
    # (Starte am ersten Tag des Testzeitraums, ohne zufaelligen Offset;
    #  episode_days auf die Testlaenge setzen, damit reset() nicht zufaellig
    #  einen spaeteren Start waehlt, wenn der Testzeitraum > 252 Tage hat)
    from stable_baselines3.common.vec_env import DummyVecEnv
    env.episode_days = max(1, len(env._all_dates))
    vec = DummyVecEnv([lambda: env])

    obs   = vec.reset()
    done  = [False]
    equity_log: List[dict] = []
    step_dates = env._all_dates  # Direkt zugreifen nach Reset

    step = 0
    while not done[0]:
        action, _ = policy.predict(obs, deterministic=True)
        obs, reward, done, infos = vec.step(action)
        eq = infos[0].get("equity", initial_capital)
        if step < len(step_dates):
            entry = {
                "date":   step_dates[step].isoformat(),
                "equity": round(eq, 2),
                "fold":   fold["fold"],
            }
            if record_weights:
                d = step_dates[step]
                w = {}
                for sym, pos in env.positions.items():
                    px = env._price.get((sym, d)) or pos.entry_price
                    mv = pos.qty * px * (-1.0 if pos.is_short else 1.0)
                    w[sym] = round(mv / max(eq, 1.0), 6)
                entry["weights"] = w
            equity_log.append(entry)
        step += 1

    vec.close()
    final_eq = equity_log[-1]["equity"] if equity_log else initial_capital
    return equity_log, final_eq


# ── Haupt-Trainingsablauf ─────────────────────────────────────────────────────

class WalkForwardRL:
    """
    Walk-Forward RL Training.

    Trainiert PPO-Agenten fold-weise und evaluiert OOS-Performance.
    """

    def __init__(
        self,
        tickers:         List[str],
        feature_df:      pd.DataFrame,
        ticker_bars:     Dict,
        start_year:      int,
        end_year:        int,
        initial_capital: float = 10_000.0,
        n_timesteps:     int   = DEFAULT_N_TIMESTEPS,
        n_seeds:         int   = DEFAULT_N_SEEDS,
        verbose:         bool  = True,
        asset_class_map: Optional[Dict[str, int]] = None,
        fold_numbers:    Optional[List[int]] = None,
        simulate_only:   bool  = False,
        keep_all_seeds:  bool  = False,
    ):
        """
        fold_numbers:  nur diese (kanonischen, ab CANONICAL_START_YEAR gezaehlten)
                       Folds bearbeiten. Ohne Angabe: alle Folds ab start_year.
        simulate_only: kein Training; gespeichertes Modell + VecNormalize-Stats
                       laden und nur den Testzeitraum simulieren.
        """
        self.tickers         = tickers
        self.feature_df      = feature_df
        self.ticker_bars     = ticker_bars
        if fold_numbers:
            self.folds = [f for f in get_wf_folds(min(CANONICAL_START_YEAR, start_year),
                                                  end_year, anchor_year=CANONICAL_START_YEAR)
                          if f["fold"] in set(fold_numbers)]
        else:
            self.folds = get_wf_folds(start_year, end_year)
        self.fold_numbers    = list(fold_numbers) if fold_numbers else None
        self.simulate_only   = simulate_only
        self.keep_all_seeds  = keep_all_seeds
        self.initial_capital = initial_capital
        self.n_timesteps     = n_timesteps
        self.n_seeds         = n_seeds
        self.verbose         = verbose
        self.asset_class_map = asset_class_map or {}

        self.fold_models:    List[object]  = []
        self.fold_sharpes:   List[float]   = []
        self.oos_equity_log: List[dict]    = []

    def run(self) -> Dict:
        """
        Fuehrt kompletten Walk-Forward-Ablauf durch.
        Returns: Performance-Report-Dict
        """
        _safe_print(f"\n  [RL] Walk-Forward: {len(self.folds)} Folds")
        _safe_print(f"  [RL] Seeds/Fold: {self.n_seeds}  |  Timesteps: {self.n_timesteps:,}")

        all_equity: List[dict] = []
        fold_reports: List[dict] = []

        for fold in self.folds:
            fn = fold["fold"]
            log_file = LOGS_DIR / f"rl_training_fold_{fn}.log"
            logger   = _setup_logger(fn, log_file)

            # Trainings-Daten filtern
            fd = self.feature_df[
                (pd.to_datetime(self.feature_df["date"]).dt.date >= fold["train_start"]) &
                (pd.to_datetime(self.feature_df["date"]).dt.date <= fold["train_end"])
            ].copy()

            if fd.empty and not self.simulate_only:
                logger.warning(f"  Fold {fn}: Keine Features -> uebersprungen")
                continue

            if self.simulate_only:
                model = RLPolicy.load(fn)
                if model is None:
                    logger.warning(f"  Fold {fn}: kein gespeichertes Modell -> uebersprungen")
                    continue
                val_sharpe = float("nan")
                _safe_print(f"  [RL] Fold {fn}: gespeichertes Modell geladen "
                            f"(VecNormalize: {'ja' if model.normalized else 'NEIN'})")
            else:
                # Training
                model, val_sharpe = train_fold(
                    fold            = fold,
                    feature_df      = fd,
                    ticker_bars     = self.ticker_bars,
                    tickers         = self.tickers,
                    n_timesteps     = self.n_timesteps,
                    n_seeds         = self.n_seeds,
                    initial_capital = self.initial_capital,
                    logger          = logger,
                    asset_class_map = self.asset_class_map,
                    keep_all_seeds  = self.keep_all_seeds,
                )
                # Stats des besten Seeds liegen auf Platte -> als RLPolicy kapseln
                if model is not None:
                    model = RLPolicy(model, load_vecnorm_stats(fn), fn)

            # Test-Simulation (Observations normalisiert wie im Training)
            oos_log, final_eq = simulate_fold(
                model            = model,
                fold             = fold,
                feature_df       = self.feature_df,
                ticker_bars      = self.ticker_bars,
                tickers          = self.tickers,
                initial_capital  = self.initial_capital,
                asset_class_map  = self.asset_class_map,
                record_weights   = True,
            )
            # OOS-Streuung ueber alle Seeds (nur mit --keep-all-seeds):
            # jedes Seed-Modell auf dem Testzeitraum simulieren, damit sichtbar
            # wird, ob der Val-beste Seed auch OOS gut ist.
            seed_oos: List[dict] = []
            if self.keep_all_seeds and not self.simulate_only:
                seeds_meta = {}
                sm = MODELS_DIR / f"rl_fold_{fn}_seeds.json"
                if sm.exists():
                    seeds_meta = {i + 1: r for i, r in
                                  enumerate(json.load(open(sm, encoding="utf-8"))["seeds"])}
                for k in range(1, self.n_seeds + 1):
                    pol = RLPolicy.load_paths(MODELS_DIR / f"rl_agent_fold_{fn}_seed{k}.zip",
                                              MODELS_DIR / f"rl_vecnorm_fold_{fn}_seed{k}.pkl", fn)
                    if pol is None:
                        continue
                    s_log, s_final = simulate_fold(
                        model=pol, fold=fold, feature_df=self.feature_df,
                        ticker_bars=self.ticker_bars, tickers=self.tickers,
                        initial_capital=self.initial_capital,
                        asset_class_map=self.asset_class_map, record_weights=True)
                    s_eq = np.maximum(np.array([e["equity"] for e in s_log], dtype=float), 1.0)
                    s_r  = np.diff(s_eq) / s_eq[:-1] if len(s_eq) > 5 else np.array([])
                    s_sh = float(np.clip(s_r.mean() / s_r.std() * np.sqrt(252), -10, 10)) \
                        if len(s_r) > 2 and s_r.std() > 1e-9 else 0.0
                    seed_oos.append({"seed_idx": k, "val_sharpe": seeds_meta.get(k, {}).get("val_sharpe"),
                                     "oos_sharpe": round(s_sh, 3), "final_equity": round(s_final, 2)})
                    with open(RESULTS_DIR / f"rl_fold_{fn}_seed{k}_oos.json", "w", encoding="utf-8") as f:
                        json.dump({"fold": fn, "seed_idx": k, "tickers": list(self.tickers),
                                   "test_start": str(fold["test_start"]), "test_end": str(fold["test_end"]),
                                   "vecnorm": True, "log": s_log}, f, indent=1, default=str)
                if seed_oos:
                    _safe_print("  [RL] OOS pro Seed: " + "  ".join(
                        f"S{d['seed_idx']} val={d['val_sharpe']:.2f}/oos={d['oos_sharpe']:.2f}"
                        if isinstance(d['val_sharpe'], (int, float)) else
                        f"S{d['seed_idx']} oos={d['oos_sharpe']:.2f}" for d in seed_oos))

            # Per-Fold Equity + Gewichte sichern (Input fuer rl_honest_eval.py)
            if oos_log:
                with open(RESULTS_DIR / f"rl_fold_{fn}_oos.json", "w", encoding="utf-8") as f:
                    json.dump({"fold": fn, "tickers": list(self.tickers),
                               "test_start": str(fold["test_start"]),
                               "test_end": str(fold["test_end"]),
                               "vecnorm": bool(getattr(model, "normalized", False)),
                               "log": oos_log}, f, indent=1, default=str)
            all_equity.extend([{k: v for k, v in e.items() if k != "weights"}
                               for e in oos_log])

            # OOS-Sharpe
            if len(oos_log) >= 5:
                eq_vals = np.array([e["equity"] for e in oos_log], dtype=float)
                eq_vals = np.maximum(eq_vals, 1.0)   # Division-by-zero Schutz
                rets    = np.diff(eq_vals) / eq_vals[:-1]
                rets    = rets[np.isfinite(rets)]
                if len(rets) >= 2 and rets.std() > 1e-9:
                    oos_sharpe = float(np.clip(
                        rets.mean() / rets.std() * np.sqrt(252), -10.0, 10.0
                    ))
                else:
                    oos_sharpe = 0.0
            else:
                oos_sharpe = 0.0

            fold_reports.append({
                "fold":        fn,
                "train_start": str(fold["train_start"]),
                "train_end":   str(fold["train_end"]),
                "test_start":  str(fold["test_start"]),
                "test_end":    str(fold["test_end"]),
                "val_sharpe":  round(val_sharpe, 3) if np.isfinite(val_sharpe) else None,
                "oos_sharpe":  round(oos_sharpe, 3),
                "final_equity": round(final_eq, 2),
                "vecnorm":     bool(getattr(model, "normalized", False)),
                "n_tickers":   len(self.tickers),
                "tickers":     list(self.tickers),
                "seed_oos":    seed_oos,
            })

            _safe_print(f"  [RL] Fold {fn}: OOS-Sharpe={oos_sharpe:.3f}  "
                        f"Final=${final_eq:.0f}")
            self.fold_models.append(model)
            self.fold_sharpes.append(val_sharpe)

        self.oos_equity_log = all_equity

        # Gesamt-Report
        report = {
            "generated":   datetime.now().isoformat(),
            "n_folds":     len(fold_reports),
            "fold_reports": fold_reports,
            "equity_log":  all_equity[:50],  # Nur erste 50 fuer JSON
        }

        # Speichern: Teil-Laeufe (--folds / --simulate-only) ueberschreiben den
        # Gesamt-Report nicht mehr (das hatte am 2026-03-30 den 8-Fold-Report
        # durch einen 1-Fold-Lauf ersetzt)
        if self.fold_numbers or self.simulate_only:
            tag = "_".join(str(f["fold"]) for f in self.folds) or "none"
            tag += "_sim" if self.simulate_only else ""
            out    = RESULTS_DIR / f"rl_report_folds_{tag}.json"
            eq_out = RESULTS_DIR / f"rl_equity_curve_folds_{tag}.csv"
        else:
            out    = RESULTS_DIR / "rl_report.json"
            eq_out = RESULTS_DIR / "rl_equity_curve.csv"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)
        _safe_print(f"\n  [RL] Report gespeichert: {out}")

        pd.DataFrame(all_equity).to_csv(eq_out, index=False)

        return report

    def get_all_fold_models(self) -> List[Tuple[Dict, object]]:
        """Gibt (fold, model) Paare zurueck."""
        return list(zip(self.folds[:len(self.fold_models)], self.fold_models))


# ── Hilfsfunktion: Modell fuer Datum laden ────────────────────────────────────

def _report_per_asset_class(
    trades_list:     List[dict],
    asset_class_map: Dict[str, int],
) -> None:
    """
    Erstellt Performance-Report pro Asset-Klasse aus einer Liste von Trades.

    Erwartet Dicts mit Feldern: symbol, pnl (numerisch).
    """
    class_names = {0: "Stock", 1: "Future", 2: "Forex", 3: "Crypto"}

    groups: Dict[int, List[float]] = {0: [], 1: [], 2: [], 3: []}

    for trade in trades_list:
        sym = str(trade.get("symbol", "")).upper()
        pnl = float(trade.get("pnl", 0.0))
        ac  = asset_class_map.get(sym, 0)
        groups[ac].append(pnl)

    _safe_print("\n" + "=" * 60)
    _safe_print("  PERFORMANCE-REPORT PRO ASSET-KLASSE")
    _safe_print("=" * 60)
    _safe_print(f"  {'Klasse':<12} {'Trades':>8} {'Win-Rate':>10} "
                f"{'Gesamt-PnL':>12} {'Avg-PnL':>10}")
    _safe_print("-" * 60)

    for ac in sorted(groups.keys()):
        pnls = groups[ac]
        if not pnls:
            continue
        n_trades  = len(pnls)
        n_wins    = sum(1 for p in pnls if p > 0)
        win_rate  = n_wins / n_trades if n_trades > 0 else 0.0
        total_pnl = sum(pnls)
        avg_pnl   = total_pnl / n_trades if n_trades > 0 else 0.0
        name      = class_names.get(ac, f"Klasse {ac}")
        _safe_print(
            f"  {name:<12} {n_trades:>8} {win_rate:>9.1%} "
            f"  {total_pnl:>11.2f} {avg_pnl:>10.2f}"
        )

    _safe_print("=" * 60)


def load_rl_model_for_date(sim_date: date) -> Optional[object]:
    """
    Laedt das passende gespeicherte RL-Modell fuer ein gegebenes Datum.
    Wird von hybrid_strategy.py verwendet.
    """
    folds = get_wf_folds(CANONICAL_START_YEAR, 2026)
    for fold in reversed(folds):
        if fold["test_start"] <= sim_date <= fold["test_end"]:
            try:
                return RLPolicy.load(fold["fold"])   # Modell + VecNormalize-Stats
            except Exception as e:
                _safe_print(f"  [RL] Fold {fold['fold']} nicht ladbar: {e}")
                return None
    return None


# ── Intraday Training (Stufe 6) ───────────────────────────────────────────────

def _load_lgbm_model(logger: Optional[logging.Logger] = None):
    """
    Versucht das gespeicherte WalkForwardModel (LightGBM) zu laden.
    Gibt None zurueck wenn kein Modell vorhanden.
    """
    try:
        from signal_model import WalkForwardModel
        import pickle
        model_path = MODELS_DIR / "signal_model.pkl"
        if model_path.exists():
            with open(model_path, "rb") as f:
                lgbm = pickle.load(f)
            if logger:
                logger.info(f"  [LGBM] Modell geladen: {model_path}")
            return lgbm
        if logger:
            logger.info("  [LGBM] Kein signal_model.pkl gefunden -- Hybrid deaktiviert")
    except Exception as e:
        if logger:
            logger.warning(f"  [LGBM] Laden fehlgeschlagen: {e} -- Hybrid deaktiviert")
    return None


def train_fold_intraday(
    fold:            Dict,
    intraday_bars:   Dict,    # {symbol: 15min df}
    daily_features:  Dict,    # {symbol: daily feature df} -- von build_features()
    tickers:         List[str],
    n_timesteps:     int = DEFAULT_N_TIMESTEPS,
    n_seeds:         int = DEFAULT_N_SEEDS,
    initial_capital: float = 10_000.0,
    asset_class_map: Optional[Dict[str, int]] = None,
    logger:          Optional[logging.Logger] = None,
    device:          str   = "auto",   # "auto" | "cuda" | "cpu"
) -> Tuple[object, float]:
    """
    Trainiert PPO fuer einen Intraday-Fold mit N Seeds.
    Stufe 6: 15min Bars, 20-Tage-Episoden, Curriculum Learning, Hybrid LGBM+PPO.

    Curriculum Learning: 5 Phasen mit steigendem cost_scale (0.0 -> 0.1 -> 0.3 -> 0.7 -> 1.0).
    Jede Phase verwendet n_timesteps // 5 Schritte. VecNormalize-Stats werden
    zwischen den Phasen uebertragen (Warm-Start).

    Gibt (best_model, best_val_sharpe) zurueck.
    """
    import copy
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from stable_baselines3.common.callbacks import BaseCallback

    if not _INTRADAY_OK:
        raise ImportError("intraday_env.py nicht gefunden -- Intraday-Modus nicht verfuegbar")

    if logger is None:
        logger = logging.getLogger("rl_intraday_fold")

    fold_n = fold["fold"]
    logger.info(f"[Intraday] Fold {fold_n}: Train {fold['train_start']} bis "
                f"{fold['train_end']}, Test {fold['test_start']} bis {fold['test_end']}")
    logger.info(f"  Seeds: {n_seeds}  |  Timesteps/Seed: {n_timesteps:,}  |  Device: {device}")
    logger.info(f"  Curriculum: {CURRICULUM_COST_SCALES}")

    # LightGBM-Modell laden (Hybrid-Feature)
    lgbm_model = _load_lgbm_model(logger)

    best_model  = None
    best_sharpe = -np.inf

    # Curriculum: Timesteps gleichmaessig auf Phasen verteilen
    n_stages   = len(CURRICULUM_COST_SCALES)
    stage_ts   = max(n_timesteps // n_stages, 10_000)

    for seed_i in range(n_seeds):
        seed = 42 + seed_i * 7
        logger.info(f"  [Seed {seed_i+1}/{n_seeds}] PPO Intraday Curriculum seed={seed} ...")

        model    = None
        vec_norm = None

        # ── Curriculum-Phasen ─────────────────────────────────────────────────
        for stage_i, cost_scale in enumerate(CURRICULUM_COST_SCALES):
            logger.info(f"    [Phase {stage_i+1}/{n_stages}] cost_scale={cost_scale}  "
                        f"steps={stage_ts:,}")

            def make_stage_env(s=seed, cs=cost_scale, lm=lgbm_model, fi=fold_n - 1):
                return IntradayTradingEnv(
                    intraday_bars   = intraday_bars,
                    daily_features  = daily_features,
                    tickers         = tickers,
                    initial_capital = initial_capital,
                    episode_days    = 20,
                    asset_class_map = asset_class_map or {},
                    train_start     = fold["train_start"],
                    train_end       = fold["train_end"],
                    seed            = s,
                    cost_scale      = cs,
                    lgbm_model      = lm,
                    lgbm_fold_idx   = fi,
                )

            new_vec_env  = DummyVecEnv([make_stage_env] * INTRADAY_N_ENVS)
            new_vec_norm = VecNormalize(
                new_vec_env, norm_obs=True, norm_reward=True,
                clip_obs=10.0, clip_reward=10.0,
            )

            # VecNormalize-Stats aus vorheriger Phase uebertragen (Warm-Start)
            if vec_norm is not None:
                new_vec_norm.obs_rms = copy.deepcopy(vec_norm.obs_rms)
                new_vec_norm.ret_rms = copy.deepcopy(vec_norm.ret_rms)
                vec_norm.close()

            # Entropy-Decay pro Phase: start_coef=0.05, end_coef=0.015
            class EntropyDecayCallback(BaseCallback):
                def __init__(self, start_coef=0.05, end_coef=0.015, total_steps=stage_ts):
                    super().__init__()
                    self._start = start_coef
                    self._end   = end_coef
                    self._total = max(total_steps, 1)

                def _on_step(self) -> bool:
                    progress = min(self.num_timesteps / self._total, 1.0)
                    self.model.ent_coef = self._start + (self._end - self._start) * progress
                    return True

            if model is None:
                # PPO erst in Phase 1 initialisieren
                hp = INTRADAY_PPO_HYPERPARAMS.copy()
                model = PPO(
                    "MlpPolicy",
                    new_vec_norm,
                    verbose=0,
                    seed=seed,
                    device=device,
                    **hp,
                )
            else:
                # Folge-Phasen: Env tauschen, Gewichte behalten
                model.set_env(new_vec_norm)

            vec_norm = new_vec_norm

            try:
                model.learn(
                    total_timesteps     = stage_ts,
                    callback            = [EntropyDecayCallback()],
                    progress_bar        = False,
                    reset_num_timesteps = (stage_i == 0),
                )
            except Exception as e:
                logger.warning(f"    [Phase {stage_i+1}] Fehler: {e}")
                break

        # Validation-Sharpe: Intraday-Env im Validierungszeitraum (volle Kosten)
        val_sharpe = 0.0
        try:
            def make_val_env(lm=lgbm_model, fi=fold_n - 1):
                return IntradayTradingEnv(
                    intraday_bars   = intraday_bars,
                    daily_features  = daily_features,
                    tickers         = tickers,
                    initial_capital = initial_capital,
                    episode_days    = 20,
                    asset_class_map = asset_class_map or {},
                    train_start     = fold["val_start"],
                    train_end       = fold["train_end"],
                    cost_scale      = 1.0,  # Volle Kosten fuer Validation
                    lgbm_model      = lm,
                    lgbm_fold_idx   = fi,
                )

            val_vec = DummyVecEnv([make_val_env])
            val_norm = VecNormalize(val_vec, norm_obs=True, norm_reward=False,
                                    clip_obs=10.0)
            val_norm.obs_rms  = vec_norm.obs_rms
            val_norm.ret_rms  = vec_norm.ret_rms
            val_norm.training = False

            # 6 Episoden × 20 Tage = 120 Tage stabile Sharpe-Schaetzung
            all_rets: List[float] = []
            for _ep in range(6):
                obs  = val_norm.reset()
                done = [False]
                eq0  = initial_capital
                ep_equity: List[float] = [eq0]

                while not done[0]:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, _, done, infos = val_norm.step(action)
                    eq = infos[0].get("equity", ep_equity[-1])
                    ep_equity.append(eq)

                eq_arr = np.maximum(np.array(ep_equity, dtype=float), 1.0)
                all_rets.extend((np.diff(eq_arr) / eq_arr[:-1]).tolist())

            val_norm.close()

            rets = np.array([r for r in all_rets if np.isfinite(r)], dtype=float)
            if len(rets) >= 50 and rets.std() > 1e-9:
                # Annualisieren: ~26 Bars/Tag (15min) * 252 Tage = 6552 Bars/Jahr
                val_sharpe = float(np.clip(
                    rets.mean() / rets.std() * np.sqrt(6_552), -10.0, 10.0
                ))
                logger.info(f"  [Seed {seed_i+1}] Val-Diagnostik: "
                            f"mean_ret={rets.mean()*100:.4f}%  "
                            f"std={rets.std()*100:.4f}%  "
                            f"n_rets={len(rets)}")
            else:
                logger.info(f"  [Seed {seed_i+1}] Val-Diagnostik: "
                            f"std≤1e-9 oder n<50 -> HOLD-Agent (keine Trades)")
        except Exception as e:
            logger.warning(f"  [Seed {seed_i+1}] Val-Sharpe Intraday Fehler: {e}")

        logger.info(f"  [Seed {seed_i+1}] Val-Sharpe (Intraday): {val_sharpe:.3f}")

        if val_sharpe > best_sharpe:
            best_sharpe = val_sharpe
            best_model  = model
            norm_path = MODELS_DIR / f"rl_intraday_vecnorm_fold_{fold_n}.pkl"
            vec_norm.save(str(norm_path))

        vec_norm.close()

    logger.info(f"  Fold {fold_n}: Bestes Val-Sharpe (Intraday) = {best_sharpe:.3f}")

    if best_model is not None:
        model_path = MODELS_DIR / f"rl_intraday_fold_{fold_n}"
        best_model.save(str(model_path))
        logger.info(f"  Intraday-Modell gespeichert: {model_path}.zip")

    return best_model, best_sharpe


# ── CLI ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="RL Walk-Forward Training (PPO)"
    )
    parser.add_argument("--tickers", nargs="*",
                        help="Ticker-Liste")
    parser.add_argument("--start",   default="2016-01-01")
    parser.add_argument("--end",     default=date.today().strftime("%Y-%m-%d"))
    parser.add_argument("--capital", type=float, default=10_000.0)
    parser.add_argument("--n-timesteps", type=int, default=DEFAULT_N_TIMESTEPS)
    parser.add_argument("--n-seeds",     type=int, default=DEFAULT_N_SEEDS)
    parser.add_argument("--log-file",    default=None,
                        help="Haupt-Log-Datei (Standard: logs/rl_main.log)")
    parser.add_argument("--quiet",       action="store_true")
    parser.add_argument("--multi-asset", action="store_true",
                        help="Multi-Asset Modus: Futures + Forex + Crypto einbeziehen")
    parser.add_argument("--quick",       action="store_true",
                        help="Schnelltest: 100k Timesteps, 2 Seeds")
    parser.add_argument("--asset-report", action="store_true",
                        help="Performance-Report pro Asset-Klasse")
    parser.add_argument("--intraday", action="store_true",
                        help="Intraday-Modus: 15min Bars, 20-Tage-Episoden, Curriculum+Hybrid")
    parser.add_argument("--device", default="auto",
                        choices=["auto", "cuda", "cpu"],
                        help="PyTorch Device: auto (GPU wenn vorhanden), cuda, cpu. "
                             "Fuer Colab GPU: --device cuda")
    parser.add_argument("--folds", nargs="*", type=int, default=None,
                        help="Nur diese kanonischen Folds (1=Train 2016-18/Test 2019 ... "
                             "8=Train 2023-25/Test 2026) trainieren/simulieren")
    parser.add_argument("--simulate-only", action="store_true",
                        help="Kein Training: gespeicherte Modelle + VecNormalize-Stats "
                             "laden und Testzeitraum simulieren")
    parser.add_argument("--keep-all-seeds", action="store_true",
                        help="Jedes Seed-Modell zusaetzlich als *_seedK sichern "
                             "(OOS-Streuung ueber Seeds pruefbar)")
    args = parser.parse_args()

    # --quick: Override Timesteps und Seeds
    if args.quick:
        args.n_timesteps = 100_000
        args.n_seeds     = 2
    elif args.intraday:
        # Intraday Colab-Volltraining: 2M Steps × 1 Seed (GPU ~4-6h)
        # CPU-Training: 500k Steps realistisch
        # Nutzer kann --n-timesteps / --n-seeds explizit ueberschreiben
        if args.n_timesteps == DEFAULT_N_TIMESTEPS:   # nicht explizit gesetzt
            args.n_timesteps = 2_000_000
        if args.n_seeds == DEFAULT_N_SEEDS:           # nicht explizit gesetzt
            args.n_seeds = 1

    polygon_key = os.getenv("POLYGON_API_KEY", "")
    if not polygon_key:
        _safe_print("FEHLER: POLYGON_API_KEY nicht gesetzt (.env Datei?)")
        sys.exit(1)

    from backtest_ml import DEFAULT_WATCHLIST
    tickers = [t.upper() for t in args.tickers] if args.tickers else DEFAULT_WATCHLIST
    # SH/SQQQ: Inverse ETFs mit haeufigen Reverse Splits -> korrupte Intraday-Daten
    # Im Intraday-Modus nicht benutzen; Daily-Modus ist nicht betroffen (adjusted prices)
    if not args.intraday:
        for inv in ["SH", "SQQQ"]:
            if inv not in tickers:
                tickers.append(inv)

    verbose = not args.quiet
    start_year = int(args.start[:4])
    end_year   = int(args.end[:4])

    _safe_print("\n" + "=" * 66)
    _safe_print("  GAMEBREAKING RL-BACKTEST (Phase 3.0 -- PPO Walk-Forward)")
    _safe_print(f"  Zeitraum: {args.start} bis {args.end}")
    _safe_print(f"  Ticker:   {len(tickers)}")
    _safe_print(f"  Seeds:    {args.n_seeds}  |  Timesteps: {args.n_timesteps:,}")
    _safe_print("=" * 66)

    # Daten laden
    _safe_print("\n[1/4] Bars laden ...")
    ticker_bars, market_bars = load_all_bars(
        tickers, args.start, args.end, polygon_key, verbose
    )

    if not ticker_bars:
        _safe_print("FEHLER: Keine Bars geladen.")
        sys.exit(1)

    # Multi-Asset Modus (Stufe 5)
    all_bars        = ticker_bars
    all_tickers     = tickers
    cross_df        = None
    asset_class_map = {}

    if args.multi_asset:
        _safe_print("\n[1b/4] Multi-Asset Daten laden ...")
        try:
            from multi_asset_data import (
                MultiAssetDataLoader, ASSET_CLASS_MAP as MA_CLASS_MAP
            )
            loader  = MultiAssetDataLoader()
            ma_bars = loader.load_all(args.start, args.end)

            if ma_bars:
                all_bars    = {**ticker_bars, **ma_bars}
                all_tickers = tickers + [s for s in ma_bars if s not in tickers]
                asset_class_map = dict(MA_CLASS_MAP)
                _safe_print(f"  Multi-Asset: {len(ma_bars)} zusaetzliche Symbole geladen")

                cross_df = loader.compute_cross_asset_features(all_bars)
                _safe_print(f"  Cross-Asset Features: {list(cross_df.columns)}")
            else:
                _safe_print("  WARN: Keine Multi-Asset Daten -> weiter ohne")
        except Exception as e:
            _safe_print(f"  WARN: Multi-Asset Laden fehlgeschlagen: {e} -> weiter ohne")
            import traceback as _tb
            _tb.print_exc()

    # Regime Detection
    # Bei --folds: HMM nur bis zum fruehesten Test-Start der gewaehlten Folds
    # fitten (sonst sieht der Regime-Detektor den Testzeitraum -> Lookahead).
    # Beim Voll-Lauf ueber alle Folds bleibt das bisherige Verhalten (Fit auf
    # der ganzen Historie) -- bekannter Leak, siehe honest_eval_report.md.
    _safe_print("\n[2/4] Regime Detection ...")
    regime_df = None
    regime_fit_end: Optional[date] = None
    if args.folds:
        sel = [f for f in get_wf_folds(min(CANONICAL_START_YEAR, start_year), end_year,
                                       anchor_year=CANONICAL_START_YEAR)
               if f["fold"] in set(args.folds)]
        if sel:
            regime_fit_end = min(f["test_start"] for f in sel)
            _safe_print(f"  Regime-Fit nur mit Daten vor {regime_fit_end} (kein Lookahead)")

    def _cut(bars: Dict, end: Optional[date]) -> Dict:
        if end is None:
            return bars
        out = {}
        for s, df in bars.items():
            idx = pd.to_datetime(df.index)
            if idx.tz is not None:                 # Polygon/yfinance: UTC-Index
                idx = idx.tz_convert(None)
            d = df[idx.normalize() < pd.Timestamp(end)]
            if len(d) > 60:
                out[s] = d
        return out

    try:
        if args.multi_asset and asset_class_map:
            rd = CrossAssetRegimeDetector(n_states=4, random_state=42)
        else:
            rd = RegimeDetector(n_states=4, random_state=42)
        rd.fit(_cut(market_bars, regime_fit_end), _cut(ticker_bars, regime_fit_end),
               verbose=verbose)
        regime_df = rd.predict(market_bars, ticker_bars)
    except Exception as e:
        _safe_print(f"  WARN: Regime-Detektor: {e} -> weiter ohne")

    # Feature Engineering
    _safe_print("\n[3/4] Feature Engineering ...")
    feature_df = build_features(
        all_bars if args.multi_asset else ticker_bars,
        market_bars,
        regime_df=regime_df,
        verbose=verbose,
        cross_asset_df=cross_df,
        asset_class_map=asset_class_map if asset_class_map else None,
    )
    if feature_df.empty:
        _safe_print("FEHLER: Keine Features.")
        sys.exit(1)

    # Stufe 5: Forecast-Features injizieren
    if args.multi_asset:
        try:
            feature_df = inject_forecast_features(feature_df)
            _safe_print("  Forecast-Features injiziert")
        except Exception as e:
            _safe_print(f"  WARN: inject_forecast_features: {e}")

    # ── Intraday-Modus (Stufe 5.1) ────────────────────────────────────────────
    if args.intraday:
        if not _INTRADAY_OK:
            _safe_print("[FEHLER] intraday_data.py / intraday_env.py nicht gefunden.")
            sys.exit(1)

        _safe_print("\n[Intraday] Lade 5min/15min Bars ...")
        intraday_loader = IntradayDataLoader()

        ma_bars_for_intraday = {}
        if args.multi_asset:
            try:
                ma_bars_for_intraday = ma_bars  # type: ignore[name-defined]
            except NameError:
                pass

        intraday_bars = intraday_loader.load_all_intraday(
            ticker_bars_daily  = ticker_bars,
            multi_asset_symbols = list(ma_bars_for_intraday.keys()),
            start              = args.start,
            end                = args.end,
        )

        n_loaded = sum(1 for df in intraday_bars.values() if not df.empty)
        _safe_print(f"[Intraday] {n_loaded}/{len(intraday_bars)} Symbole mit "
                    f"Intraday-Daten geladen.")

        # Intraday: nur User-spezifizierte Tickers (nicht Multi-Asset-Erweiterung)
        # Cross-Asset Features kommen bereits als taeglich berechnete Spalten im
        # Obs-Vektor -- separate Ticker-Slots fuer Futures/Forex/Crypto wuerden
        # obs_dim=918 erzeugen und das Lernen mit 200k Steps verhindern.
        #
        # Meme-Stocks ausschliessen: GME (+35-77% an einzelnen Tagen Mai 2024)
        # loest Bankruptcy-Schutz in ~30 Bars aus (statt 390) und zerstoert
        # das Lern-Signal komplett. Diese Stocks sind fuer Intraday-RL ungeeignet.
        INTRADAY_MEME_EXCLUDE = {"GME", "AMC", "BBBY", "SPCE", "CLOV", "WISH"}
        intraday_tickers = [t for t in tickers
                            if t in intraday_bars
                            and not intraday_bars[t].empty
                            and t not in INTRADAY_MEME_EXCLUDE]
        excluded_meme = [t for t in tickers if t in INTRADAY_MEME_EXCLUDE]
        if excluded_meme:
            _safe_print(f"[Intraday] Meme-Stock-Filter: {excluded_meme} aus "
                        f"Training ausgeschlossen (extreme Volatilitaet).")

        if not intraday_tickers:
            _safe_print("[Intraday] FEHLER: Keine Intraday-Daten fuer die "
                        "angegebenen Tickers gefunden. Abbruch.")
            sys.exit(1)

        # obs_dim = n_tickers * (N_FEATURES_TOTAL(28) + N_PORTFOLIO_FEATS(5)) + N_GLOBAL_FEATS(3)
        #         = n_tickers * 33 + 3
        obs_dim_intraday = len(intraday_tickers) * 33 + 3
        _safe_print(f"[Intraday] Aktive Tickers: {intraday_tickers} "
                    f"(obs_dim={obs_dim_intraday}, 15min, 20d-Episoden, Curriculum, Hybrid)")
        _safe_print(f"[Intraday] Device: {args.device}  |  "
                    f"Curriculum-Phasen: {CURRICULUM_COST_SCALES}")

        # Feature-Dict pro Symbol aufbauen
        daily_feats_by_sym = {
            sym: feature_df[feature_df["symbol"] == sym].copy()
            for sym in intraday_tickers
            if sym in feature_df["symbol"].values
        }

        # Walk-Forward-Folds: kuerzere Fenster (9M Train / 3M Test) fuer Intraday
        folds = get_intraday_wf_folds(args.start, args.end)

        _safe_print(f"\n[Intraday] Walk-Forward Training: {len(folds)} Folds ...")
        for fold in folds:
            fold_logger = _setup_logger(
                fold["fold"],
                LOGS_DIR / f"rl_intraday_fold_{fold['fold']}.log",
            )
            try:
                model, val_sharpe = train_fold_intraday(
                    fold            = fold,
                    intraday_bars   = intraday_bars,
                    daily_features  = daily_feats_by_sym,
                    tickers         = intraday_tickers,
                    n_timesteps     = args.n_timesteps,
                    n_seeds         = args.n_seeds,
                    initial_capital = args.capital,
                    asset_class_map = asset_class_map if args.multi_asset else {},
                    logger          = fold_logger,
                    device          = args.device,
                )
                _safe_print(f"  [Intraday] Fold {fold['fold']} abgeschlossen. "
                            f"Val-Sharpe={val_sharpe:.3f}")
            except Exception as e:
                _safe_print(f"  [Intraday] Fold {fold['fold']} Fehler: {e}")
                traceback.print_exc()

        _safe_print("\n[Intraday] Training abgeschlossen.")
        sys.exit(0)
    # ── Ende Intraday-Modus ───────────────────────────────────────────────────

    # Walk-Forward RL Training
    _safe_print("\n[4/4] Walk-Forward RL Training ...")
    available_tickers = [t for t in all_tickers if t in all_bars]

    # MultiTickerTradingEnv mit asset_class_map (Stufe 5)
    _env_asset_class_map = asset_class_map if asset_class_map else None

    wf_rl = WalkForwardRL(
        tickers         = available_tickers,
        feature_df      = feature_df,
        ticker_bars     = all_bars,
        start_year      = start_year,
        end_year        = end_year,
        initial_capital = args.capital,
        n_timesteps     = args.n_timesteps,
        n_seeds         = args.n_seeds,
        verbose         = verbose,
        asset_class_map = _env_asset_class_map,
        fold_numbers    = args.folds,
        simulate_only   = args.simulate_only,
        keep_all_seeds  = args.keep_all_seeds,
    )
    if not wf_rl.folds:
        _safe_print(f"FEHLER: keine Folds ausgewaehlt (--folds {args.folds}, Ende {end_year})")
        sys.exit(1)

    try:
        report = wf_rl.run()
    except KeyboardInterrupt:
        _safe_print("\n  [RL] Training unterbrochen. Bisherige Modelle gespeichert.")
        return
    except Exception as e:
        _safe_print(f"FEHLER: {e}")
        traceback.print_exc()
        sys.exit(1)

    # Zusammenfassung
    _safe_print("\n" + "=" * 66)
    _safe_print("  RL WALK-FORWARD ERGEBNIS")
    _safe_print("=" * 66)
    for fr in report.get("fold_reports", []):
        vs = fr.get("val_sharpe")
        vs_s = f"{vs:>6.3f}" if isinstance(vs, (int, float)) else "   n/a"
        _safe_print(
            f"  Fold {fr['fold']:>2}  {fr['test_start']}  "
            f"Val-Sharpe={vs_s}  "
            f"OOS-Sharpe={fr['oos_sharpe']:>6.3f}  "
            f"Final=${fr['final_equity']:>9.2f}  "
            f"VecNorm={'ja' if fr.get('vecnorm') else 'NEIN'}"
        )
    _safe_print("=" * 66)
    _safe_print(f"\n  Modelle: {MODELS_DIR}/rl_agent_fold_*.zip")
    _safe_print(f"  Logs:    {LOGS_DIR}/rl_training_fold_*.log")
    _safe_print(f"  Report:  {RESULTS_DIR}/rl_report.json\n")

    # Asset-Report (Stufe 5)
    if args.asset_report and asset_class_map:
        try:
            all_trades = []
            for entry in report.get("equity_log", []):
                # equity_log enthaelt keine Trade-Details -- nutze fold_reports als Proxy
                pass
            # Wenn keine Trade-Details: erstelle synthetische Zusammenfassung
            # aus den OOS-Equity-Kurven je Symbol
            if all_trades:
                _report_per_asset_class(all_trades, asset_class_map)
            else:
                _safe_print("\n  [Asset-Report] Keine Trade-Details verfuegbar "
                            "(equity_log enthaelt keine per-Trade-Daten)")
        except Exception as e:
            _safe_print(f"  [Asset-Report] Fehler: {e}")


if __name__ == "__main__":
    main()
