# Manuscript use: Table 1; Table S3; Figure 2; Table S4 for peak-shape validation.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.
"""
QSRR pipeline v10.2: incremental optimization on existing v10.1 results
================================================

Key design decisions confirmed with the user:
1. RT_data.csv only: model building, LOO CV, and 15% internal test.
2. RT_descriptors_final.csv: actual complex-sample application only; never used for tuning,
   model selection, outlier handling, or retraining.
3. Every chromatographic column is controlled by the same gate:
      LOO CV R² >= 0.85 AND internal test R² >= 0.85
   If either metric is below 0.85, deep optimization is triggered automatically.
4. The internal test split remains 15% and is RT-stratified when possible.
5. Feature selection is performed inside each CV fold for final LOO evaluation.

Run examples:
    python qsrr_pipeline_v10_1.py --column NBA --stage auto
    python qsrr_pipeline_v10_1.py --columns C18HCE NBA FC8HL --stage auto
    python qsrr_pipeline_v10_1.py --all --stage baseline
    python qsrr_pipeline_v10_1.py --stage apply --completed-only

Optional:
    python plot_only_v10.py
"""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)


import argparse
import gc
import json
import logging
import os
import pickle
import sys
import time
import traceback
import warnings
from dataclasses import dataclass, asdict
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import boxcox as scipy_boxcox_transform, inv_boxcox
from scipy.stats import boxcox as scipy_boxcox_fit

from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.feature_selection import RFE, f_regression, mutual_info_regression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, Matern, RBF, WhiteKernel
from sklearn.impute import KNNImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge, ElasticNet, ElasticNetCV, HuberRegressor, LassoCV, Ridge
from sklearn.metrics import max_error, mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.model_selection import KFold, LeaveOneOut, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.svm import NuSVR, SVR

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False

from qsrr_config import (
    BASELINE_PREPROCESS_GRID,
    BASELINE_SHORTLIST_SIZE,
    DEEP_PREPROCESS_GRID,
    DEEP_SHORTLIST_SIZE,
    FIG_FORMATS,
    MAX_BASELINE_CANDIDATES,
    MAX_DEEP_CANDIDATES,
    MODEL_SELECTION_WEIGHTS,
    OUTPUT_DIR,
    NEAR_MISS_MAX_CANDIDATES,
    NEAR_MISS_SHORTLIST_SIZE,
    NEAR_MISS_PREPROCESS_GRID,
    STABILITY_RESCUE_MAX_CANDIDATES,
    STABILITY_RESCUE_SHORTLIST_SIZE,
    STABILITY_RESCUE_PREPROCESS_GRID,
    ENSEMBLE_TOP_K_VALUES,
    ENSEMBLE_WEIGHTING_MODES,
    LOW_R2_FLOOR,
    R2_THRESHOLD,
    RANDOM_STATE,
    REAL_SAMPLE_FILE,
    RESCUE_PREPROCESS_GRID,
    RT_COL_MAPPING,
    RUN_DEEP_FOR_PASSED_COLUMNS,
    SAVE_CANDIDATE_DETAILS,
    SCREEN_CV_FOLDS,
    TEST_SIZE,
    TRAIN_DATA_FILE,
)
from qsrr_visualization import QSRRVisualizer

warnings.filterwarnings("ignore")


# -----------------------------------------------------------------------------
# I/O and utilities
# -----------------------------------------------------------------------------

def setup_logger(output_dir: Path) -> logging.Logger:
    (output_dir / "logs").mkdir(parents=True, exist_ok=True)
    logfile = output_dir / "logs" / f"pipeline_v10_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(logfile, encoding="utf-8")],
        force=True,
    )
    logger = logging.getLogger("QSRR_v10")
    logger.info("Log file: %s", logfile)
    return logger


def load_csv(filepath: str | Path) -> pd.DataFrame:
    filepath = Path(filepath)
    for enc in ["utf-8", "utf-8-sig", "gbk", "latin1"]:
        try:
            return pd.read_csv(filepath, encoding=enc)
        except Exception:
            continue
    raise ValueError(f"Unable to read CSV file: {filepath}")


def safe_col_tag(rt_col: str) -> str:
    return rt_col.replace("RT ", "").replace(" ", "_").replace("/", "_").replace("\\", "_")


def get_rt_cols(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if str(c).startswith("RT ")]


def get_feature_cols(df: pd.DataFrame, exclude_rt_cols: Sequence[str]) -> List[str]:
    exclude = set(exclude_rt_cols)
    cols = []
    blocked = {"smiles", "name", "id", "compound", "cas", "formula", "inchikey"}
    for col in df.columns:
        c_low = str(col).lower()
        if col in exclude:
            continue
        if c_low.startswith("no.") or c_low in blocked:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def get_compound_ids(df: pd.DataFrame) -> np.ndarray:
    for c in ["NO.QSRR", "No.", "NO.", "ID", "Name", "Compound"]:
        if c in df.columns:
            return df[c].values
    return np.arange(1, len(df) + 1)


def make_stratified_internal_split(y: np.ndarray, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE):
    """Continuous-y stratified 15% split based on RT quantile bins.

    Falls back to ordinary random split if stratification is not feasible.
    """
    n = len(y)
    idx = np.arange(n)
    y_series = pd.Series(y)
    n_test = max(2, int(round(n * test_size)))
    # Keep enough bins while ensuring each bin has at least two samples whenever possible.
    q = min(5, max(2, n_test))
    try:
        bins = pd.qcut(y_series.rank(method="first"), q=q, labels=False, duplicates="drop")
        counts = bins.value_counts()
        if bins.nunique() >= 2 and counts.min() >= 2:
            return train_test_split(idx, test_size=test_size, random_state=random_state, stratify=bins)
    except Exception:
        pass
    return train_test_split(idx, test_size=test_size, random_state=random_state)


def metrics_dict(y_true: Sequence[float], y_pred: Sequence[float]) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]
    eps = 1e-10
    if len(yt) == 0:
        return {"n": 0, "r2": np.nan, "rmse": np.nan, "mae": np.nan, "mape": np.nan,
                "pearson_r": np.nan, "spearman_r": np.nan, "max_error": np.nan, "median_ae": np.nan}
    if len(yt) < 2:
        r2 = np.nan
        pearson_r = np.nan
        spearman_r = np.nan
    else:
        r2 = r2_score(yt, yp)
        pearson_r = stats.pearsonr(yt, yp)[0] if np.std(yt) > 0 and np.std(yp) > 0 else np.nan
        spearman_r = stats.spearmanr(yt, yp)[0] if np.std(yt) > 0 and np.std(yp) > 0 else np.nan
    return {
        "n": int(len(yt)),
        "r2": float(r2),
        "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
        "mae": float(mean_absolute_error(yt, yp)),
        "mape": float(np.mean(np.abs((yt - yp) / (yt + eps))) * 100),
        "pearson_r": float(pearson_r) if np.isfinite(pearson_r) else np.nan,
        "spearman_r": float(spearman_r) if np.isfinite(spearman_r) else np.nan,
        "max_error": float(max_error(yt, yp)) if len(yt) else np.nan,
        "median_ae": float(median_absolute_error(yt, yp)) if len(yt) else np.nan,
    }


def selection_score(loo_r2: float, test_r2: float) -> float:
    if not np.isfinite(loo_r2):
        loo_r2 = -10.0
    if not np.isfinite(test_r2):
        test_r2 = -10.0
    return (
        MODEL_SELECTION_WEIGHTS["loo_cv_r2"] * loo_r2
        + MODEL_SELECTION_WEIGHTS["internal_test_r2"] * test_r2
        - MODEL_SELECTION_WEIGHTS["gap_penalty"] * abs(loo_r2 - test_r2)
    )


# -----------------------------------------------------------------------------
# Target transformation
# -----------------------------------------------------------------------------

@dataclass
class TargetTransformerState:
    method: str
    lam: Optional[float] = None
    shift: float = 0.0
    power_transformer: Any = None


def fit_target_transform(y: np.ndarray, method: str) -> Tuple[np.ndarray, TargetTransformerState]:
    y = np.asarray(y, dtype=float).ravel()
    state = TargetTransformerState(method=method)
    if method == "none":
        return y.copy(), state
    if method == "sqrt":
        min_y = float(np.nanmin(y))
        if min_y < 0:
            state.shift = -min_y + 1e-6
        return np.sqrt(np.maximum(y + state.shift, 0)), state
    if method == "log1p":
        min_y = float(np.nanmin(y))
        if min_y <= -1:
            state.shift = -min_y + 1e-6
        return np.log1p(y + state.shift), state
    if method == "boxcox":
        min_y = float(np.nanmin(y))
        state.shift = -min_y + 1e-3 if min_y <= 0 else 0.0
        yt, lam = scipy_boxcox_fit(y + state.shift)
        state.lam = float(lam)
        return np.asarray(yt, dtype=float), state
    if method == "yeo_johnson":
        pt = PowerTransformer(method="yeo-johnson")
        yt = pt.fit_transform(y.reshape(-1, 1)).ravel()
        state.power_transformer = pt
        return yt, state
    raise ValueError(f"Unknown target transform: {method}")


def transform_target(y: np.ndarray, state: TargetTransformerState) -> np.ndarray:
    y = np.asarray(y, dtype=float).ravel()
    method = state.method
    if method == "none":
        return y.copy()
    if method == "sqrt":
        return np.sqrt(np.maximum(y + state.shift, 0))
    if method == "log1p":
        return np.log1p(y + state.shift)
    if method == "boxcox":
        return scipy_boxcox_transform(y + state.shift, state.lam)
    if method == "yeo_johnson":
        return state.power_transformer.transform(y.reshape(-1, 1)).ravel()
    raise ValueError(method)


def inverse_target(yt: np.ndarray, state: TargetTransformerState) -> np.ndarray:
    yt = np.asarray(yt, dtype=float).ravel()
    method = state.method
    if method == "none":
        return yt.copy()
    if method == "sqrt":
        return yt ** 2 - state.shift
    if method == "log1p":
        return np.expm1(yt) - state.shift
    if method == "boxcox":
        return inv_boxcox(yt, state.lam) - state.shift
    if method == "yeo_johnson":
        return state.power_transformer.inverse_transform(yt.reshape(-1, 1)).ravel()
    raise ValueError(method)


# -----------------------------------------------------------------------------
# Candidate specs and model definitions
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class CandidateSpec:
    candidate_id: str
    stage: str
    model_name: str
    estimator: Any
    model_params: Dict[str, Any]
    n_features: int
    corr_threshold: float
    feature_selection: str
    target_transform: str

    def short_id(self) -> str:
        return (
            f"{self.stage}|{self.model_name}|nf{self.n_features}|ct{self.corr_threshold}|"
            f"fs{self.feature_selection}|yt{self.target_transform}"
        )


def model_space(stage: str) -> Dict[str, Tuple[Any, Dict[str, List[Any]]]]:
    """Model grids. Keep baseline compact; deep/rescue adds robust/nonlinear options.

    v10.2 adds incremental-only stages:
    - near_miss: moderate local refinement for columns already close to the 0.85 gate.
    - stability_rescue: low-dimensional robust search for columns with low LOO stability.
    """
    common = {
        "Ridge": (Ridge(), {"alpha": [0.05, 0.1, 0.5, 1, 5, 10, 50, 100]}),
        "BayesianRidge": (BayesianRidge(), {"alpha_1": [1e-7, 1e-6, 1e-5], "lambda_1": [1e-7, 1e-6, 1e-5]}),
        "PLS": (PLSRegression(), {"n_components": [2, 3, 4, 5, 6, 8]}),
        "SVR_RBF": (SVR(kernel="rbf"), {"C": [1, 5, 10, 50, 100, 300], "gamma": ["scale", 0.005, 0.01, 0.03, 0.1], "epsilon": [0.001, 0.01, 0.05, 0.1]}),
        "GradientBoosting": (GradientBoostingRegressor(random_state=RANDOM_STATE), {
            "n_estimators": [100, 200], "learning_rate": [0.02, 0.05, 0.1], "max_depth": [2, 3], "subsample": [0.8, 1.0]
        }),
        "ExtraTrees": (ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=-1), {
            "n_estimators": [200, 400], "max_depth": [4, 6, 8, None], "min_samples_split": [2, 4]
        }),
    }
    if stage == "baseline":
        return common

    if stage == "near_miss":
        near = {
            "Ridge": (Ridge(), {"alpha": [0.01, 0.03, 0.05, 0.1, 0.3, 0.5, 1, 3, 5, 10, 30, 50, 100]}),
            "BayesianRidge": (BayesianRidge(), {"alpha_1": [1e-8, 1e-7, 1e-6, 1e-5], "lambda_1": [1e-8, 1e-7, 1e-6, 1e-5]}),
            "PLS": (PLSRegression(), {"n_components": [2, 3, 4, 5, 6, 7, 8]}),
            "SVR_RBF": (SVR(kernel="rbf"), {"C": [5, 10, 20, 50, 100, 200, 300, 500], "gamma": ["scale", 0.003, 0.005, 0.01, 0.02, 0.03, 0.05], "epsilon": [0.001, 0.003, 0.005, 0.01, 0.03, 0.05]}),
            "NuSVR": (NuSVR(kernel="rbf"), {"C": [5, 10, 20, 50, 100, 200, 300], "nu": [0.2, 0.3, 0.4, 0.5, 0.6], "gamma": ["scale", 0.003, 0.005, 0.01, 0.02, 0.05]}),
            "ElasticNet": (ElasticNet(max_iter=30000, random_state=RANDOM_STATE), {"alpha": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3], "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]}),
            "Huber": (HuberRegressor(max_iter=1000), {"epsilon": [1.1, 1.2, 1.35, 1.5], "alpha": [0.0001, 0.001, 0.01]}),
            "ExtraTrees": (ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=-1), {"n_estimators": [300, 500], "max_depth": [4, 6, 8, None], "min_samples_split": [2, 3, 4]}),
            "GP_Matern": (GaussianProcessRegressor(
                kernel=C(1.0, (1e-4, 1e4)) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(1e-5, (1e-10, 1e-1)),
                normalize_y=True, n_restarts_optimizer=5, random_state=RANDOM_STATE
            ), {}),
        }
        return near

    if stage == "stability_rescue":
        stable = {
            "Ridge": (Ridge(), {"alpha": [0.05, 0.1, 0.3, 0.5, 1, 3, 5, 10, 30, 50, 100, 300]}),
            "BayesianRidge": (BayesianRidge(), {"alpha_1": [1e-8, 1e-7, 1e-6, 1e-5], "lambda_1": [1e-8, 1e-7, 1e-6, 1e-5]}),
            "PLS": (PLSRegression(), {"n_components": [2, 3, 4, 5, 6]}),
            "ElasticNet": (ElasticNet(max_iter=30000, random_state=RANDOM_STATE), {"alpha": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0], "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]}),
            "Huber": (HuberRegressor(max_iter=1000), {"epsilon": [1.1, 1.2, 1.35, 1.5, 1.75], "alpha": [0.0001, 0.001, 0.01, 0.1]}),
            "SVR_RBF": (SVR(kernel="rbf"), {"C": [1, 5, 10, 20, 50, 100, 200], "gamma": ["scale", 0.003, 0.005, 0.01, 0.02, 0.05], "epsilon": [0.001, 0.005, 0.01, 0.03, 0.05, 0.1]}),
            "NuSVR": (NuSVR(kernel="rbf"), {"C": [1, 5, 10, 20, 50, 100], "nu": [0.2, 0.3, 0.4, 0.5, 0.6], "gamma": ["scale", 0.003, 0.005, 0.01, 0.02, 0.05]}),
            "GP_Matern": (GaussianProcessRegressor(
                kernel=C(1.0, (1e-4, 1e4)) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(1e-5, (1e-10, 1e-1)),
                normalize_y=True, n_restarts_optimizer=3, random_state=RANDOM_STATE
            ), {}),
            "ExtraTrees": (ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=-1), {"n_estimators": [300, 500], "max_depth": [3, 4, 6, 8], "min_samples_split": [2, 3, 4, 5]}),
        }
        return stable

    deep = dict(common)
    deep.update({
        "ElasticNet": (ElasticNet(max_iter=30000, random_state=RANDOM_STATE), {
            "alpha": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0], "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]
        }),
        "Huber": (HuberRegressor(max_iter=1000), {"epsilon": [1.1, 1.2, 1.35, 1.5, 1.75], "alpha": [0.0001, 0.001, 0.01, 0.1]}),
        "KernelRidge_RBF": (KernelRidge(kernel="rbf"), {"alpha": [0.001, 0.01, 0.1, 1.0], "gamma": [0.001, 0.005, 0.01, 0.03, 0.1]}),
        "NuSVR": (NuSVR(kernel="rbf"), {"C": [1, 5, 10, 50, 100, 300], "nu": [0.2, 0.35, 0.5, 0.65], "gamma": ["scale", 0.005, 0.01, 0.03, 0.1]}),
        "RandomForest": (RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1), {
            "n_estimators": [200, 400], "max_depth": [4, 6, 8, None], "min_samples_split": [2, 4]
        }),
        "GP_Matern": (GaussianProcessRegressor(
            kernel=C(1.0, (1e-4, 1e4)) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(1e-5, (1e-10, 1e-1)),
            normalize_y=True, n_restarts_optimizer=5, random_state=RANDOM_STATE
        ), {}),
        "GP_RBF": (GaussianProcessRegressor(
            kernel=C(1.0, (1e-4, 1e4)) * RBF(length_scale=1.0) + WhiteKernel(1e-5, (1e-10, 1e-1)),
            normalize_y=True, n_restarts_optimizer=5, random_state=RANDOM_STATE
        ), {}),
        "MLP": (MLPRegressor(max_iter=15000, random_state=RANDOM_STATE), {
            "hidden_layer_sizes": [(50,), (100,), (50, 25)], "alpha": [0.0001, 0.001, 0.01], "activation": ["tanh", "relu"]
        }),
    })
    if HAS_XGBOOST:
        deep["XGBoost"] = (xgb.XGBRegressor(verbosity=0, random_state=RANDOM_STATE, n_jobs=-1), {
            "n_estimators": [100, 200, 400], "max_depth": [2, 3, 4], "learning_rate": [0.02, 0.05, 0.1], "subsample": [0.75, 0.9, 1.0]
        })
    if HAS_CATBOOST:
        deep["CatBoost"] = (CatBoostRegressor(verbose=False, allow_writing_files=False, random_state=RANDOM_STATE), {
            "iterations": [300, 500], "depth": [3, 4, 5], "learning_rate": [0.02, 0.05, 0.1]
        })
    return deep


def _param_product(grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    if not grid:
        return [{}]
    keys = list(grid.keys())
    return [dict(zip(keys, vals)) for vals in product(*[grid[k] for k in keys])]


def _preprocess_product(grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    keys = ["n_features", "corr_threshold", "feature_selection", "target_transform"]
    return [dict(zip(keys, vals)) for vals in product(*[grid[k] for k in keys])]


def deterministic_subsample(items: List[Any], max_n: int, seed: int = RANDOM_STATE) -> List[Any]:
    if len(items) <= max_n:
        return items
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(items), size=max_n, replace=False))
    return [items[int(i)] for i in idx]


def build_candidates(stage: str, max_candidates: int, logger: logging.Logger) -> List[CandidateSpec]:
    if stage == "baseline":
        prep_grid = BASELINE_PREPROCESS_GRID
        ms = model_space("baseline")
    elif stage == "deep":
        prep_grid = DEEP_PREPROCESS_GRID
        ms = model_space("deep")
    elif stage == "rescue":
        prep_grid = RESCUE_PREPROCESS_GRID
        ms = model_space("deep")
    elif stage == "near_miss":
        prep_grid = NEAR_MISS_PREPROCESS_GRID
        ms = model_space("near_miss")
    elif stage == "stability_rescue":
        prep_grid = STABILITY_RESCUE_PREPROCESS_GRID
        ms = model_space("stability_rescue")
    else:
        raise ValueError(stage)

    specs: List[CandidateSpec] = []
    cid = 0
    for prep in _preprocess_product(prep_grid):
        for mname, (estimator, params) in ms.items():
            for mp in _param_product(params):
                # Avoid invalid PLS candidates where n_components > n_features.
                if mname == "PLS" and mp.get("n_components", 2) > prep["n_features"]:
                    continue
                cid += 1
                specs.append(CandidateSpec(
                    candidate_id=f"{stage}_{cid:05d}", stage=stage, model_name=mname, estimator=estimator,
                    model_params=mp, n_features=int(prep["n_features"]),
                    corr_threshold=float(prep["corr_threshold"]),
                    feature_selection=str(prep["feature_selection"]),
                    target_transform=str(prep["target_transform"]),
                ))
    specs = deterministic_subsample(specs, max_candidates, seed=RANDOM_STATE + len(stage))
    logger.info("  %s candidate count after cap: %d", stage, len(specs))
    return specs


# -----------------------------------------------------------------------------
# Fold-safe preprocessing + model
# -----------------------------------------------------------------------------

class FittedQSRRModel:
    """A fold-safe, self-contained preprocessing + regression model.

    Every fit call learns imputation, scaling, correlation filtering, feature selection,
    target transformation, and final estimator only from the provided training data.
    """

    def __init__(self, spec: CandidateSpec, feature_cols: Sequence[str], logger: Optional[logging.Logger] = None):
        self.spec = spec
        self.feature_cols = list(feature_cols)
        self.logger = logger or logging.getLogger(__name__)
        self.imputer: Optional[KNNImputer] = None
        self.scaler: Optional[StandardScaler] = None
        self.kept_after_corr: List[str] = []
        self.selected_features: List[str] = []
        self.estimator = None
        self.target_state: Optional[TargetTransformerState] = None
        self.fitted_X_train_: Optional[np.ndarray] = None
        self.y_train_orig_: Optional[np.ndarray] = None

    def _prepare_X_raw(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.feature_cols].copy()
        X = X.replace([np.inf, -np.inf], np.nan)
        # If a numeric descriptor is all-NaN in a particular fold, KNNImputer can fail.
        # Fill all-NaN columns with zero before KNN; this is learned only from the fold's train data.
        return X

    def fit(self, df_train: pd.DataFrame, y_train: np.ndarray):
        y_train = np.asarray(y_train, dtype=float).ravel()
        y_trans, self.target_state = fit_target_transform(y_train, self.spec.target_transform)
        if not np.all(np.isfinite(y_trans)):
            raise ValueError("Non-finite transformed y")

        X_raw = self._prepare_X_raw(df_train)
        X_raw = X_raw.copy()
        all_nan_cols = X_raw.columns[X_raw.isna().all(axis=0)].tolist()
        if all_nan_cols:
            X_raw[all_nan_cols] = 0.0
        self.imputer = KNNImputer(n_neighbors=min(5, max(1, len(df_train) - 1)))
        X_imp = pd.DataFrame(self.imputer.fit_transform(X_raw), columns=self.feature_cols, index=df_train.index)

        self.scaler = StandardScaler()
        X_scaled = pd.DataFrame(self.scaler.fit_transform(X_imp), columns=self.feature_cols, index=df_train.index)

        self.kept_after_corr = self._remove_correlated(X_scaled, self.feature_cols, self.spec.corr_threshold)
        if len(self.kept_after_corr) < 2:
            raise ValueError("Less than two features after correlation filtering")

        n_select = min(max(2, self.spec.n_features), len(self.kept_after_corr))
        self.selected_features = self._select_features(X_scaled, self.kept_after_corr, y_trans, n_select, self.spec.feature_selection)
        if len(self.selected_features) < 2:
            raise ValueError("Less than two selected features")

        X_final = X_scaled[self.selected_features].values
        self.estimator = clone(self.spec.estimator)
        if self.spec.model_params:
            self.estimator.set_params(**self.spec.model_params)
        self.estimator.fit(X_final, y_trans)
        self.fitted_X_train_ = X_final.copy()
        self.y_train_orig_ = y_train.copy()
        return self

    def transform_X(self, df: pd.DataFrame) -> np.ndarray:
        if self.imputer is None or self.scaler is None:
            raise RuntimeError("Model is not fitted")
        X_raw = self._prepare_X_raw(df).copy()
        # Align with training columns. If columns are all missing here, KNN imputer from train still handles it.
        X_imp = pd.DataFrame(self.imputer.transform(X_raw), columns=self.feature_cols, index=df.index)
        X_scaled = pd.DataFrame(self.scaler.transform(X_imp), columns=self.feature_cols, index=df.index)
        return X_scaled[self.selected_features].values

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = self.transform_X(df)
        yp_trans = self.estimator.predict(X)
        yp_trans = np.asarray(yp_trans).ravel()
        return inverse_target(yp_trans, self.target_state)

    @staticmethod
    def _remove_correlated(df: pd.DataFrame, cols: Sequence[str], threshold: float) -> List[str]:
        cols = list(cols)
        if threshold >= 1.0 or len(cols) < 2:
            return cols
        corr = df[cols].corr().abs().replace([np.inf, -np.inf], np.nan).fillna(0.0)
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        to_drop = [c for c in upper.columns if any(upper[c] > threshold)]
        kept = [c for c in cols if c not in to_drop]
        return kept

    def _select_features(self, df: pd.DataFrame, cols: Sequence[str], y: np.ndarray, n_features: int, method: str) -> List[str]:
        cols = list(cols)
        if len(cols) <= n_features:
            return cols
        X = df[cols].values
        n_select = max(2, min(n_features, len(cols)))

        if method == "f_regression":
            f_scores, _ = f_regression(X, y)
            f_scores = np.nan_to_num(f_scores, nan=0.0, posinf=0.0, neginf=0.0)
            return pd.Series(f_scores, index=cols).nlargest(n_select).index.tolist()

        if method == "mi":
            mi = mutual_info_regression(X, y, random_state=RANDOM_STATE)
            mi = np.nan_to_num(mi, nan=0.0, posinf=0.0, neginf=0.0)
            return pd.Series(mi, index=cols).nlargest(n_select).index.tolist()

        if method == "lasso":
            try:
                lasso = LassoCV(cv=min(5, max(2, len(y) // 5)), random_state=RANDOM_STATE, max_iter=30000)
                lasso.fit(X, y)
                coef = np.abs(lasso.coef_)
                if np.sum(coef > 1e-12) >= 2:
                    return pd.Series(coef, index=cols).nlargest(n_select).index.tolist()
            except Exception:
                pass
            return self._select_features(df, cols, y, n_select, "f_regression")

        if method == "elasticnet":
            try:
                enet = ElasticNetCV(l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9], cv=min(5, max(2, len(y) // 5)),
                                    random_state=RANDOM_STATE, max_iter=30000)
                enet.fit(X, y)
                coef = np.abs(enet.coef_)
                if np.sum(coef > 1e-12) >= 2:
                    return pd.Series(coef, index=cols).nlargest(n_select).index.tolist()
            except Exception:
                pass
            return self._select_features(df, cols, y, n_select, "f_regression")

        if method == "rfe":
            try:
                base = SVR(kernel="linear", C=100, max_iter=50000)
                rfe = RFE(base, n_features_to_select=n_select, step=0.15)
                rfe.fit(X, y)
                selected = [cols[i] for i in range(len(cols)) if rfe.support_[i]]
                if len(selected) >= 2:
                    return selected
            except Exception:
                pass
            return self._select_features(df, cols, y, n_select, "f_regression")

        raise ValueError(f"Unknown feature selection method: {method}")

    def feature_importance(self, df_train: pd.DataFrame, y_train: np.ndarray) -> pd.DataFrame:
        """Return feature importance for the final fitted model."""
        if self.estimator is None:
            return pd.DataFrame(columns=["feature", "importance"])
        features = self.selected_features
        importance = None
        if hasattr(self.estimator, "feature_importances_"):
            importance = np.asarray(self.estimator.feature_importances_, dtype=float).ravel()
        elif hasattr(self.estimator, "coef_"):
            coef = np.asarray(self.estimator.coef_)
            if coef.ndim > 1:
                coef = coef.ravel()
            importance = np.abs(coef.astype(float))
        if importance is None or len(importance) != len(features):
            importance = np.ones(len(features), dtype=float) / max(1, len(features))
        importance = np.nan_to_num(importance, nan=0.0, posinf=0.0, neginf=0.0)
        if importance.sum() > 0:
            importance = importance / importance.sum()
        return pd.DataFrame({"feature": features, "importance": importance}).sort_values("importance", ascending=False)

    def applicability_domain(self, df_modeling: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
        """Williams plot data based on the final model's selected-feature matrix."""
        X = self.transform_X(df_modeling)
        y_true = np.asarray(y_true, dtype=float).ravel()
        y_pred = np.asarray(y_pred, dtype=float).ravel()
        n, p = X.shape
        residuals = y_true - y_pred
        finite = np.isfinite(residuals)
        sd = np.nanstd(residuals[finite]) + 1e-12 if finite.any() else np.nan
        standardized = np.full(len(residuals), np.nan, dtype=float)
        if np.isfinite(sd) and sd > 0:
            standardized[finite] = residuals[finite] / sd
        try:
            H = X @ np.linalg.pinv(X.T @ X) @ X.T
            leverage = np.diag(H)
        except Exception:
            leverage = np.full(n, np.nan)
        hcrit = 3 * (p + 1) / max(n, 1)
        return pd.DataFrame({
            "leverage": leverage,
            "standardized_residual": standardized,
            "h_crit": hcrit,
            "residual": residuals,
            "y_true": y_true,
            "y_pred": y_pred,
        })


# -----------------------------------------------------------------------------
# Candidate evaluation
# -----------------------------------------------------------------------------

def evaluate_candidate_kfold(
    spec: CandidateSpec,
    df_model: pd.DataFrame,
    y: np.ndarray,
    feature_cols: Sequence[str],
    folds: int,
    logger: logging.Logger,
) -> Dict[str, Any]:
    cv = KFold(n_splits=min(folds, len(y)), shuffle=True, random_state=RANDOM_STATE)
    pred = np.full(len(y), np.nan)
    errors = []
    for tr_idx, va_idx in cv.split(df_model):
        try:
            model = FittedQSRRModel(spec, feature_cols, logger=logger)
            model.fit(df_model.iloc[tr_idx], y[tr_idx])
            pred[va_idx] = model.predict(df_model.iloc[va_idx])
        except Exception as e:
            errors.append(str(e))
            pred[va_idx] = np.nan
    m = metrics_dict(y, pred)
    return {
        "candidate_id": spec.candidate_id,
        "stage": spec.stage,
        "model_name": spec.model_name,
        "screen_r2": m["r2"],
        "screen_rmse": m["rmse"],
        "screen_mae": m["mae"],
        "screen_n": m["n"],
        "error": "; ".join(errors[:3]) if errors else "",
        **spec_to_flat_dict(spec),
    }


def evaluate_candidate_loo(
    spec: CandidateSpec,
    df_model: pd.DataFrame,
    y: np.ndarray,
    feature_cols: Sequence[str],
    logger: logging.Logger,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    loo = LeaveOneOut()
    pred = np.full(len(y), np.nan)
    selected_feature_records = []
    errors = []
    for fold, (tr_idx, va_idx) in enumerate(loo.split(df_model), start=1):
        try:
            model = FittedQSRRModel(spec, feature_cols, logger=logger)
            model.fit(df_model.iloc[tr_idx], y[tr_idx])
            pred[va_idx] = model.predict(df_model.iloc[va_idx])
            selected_feature_records.extend(model.selected_features)
        except Exception as e:
            errors.append(f"fold{fold}:{e}")
            pred[va_idx] = np.nan
    m = metrics_dict(y, pred)
    pred_df = pd.DataFrame({
        "row_index": df_model.index.values,
        "y_true": y,
        "y_pred": pred,
        "residual": y - pred,
        "abs_error": np.abs(y - pred),
        "relative_error_pct": np.abs((y - pred) / (y + 1e-10)) * 100,
    })
    pred_df.attrs["r2"] = m["r2"]
    pred_df.attrs["rmse"] = m["rmse"]
    pred_df.attrs["mae"] = m["mae"]
    result = {
        "candidate_id": spec.candidate_id,
        "stage": spec.stage,
        "model_name": spec.model_name,
        "loo_cv_r2": m["r2"],
        "loo_cv_rmse": m["rmse"],
        "loo_cv_mae": m["mae"],
        "loo_cv_n": m["n"],
        "loo_error": "; ".join(errors[:3]) if errors else "",
        **spec_to_flat_dict(spec),
    }
    return result, pred_df


def evaluate_candidate_test(
    spec: CandidateSpec,
    df_model: pd.DataFrame,
    y_model: np.ndarray,
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    feature_cols: Sequence[str],
    logger: logging.Logger,
) -> Tuple[Dict[str, Any], pd.DataFrame, Optional[FittedQSRRModel]]:
    try:
        model = FittedQSRRModel(spec, feature_cols, logger=logger)
        model.fit(df_model, y_model)
        pred = model.predict(df_test)
        m = metrics_dict(y_test, pred)
        pred_df = pd.DataFrame({
            "row_index": df_test.index.values,
            "y_true": y_test,
            "y_pred": pred,
            "residual": y_test - pred,
            "abs_error": np.abs(y_test - pred),
            "relative_error_pct": np.abs((y_test - pred) / (y_test + 1e-10)) * 100,
        })
        pred_df.attrs["r2"] = m["r2"]
        pred_df.attrs["rmse"] = m["rmse"]
        pred_df.attrs["mae"] = m["mae"]
        result = {
            "internal_test_r2": m["r2"],
            "internal_test_rmse": m["rmse"],
            "internal_test_mae": m["mae"],
            "internal_test_n": m["n"],
            "test_error": "",
        }
        return result, pred_df, model
    except Exception as e:
        pred_df = pd.DataFrame({"row_index": df_test.index.values, "y_true": y_test, "y_pred": np.nan})
        return {
            "internal_test_r2": np.nan, "internal_test_rmse": np.nan, "internal_test_mae": np.nan,
            "internal_test_n": len(y_test), "test_error": str(e)
        }, pred_df, None


def spec_to_flat_dict(spec: CandidateSpec) -> Dict[str, Any]:
    return {
        "n_features": spec.n_features,
        "corr_threshold": spec.corr_threshold,
        "feature_selection": spec.feature_selection,
        "target_transform": spec.target_transform,
        "model_params": json.dumps(spec.model_params, ensure_ascii=False, default=str),
    }


def select_best_candidate(metrics_df: pd.DataFrame) -> pd.Series:
    df = metrics_df.copy()
    df["pass_gate"] = (df["loo_cv_r2"] >= R2_THRESHOLD) & (df["internal_test_r2"] >= R2_THRESHOLD)
    df["min_r2"] = df[["loo_cv_r2", "internal_test_r2"]].min(axis=1)
    df["selection_score"] = [selection_score(a, b) for a, b in zip(df["loo_cv_r2"], df["internal_test_r2"])]
    # 双达标模型优先；双达标中先看 min R²，再看综合分。
    df = df.sort_values(["pass_gate", "min_r2", "selection_score"], ascending=[False, False, False])
    return df.iloc[0]


def spec_from_metrics_row(row: pd.Series) -> CandidateSpec:
    """Reconstruct a CandidateSpec from a saved metrics row."""
    stage = str(row.get("stage", "baseline"))
    model_name = str(row["model_name"])
    if stage in {"baseline", "deep", "near_miss", "stability_rescue"}:
        space_key = stage
    else:
        space_key = "deep"
    ms = model_space(space_key)
    if model_name not in ms:
        raise ValueError(f"Cannot reconstruct estimator for {model_name} in stage {stage}")
    estimator, _ = ms[model_name]
    params_raw = row.get("model_params", "{}")
    try:
        params = json.loads(params_raw) if isinstance(params_raw, str) and params_raw else {}
    except Exception:
        params = {}
    return CandidateSpec(
        candidate_id=str(row["candidate_id"]),
        stage=stage,
        model_name=model_name,
        estimator=estimator,
        model_params=params,
        n_features=int(float(row["n_features"])),
        corr_threshold=float(row["corr_threshold"]),
        feature_selection=str(row["feature_selection"]),
        target_transform=str(row["target_transform"]),
    )


def _read_csv_or_empty(path: Path) -> pd.DataFrame:
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def _candidate_pred_paths(stage_dir: Path, candidate_id: str) -> Tuple[Path, Path]:
    pred_dir = stage_dir / "candidate_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    safe_id = str(candidate_id).replace("/", "_").replace("\\", "_")
    return pred_dir / f"{safe_id}_loo.csv", pred_dir / f"{safe_id}_internal_test.csv"


def _save_stage_status(stage_dir: Path, stage: str, status: str, extra: Optional[Dict[str, Any]] = None) -> None:
    payload = {
        "stage": stage,
        "status": status,
        "last_update": datetime.now().isoformat(timespec="seconds"),
    }
    if extra:
        payload.update(extra)
    with open(stage_dir / "stage_status.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)


def run_stage(
    stage: str,
    df_model: pd.DataFrame,
    y_model: np.ndarray,
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    feature_cols: Sequence[str],
    max_candidates: int,
    shortlist_size: int,
    logger: logging.Logger,
    stage_dir: Optional[Path] = None,
    resume: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Run one optimization stage with resumable candidate-level checkpointing.

    The scientific logic is unchanged from v10: K-fold screening followed by strict
    fold-safe LOO evaluation for shortlisted candidates. v10.1 adds real-time disk
    checkpoints so Ctrl+C or system interruption does not discard completed work.
    """
    logger.info("\n  >>> Stage: %s", stage)
    if stage_dir is None:
        stage_dir = Path(".") / f"_{stage}_stage_tmp"
    stage_dir.mkdir(parents=True, exist_ok=True)
    screen_path = stage_dir / f"{stage}_screen_results.csv"
    metrics_path = stage_dir / f"{stage}_candidate_metrics.csv"

    candidates = build_candidates(stage, max_candidates, logger)
    candidate_lookup = {c.candidate_id: c for c in candidates}

    # 1) K-fold screening, fold-safe feature selection, with checkpoints.
    if force:
        screen_df = pd.DataFrame()
    else:
        screen_df = _read_csv_or_empty(screen_path) if resume else pd.DataFrame()
    done_screen = set(screen_df["candidate_id"].astype(str)) if not screen_df.empty and "candidate_id" in screen_df else set()
    screen_rows = [] if screen_df.empty else screen_df.to_dict("records")

    t0 = time.time()
    _save_stage_status(stage_dir, stage, "screening", {"screened": len(done_screen), "total_candidates": len(candidates)})
    for i, spec in enumerate(candidates, start=1):
        if spec.candidate_id in done_screen:
            continue
        row = evaluate_candidate_kfold(spec, df_model, y_model, feature_cols, SCREEN_CV_FOLDS, logger)
        screen_rows.append(row)
        done_screen.add(spec.candidate_id)
        if len(done_screen) % 10 == 0 or len(done_screen) == len(candidates):
            screen_df = pd.DataFrame(screen_rows)
            _atomic_write_csv(screen_df, screen_path)
            best = np.nanmax(screen_df["screen_r2"].values) if not screen_df.empty else np.nan
            logger.info("    screening %d/%d | best K-fold R² = %.4f | elapsed %.1fs",
                        len(done_screen), len(candidates), best, time.time() - t0)
            _save_stage_status(stage_dir, stage, "screening", {"screened": len(done_screen), "total_candidates": len(candidates)})

    screen_df = pd.DataFrame(screen_rows)
    if screen_df.empty:
        raise RuntimeError(f"No screening results in stage {stage}")
    screen_df = screen_df.sort_values("screen_r2", ascending=False).reset_index(drop=True)
    _atomic_write_csv(screen_df, screen_path)

    shortlist_ids = screen_df.head(shortlist_size)["candidate_id"].astype(str).tolist()
    shortlist = [candidate_lookup[cid] for cid in shortlist_ids if cid in candidate_lookup]
    logger.info("    shortlist for LOO: %d", len(shortlist))

    # 2) Strict LOO + internal test for shortlisted candidates, with checkpoints.
    if force:
        metrics_df = pd.DataFrame()
    else:
        metrics_df = _read_csv_or_empty(metrics_path) if resume else pd.DataFrame()
    done_metrics = set(metrics_df["candidate_id"].astype(str)) if not metrics_df.empty and "candidate_id" in metrics_df else set()
    candidate_metrics = [] if metrics_df.empty else metrics_df.to_dict("records")

    _save_stage_status(stage_dir, stage, "loo_evaluation", {"evaluated": len(done_metrics), "shortlist": len(shortlist)})
    for i, spec in enumerate(shortlist, start=1):
        if spec.candidate_id in done_metrics:
            logger.info("    LOO [%d/%d] %s | already done, skipping", i, len(shortlist), spec.short_id())
            continue
        logger.info("    LOO [%d/%d] %s", i, len(shortlist), spec.short_id())
        loo_row, loo_pred_df = evaluate_candidate_loo(spec, df_model, y_model, feature_cols, logger)
        test_row, test_pred_df, _fitted_model = evaluate_candidate_test(spec, df_model, y_model, df_test, y_test, feature_cols, logger)
        row = {**loo_row, **test_row}
        row["pass_gate"] = bool(row["loo_cv_r2"] >= R2_THRESHOLD and row["internal_test_r2"] >= R2_THRESHOLD)
        row["min_r2"] = min(row["loo_cv_r2"], row["internal_test_r2"])
        row["selection_score"] = selection_score(row["loo_cv_r2"], row["internal_test_r2"])
        candidate_metrics.append(row)
        done_metrics.add(spec.candidate_id)

        loo_path, test_path = _candidate_pred_paths(stage_dir, spec.candidate_id)
        _atomic_write_csv(loo_pred_df, loo_path)
        _atomic_write_csv(test_pred_df, test_path)
        metrics_df = pd.DataFrame(candidate_metrics)
        _atomic_write_csv(metrics_df, metrics_path)
        _save_stage_status(stage_dir, stage, "loo_evaluation", {"evaluated": len(done_metrics), "shortlist": len(shortlist)})
        logger.info("      LOO R²=%.4f | test R²=%.4f | score=%.4f | pass=%s",
                    row["loo_cv_r2"], row["internal_test_r2"], row["selection_score"], row["pass_gate"])

    metrics_df = pd.DataFrame(candidate_metrics)
    if metrics_df.empty:
        raise RuntimeError(f"No valid candidates in stage {stage}")
    _atomic_write_csv(metrics_df, metrics_path)

    best = select_best_candidate(metrics_df)
    best_id = str(best["candidate_id"])
    best_spec = candidate_lookup.get(best_id)
    if best_spec is None:
        best_spec = spec_from_metrics_row(best)

    # Recover predictions for the best candidate from checkpoint; if missing, recompute only that candidate.
    loo_path, test_path = _candidate_pred_paths(stage_dir, best_id)
    if loo_path.exists() and test_path.exists():
        best_loo_pred = pd.read_csv(loo_path)
        best_test_pred = pd.read_csv(test_path)
    else:
        loo_row, best_loo_pred = evaluate_candidate_loo(best_spec, df_model, y_model, feature_cols, logger)
        test_row, best_test_pred, _ = evaluate_candidate_test(best_spec, df_model, y_model, df_test, y_test, feature_cols, logger)
        _atomic_write_csv(best_loo_pred, loo_path)
        _atomic_write_csv(best_test_pred, test_path)

    # Fit final model on the modeling set. This is cheap compared with LOO and ensures resume works cleanly.
    best_model = FittedQSRRModel(best_spec, feature_cols, logger=logger).fit(df_model, y_model)
    _save_stage_status(stage_dir, stage, "done", {
        "best_candidate_id": best_id,
        "best_model": str(best["model_name"]),
        "loo_cv_r2": float(best["loo_cv_r2"]),
        "internal_test_r2": float(best["internal_test_r2"]),
        "pass_gate": bool(best["loo_cv_r2"] >= R2_THRESHOLD and best["internal_test_r2"] >= R2_THRESHOLD),
    })

    return {
        "stage": stage,
        "screen_df": screen_df,
        "metrics_df": metrics_df,
        "best_row": best,
        "best_spec": best_spec,
        "best_loo_pred": best_loo_pred,
        "best_test_pred": best_test_pred,
        "best_model": best_model,
    }


def load_stage_result(
    stage: str,
    stage_dir: Path,
    df_model: pd.DataFrame,
    y_model: np.ndarray,
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    feature_cols: Sequence[str],
    logger: logging.Logger,
) -> Optional[Dict[str, Any]]:
    """Load a completed stage result from disk so later stages can compare against it."""
    metrics_path = stage_dir / f"{stage}_candidate_metrics.csv"
    screen_path = stage_dir / f"{stage}_screen_results.csv"
    if not metrics_path.exists():
        return None
    metrics_df = pd.read_csv(metrics_path)
    if metrics_df.empty:
        return None
    best = select_best_candidate(metrics_df)
    best_id = str(best["candidate_id"])
    spec = spec_from_metrics_row(best)
    loo_path, test_path = _candidate_pred_paths(stage_dir, best_id)
    if loo_path.exists():
        loo_pred = pd.read_csv(loo_path)
    else:
        _, loo_pred = evaluate_candidate_loo(spec, df_model, y_model, feature_cols, logger)
        _atomic_write_csv(loo_pred, loo_path)
    if test_path.exists():
        test_pred = pd.read_csv(test_path)
    else:
        _, test_pred, _ = evaluate_candidate_test(spec, df_model, y_model, df_test, y_test, feature_cols, logger)
        _atomic_write_csv(test_pred, test_path)
    model = FittedQSRRModel(spec, feature_cols, logger=logger).fit(df_model, y_model)
    screen_df = pd.read_csv(screen_path) if screen_path.exists() else pd.DataFrame()
    return {
        "stage": stage,
        "screen_df": screen_df,
        "metrics_df": metrics_df,
        "best_row": best,
        "best_spec": spec,
        "best_loo_pred": loo_pred,
        "best_test_pred": test_pred,
        "best_model": model,
    }

def build_gp_inclusive_ensemble(
    metrics_df: pd.DataFrame,
    df_model: pd.DataFrame,
    y_model: np.ndarray,
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    feature_cols: Sequence[str],
    specs_lookup: Dict[str, CandidateSpec],
    logger: logging.Logger,
) -> Optional[Dict[str, Any]]:
    """Optional ensemble candidate including GP models.

    This is useful for cases like FC8HL where GP can generalize better than a voting model
    restricted to non-GP estimators. Only uses RT_data modeling set and internal test.
    """
    if metrics_df.empty:
        return None
    # Select top 3 balanced models; allow GP. Avoid extremely poor test candidates.
    df = metrics_df.copy()
    df = df[np.isfinite(df["loo_cv_r2"]) & np.isfinite(df["internal_test_r2"])]
    if len(df) < 2:
        return None
    df = df.sort_values(["pass_gate", "selection_score"], ascending=[False, False]).head(3)
    if len(df) < 2:
        return None

    estimators = []
    names = []
    weights = []
    try:
        for _, row in df.iterrows():
            cid = row["candidate_id"]
            spec = specs_lookup[cid]
            fq = FittedQSRRModel(spec, feature_cols, logger=logger)
            fq.fit(df_model, y_model)
            # VotingRegressor needs estimators that accept X arrays. We use the already transformed matrices
            # from a shared selected-feature space is not possible across candidates. Therefore we build a
            # prediction-level ensemble manually below rather than VotingRegressor.
            estimators.append(fq)
            names.append(spec.model_name)
            weights.append(max(row["selection_score"], 0.01))
        weights = np.asarray(weights, dtype=float)
        weights = weights / weights.sum()

        # Manual LOO prediction-level ensemble: each base candidate is refit inside each LOO fold.
        pred_loo = np.full(len(y_model), np.nan)
        loo = LeaveOneOut()
        for tr_idx, va_idx in loo.split(df_model):
            fold_preds = []
            for _, row in df.iterrows():
                spec = specs_lookup[row["candidate_id"]]
                m = FittedQSRRModel(spec, feature_cols, logger=logger)
                m.fit(df_model.iloc[tr_idx], y_model[tr_idx])
                fold_preds.append(m.predict(df_model.iloc[va_idx])[0])
            pred_loo[va_idx] = float(np.average(fold_preds, weights=weights))
        loo_m = metrics_dict(y_model, pred_loo)

        # Test prediction-level ensemble.
        test_preds = np.vstack([m.predict(df_test) for m in estimators])
        pred_test = np.average(test_preds, axis=0, weights=weights)
        test_m = metrics_dict(y_test, pred_test)

        row = {
            "candidate_id": "ensemble_prediction_level",
            "stage": "ensemble",
            "model_name": "PredictionLevelEnsemble",
            "loo_cv_r2": loo_m["r2"],
            "loo_cv_rmse": loo_m["rmse"],
            "loo_cv_mae": loo_m["mae"],
            "loo_cv_n": loo_m["n"],
            "internal_test_r2": test_m["r2"],
            "internal_test_rmse": test_m["rmse"],
            "internal_test_mae": test_m["mae"],
            "internal_test_n": test_m["n"],
            "pass_gate": bool(loo_m["r2"] >= R2_THRESHOLD and test_m["r2"] >= R2_THRESHOLD),
            "min_r2": min(loo_m["r2"], test_m["r2"]),
            "selection_score": selection_score(loo_m["r2"], test_m["r2"]),
            "ensemble_members": ";".join(names),
            "model_params": json.dumps({"weights": weights.tolist()}, ensure_ascii=False),
        }
        loo_pred_df = pd.DataFrame({
            "row_index": df_model.index.values,
            "y_true": y_model,
            "y_pred": pred_loo,
            "residual": y_model - pred_loo,
            "abs_error": np.abs(y_model - pred_loo),
            "relative_error_pct": np.abs((y_model - pred_loo) / (y_model + 1e-10)) * 100,
        })
        loo_pred_df.attrs["r2"] = loo_m["r2"]
        loo_pred_df.attrs["rmse"] = loo_m["rmse"]
        loo_pred_df.attrs["mae"] = loo_m["mae"]
        test_pred_df = pd.DataFrame({
            "row_index": df_test.index.values,
            "y_true": y_test,
            "y_pred": pred_test,
            "residual": y_test - pred_test,
            "abs_error": np.abs(y_test - pred_test),
            "relative_error_pct": np.abs((y_test - pred_test) / (y_test + 1e-10)) * 100,
        })
        test_pred_df.attrs["r2"] = test_m["r2"]
        test_pred_df.attrs["rmse"] = test_m["rmse"]
        test_pred_df.attrs["mae"] = test_m["mae"]
        return {"row": row, "loo_pred": loo_pred_df, "test_pred": test_pred_df, "models": estimators}
    except Exception as e:
        logger.warning("    prediction-level ensemble failed: %s", e)
        return None


# -----------------------------------------------------------------------------
# v10.2 incremental utilities
# -----------------------------------------------------------------------------

class PredictionLevelEnsembleModel:
    """Final prediction-level ensemble for v10.2.

    The final model averages several fully fitted FittedQSRRModel objects. For LOO
    validation, v10.2 uses saved fold-safe OOF predictions from each member, so the
    reported LOO metrics remain leakage-safe.
    """

    def __init__(self, members: List[FittedQSRRModel], weights: Sequence[float], member_names: Sequence[str]):
        self.members = list(members)
        w = np.asarray(weights, dtype=float)
        if w.size != len(self.members) or not np.isfinite(w).all() or w.sum() <= 0:
            w = np.ones(len(self.members), dtype=float)
        self.weights = w / w.sum()
        self.member_names = list(member_names)
        selected = []
        for m in self.members:
            selected.extend(getattr(m, "selected_features", []))
        self.selected_features = sorted(set(selected)) or ["ensemble"]
        self.spec = CandidateSpec(
            candidate_id="ensemble_prediction_level",
            stage="ensemble",
            model_name="PredictionLevelEnsemble",
            estimator=Ridge(),
            model_params={"members": self.member_names, "weights": self.weights.tolist()},
            n_features=len(self.selected_features),
            corr_threshold=1.0,
            feature_selection="ensemble",
            target_transform="none",
        )

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        preds = np.vstack([m.predict(df) for m in self.members])
        return np.average(preds, axis=0, weights=self.weights)

    def transform_X(self, df: pd.DataFrame) -> np.ndarray:
        # Use the first member's transformed space for AD/heatmap compatibility.
        return self.members[0].transform_X(df)

    def feature_importance(self, df_train: pd.DataFrame, y_train: np.ndarray) -> pd.DataFrame:
        acc: Dict[str, float] = {}
        for m, w in zip(self.members, self.weights):
            try:
                imp = m.feature_importance(df_train, y_train)
                for _, row in imp.iterrows():
                    acc[str(row["feature"])] = acc.get(str(row["feature"]), 0.0) + float(w) * float(row["importance"])
            except Exception:
                for f in getattr(m, "selected_features", []):
                    acc[f] = acc.get(f, 0.0) + float(w) / max(1, len(getattr(m, "selected_features", [])))
        if not acc:
            return pd.DataFrame({"feature": self.selected_features, "importance": np.ones(len(self.selected_features))/len(self.selected_features)})
        df = pd.DataFrame({"feature": list(acc.keys()), "importance": list(acc.values())})
        if df["importance"].sum() > 0:
            df["importance"] = df["importance"] / df["importance"].sum()
        return df.sort_values("importance", ascending=False)

    def applicability_domain(self, df_modeling: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
        # Use first member leverage space; residuals are ensemble residuals.
        try:
            ad = self.members[0].applicability_domain(df_modeling, y_true, y_pred).copy()
            ad["residual"] = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
            res = ad["residual"].astype(float).values
            finite = np.isfinite(res)
            sd = np.nanstd(res[finite]) + 1e-12 if finite.any() else np.nan
            std = np.full(len(res), np.nan, dtype=float)
            if np.isfinite(sd) and sd > 0:
                std[finite] = res[finite] / sd
            ad["standardized_residual"] = std
            ad["y_pred"] = y_pred
            return ad
        except Exception:
            residuals = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
            finite = np.isfinite(residuals)
            sd = np.nanstd(residuals[finite]) + 1e-12 if finite.any() else np.nan
            std = np.full(len(residuals), np.nan, dtype=float)
            if np.isfinite(sd) and sd > 0:
                std[finite] = residuals[finite] / sd
            return pd.DataFrame({
                "leverage": np.nan,
                "standardized_residual": std,
                "h_crit": np.nan,
                "residual": residuals,
                "y_true": y_true,
                "y_pred": y_pred,
            })


def _load_existing_stage_results(
    tables_dir: Path,
    df_model: pd.DataFrame,
    y_model: np.ndarray,
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    feature_cols: Sequence[str],
    logger: logging.Logger,
) -> Tuple[List[Dict[str, Any]], List[pd.DataFrame], List[Tuple[str, pd.DataFrame]]]:
    """Load already completed v10.1 stages without rerunning them."""
    stage_results: List[Dict[str, Any]] = []
    metrics_frames: List[pd.DataFrame] = []
    screen_frames: List[Tuple[str, pd.DataFrame]] = []
    for st in ["baseline", "deep", "rescue", "near_miss", "stability_rescue"]:
        stage_dir = tables_dir / st
        metrics_path = stage_dir / f"{st}_candidate_metrics.csv"
        if not metrics_path.exists():
            continue
        try:
            loaded = load_stage_result(st, stage_dir, df_model, y_model, df_test, y_test, feature_cols, logger)
            if loaded is not None:
                stage_results.append(loaded)
                metrics_frames.append(loaded["metrics_df"])
                screen_frames.append((st, loaded.get("screen_df", pd.DataFrame())))
                logger.info("  Loaded existing stage: %s | candidates=%d", st, len(loaded["metrics_df"]))
        except Exception as e:
            logger.warning("  Could not load existing stage %s: %s", st, e)
    return stage_results, metrics_frames, screen_frames


def _all_candidate_metrics_from_stages(tables_dir: Path) -> pd.DataFrame:
    frames = []
    for st in ["baseline", "deep", "rescue", "near_miss", "stability_rescue"]:
        p = tables_dir / st / f"{st}_candidate_metrics.csv"
        if p.exists():
            try:
                df = pd.read_csv(p)
                if not df.empty:
                    frames.append(df)
            except Exception:
                pass
    if not frames:
        root_p = tables_dir / "candidate_metrics.csv"
        if root_p.exists():
            try:
                frames.append(pd.read_csv(root_p))
            except Exception:
                pass
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(subset=["candidate_id"], keep="last")
    return out


def _ensure_candidate_predictions(
    row: pd.Series,
    tables_dir: Path,
    df_model: pd.DataFrame,
    y_model: np.ndarray,
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    feature_cols: Sequence[str],
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, pd.DataFrame, CandidateSpec]:
    spec = spec_from_metrics_row(row)
    stage_dir = tables_dir / str(row["stage"])
    loo_path, test_path = _candidate_pred_paths(stage_dir, str(row["candidate_id"]))
    if loo_path.exists():
        loo_pred = pd.read_csv(loo_path)
    else:
        logger.info("    Recomputing missing LOO predictions for %s", row["candidate_id"])
        _, loo_pred = evaluate_candidate_loo(spec, df_model, y_model, feature_cols, logger)
        _atomic_write_csv(loo_pred, loo_path)
    if test_path.exists():
        test_pred = pd.read_csv(test_path)
    else:
        logger.info("    Recomputing missing internal-test predictions for %s", row["candidate_id"])
        _, test_pred, _ = evaluate_candidate_test(spec, df_model, y_model, df_test, y_test, feature_cols, logger)
        _atomic_write_csv(test_pred, test_path)
    return loo_pred, test_pred, spec


def _weights_for_mode(rows: pd.DataFrame, mode: str) -> np.ndarray:
    if mode == "mean":
        w = np.ones(len(rows), dtype=float)
    elif mode == "loo_r2":
        w = rows["loo_cv_r2"].astype(float).values
    elif mode == "min_r2":
        w = rows[["loo_cv_r2", "internal_test_r2"]].min(axis=1).astype(float).values
    else:
        vals = []
        for _, r in rows.iterrows():
            vals.append(selection_score(float(r["loo_cv_r2"]), float(r["internal_test_r2"])))
        w = np.asarray(vals, dtype=float)
    w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
    w = w - min(0.0, float(w.min())) + 1e-6
    if w.sum() <= 0:
        w = np.ones(len(rows), dtype=float)
    return w / w.sum()


def _weighted_average_ignore_nan(mat: np.ndarray, weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Weighted row-wise average that ignores missing member predictions.

    The input matrix is shaped (n_members, n_samples).  For each sample, finite
    member predictions are averaged after re-normalizing the corresponding
    weights.  If all member predictions are missing for a sample, the returned
    prediction remains NaN and the finite count is zero.
    """
    arr = np.asarray(mat, dtype=float)
    w = np.asarray(weights, dtype=float).ravel()
    if arr.ndim != 2:
        raise ValueError("prediction matrix must be 2-dimensional")
    if arr.shape[0] != len(w):
        raise ValueError("weights length does not match prediction matrix")
    finite = np.isfinite(arr)
    weighted = np.where(finite, arr * w[:, None], 0.0)
    denom = np.where(finite, w[:, None], 0.0).sum(axis=0)
    out = np.full(arr.shape[1], np.nan, dtype=float)
    ok = denom > 0
    out[ok] = weighted.sum(axis=0)[ok] / denom[ok]
    return out, finite.sum(axis=0)


def run_prediction_level_ensemble_stage(
    tables_dir: Path,
    df_model: pd.DataFrame,
    y_model: np.ndarray,
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    feature_cols: Sequence[str],
    logger: logging.Logger,
) -> Optional[Dict[str, Any]]:
    """Build fast top-model ensembles from existing saved OOF/test predictions.

    This does not rerun all candidate searches. It only reads top candidate predictions
    already generated by v10.1/v10.2, recomputing a top candidate's predictions only if
    the specific CSV is missing.
    """
    ensemble_dir = tables_dir / "ensemble"
    pred_dir = ensemble_dir / "candidate_predictions"
    ensemble_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    metrics_df = _all_candidate_metrics_from_stages(tables_dir)
    if metrics_df.empty:
        logger.warning("  Ensemble skipped: no existing candidate metrics found.")
        return None
    df = metrics_df.copy()
    df = df[df["model_name"].astype(str) != "PredictionLevelEnsemble"]
    df = df[np.isfinite(df["loo_cv_r2"]) & np.isfinite(df["internal_test_r2"])]
    if len(df) < 2:
        logger.warning("  Ensemble skipped: fewer than two valid candidates.")
        return None
    df["min_r2"] = df[["loo_cv_r2", "internal_test_r2"]].min(axis=1)
    df["selection_score"] = [selection_score(a, b) for a, b in zip(df["loo_cv_r2"], df["internal_test_r2"])]
    df = df.sort_values(["pass_gate", "min_r2", "selection_score"], ascending=[False, False, False]).reset_index(drop=True)

    # Keep a compact pool to avoid excessive refits if some predictions are missing.
    pool = df.head(max(ENSEMBLE_TOP_K_VALUES)).copy()
    rows = []
    result_objects: Dict[str, Dict[str, Any]] = {}
    for k in ENSEMBLE_TOP_K_VALUES:
        if len(pool) < k or k < 2:
            continue
        top = pool.head(k).copy()
        loo_arrays = []
        test_arrays = []
        specs = []
        member_labels = []
        try:
            for _, row in top.iterrows():
                loo_pred, test_pred, spec = _ensure_candidate_predictions(row, tables_dir, df_model, y_model, df_test, y_test, feature_cols, logger)
                loo_arrays.append(loo_pred.sort_values("row_index")["y_pred"].astype(float).values)
                test_arrays.append(test_pred.sort_values("row_index")["y_pred"].astype(float).values)
                specs.append(spec)
                member_labels.append(f"{row['stage']}:{row['candidate_id']}:{row['model_name']}")
        except Exception as e:
            logger.warning("  Ensemble top-%d skipped because predictions could not be loaded: %s", k, e)
            continue

        loo_mat = np.vstack(loo_arrays)
        test_mat = np.vstack(test_arrays)
        for mode in ENSEMBLE_WEIGHTING_MODES:
            weights = _weights_for_mode(top, mode)
            loo_pred_vals, loo_member_count = _weighted_average_ignore_nan(loo_mat, weights)
            test_pred_vals, test_member_count = _weighted_average_ignore_nan(test_mat, weights)
            loo_m = metrics_dict(y_model, loo_pred_vals)
            test_m = metrics_dict(y_test, test_pred_vals)
            cid = f"ensemble_top{k}_{mode}"
            loo_missing_n = int(np.sum(~np.isfinite(loo_pred_vals)))
            test_missing_n = int(np.sum(~np.isfinite(test_pred_vals)))
            row = {
                "candidate_id": cid,
                "stage": "ensemble",
                "model_name": "PredictionLevelEnsemble",
                "model_params": json.dumps({"top_k": k, "weighting": mode, "weights": weights.tolist(), "members": member_labels}, ensure_ascii=False),
                "n_features": int(np.nanmax(top["n_features"].astype(float).values)) if "n_features" in top else len(feature_cols),
                "corr_threshold": 1.0,
                "feature_selection": "ensemble",
                "target_transform": "none",
                "loo_cv_r2": loo_m["r2"],
                "loo_cv_rmse": loo_m["rmse"],
                "loo_cv_mae": loo_m["mae"],
                "loo_cv_n": loo_m["n"],
                "internal_test_r2": test_m["r2"],
                "internal_test_rmse": test_m["rmse"],
                "internal_test_mae": test_m["mae"],
                "internal_test_n": test_m["n"],
                "loo_missing_n": loo_missing_n,
                "internal_test_missing_n": test_missing_n,
                "pass_gate": bool(loo_missing_n == 0 and test_missing_n == 0 and loo_m["r2"] >= R2_THRESHOLD and test_m["r2"] >= R2_THRESHOLD),
                "min_r2": min(loo_m["r2"], test_m["r2"]),
                "selection_score": selection_score(loo_m["r2"], test_m["r2"]),
                "ensemble_members": ";".join(member_labels),
            }
            rows.append(row)
            loo_df = pd.DataFrame({
                "row_index": df_model.index.values,
                "y_true": y_model,
                "y_pred": loo_pred_vals,
                "residual": y_model - loo_pred_vals,
                "abs_error": np.abs(y_model - loo_pred_vals),
                "relative_error_pct": np.abs((y_model - loo_pred_vals) / (y_model + 1e-10)) * 100,
                "finite_member_count": loo_member_count,
            })
            test_df = pd.DataFrame({
                "row_index": df_test.index.values,
                "y_true": y_test,
                "y_pred": test_pred_vals,
                "residual": y_test - test_pred_vals,
                "abs_error": np.abs(y_test - test_pred_vals),
                "relative_error_pct": np.abs((y_test - test_pred_vals) / (y_test + 1e-10)) * 100,
                "finite_member_count": test_member_count,
            })
            _atomic_write_csv(loo_df, pred_dir / f"{cid}_loo.csv")
            _atomic_write_csv(test_df, pred_dir / f"{cid}_internal_test.csv")
            result_objects[cid] = {"row": row, "loo_pred": loo_df, "test_pred": test_df, "specs": specs, "weights": weights, "member_labels": member_labels}

    if not rows:
        logger.warning("  Ensemble produced no valid rows.")
        return None
    ens_df = pd.DataFrame(rows)
    _atomic_write_csv(ens_df, ensemble_dir / "ensemble_candidate_metrics.csv")
    best = select_best_candidate(ens_df)
    best_id = str(best["candidate_id"])
    obj = result_objects[best_id]
    logger.info("  ensemble best: %s | LOO R²=%.4f | test R²=%.4f | pass=%s",
                best_id, best["loo_cv_r2"], best["internal_test_r2"], best["pass_gate"])

    members = []
    for spec in obj["specs"]:
        members.append(FittedQSRRModel(spec, feature_cols, logger=logger).fit(df_model, y_model))
    ens_model = PredictionLevelEnsembleModel(members, obj["weights"], obj["member_labels"])
    dummy_spec = ens_model.spec
    return {
        "stage": "ensemble",
        "screen_df": pd.DataFrame(),
        "metrics_df": ens_df,
        "best_row": best,
        "best_spec": dummy_spec,
        "best_loo_pred": obj["loo_pred"],
        "best_test_pred": obj["test_pred"],
        "best_model": ens_model,
    }


def run_residual_diagnostics(
    rt_col: str,
    df_model: pd.DataFrame,
    y_model: np.ndarray,
    col_dir: Path,
    tables_dir: Path,
    logger: logging.Logger,
) -> Optional[pd.DataFrame]:
    """Save residual/leverage/Cook's D diagnostics for the current final model."""
    diag_dir = tables_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    pred_path = tables_dir / "loo_cv_predictions.csv"
    model_path = col_dir / "models" / f"{safe_col_tag(rt_col)}_final_model.pkl"
    if not pred_path.exists() or not model_path.exists():
        logger.warning("  Diagnostics skipped for %s: final predictions/model not found.", rt_col)
        return None
    pred = pd.read_csv(pred_path)
    # Align predictions by row_index rather than assuming identical length/order.
    template = pd.DataFrame({"row_index": df_model.index.values})
    pred_aligned = template.merge(pred[["row_index", "y_pred"]], on="row_index", how="left")
    y_pred = pred_aligned["y_pred"].astype(float).values
    try:
        with open(model_path, "rb") as f:
            payload = pickle.load(f)
        model = payload["model"]
        ad = model.applicability_domain(df_model, y_model, y_pred)
        out = ad.copy()
    except Exception as e:
        logger.warning("  AD diagnostics fallback for %s: %s", rt_col, e)
        residuals = y_model - y_pred
        finite = np.isfinite(residuals)
        sd = np.nanstd(residuals[finite]) + 1e-12 if finite.any() else np.nan
        std = np.full(len(residuals), np.nan, dtype=float)
        if np.isfinite(sd) and sd > 0:
            std[finite] = residuals[finite] / sd
        out = pd.DataFrame({
            "leverage": np.nan,
            "standardized_residual": std,
            "h_crit": np.nan,
            "residual": residuals,
            "y_true": y_model,
            "y_pred": y_pred,
        })
    p_features = int(max(1, len(getattr(model, "selected_features", [])))) if 'model' in locals() else 1
    h = np.asarray(out.get("leverage", np.nan), dtype=float)
    std_res = np.asarray(out.get("standardized_residual", np.nan), dtype=float)
    cook = np.full(len(out), np.nan, dtype=float)
    finite_cook = np.isfinite(std_res) & np.isfinite(h)
    cook[finite_cook] = (std_res[finite_cook] ** 2 / p_features) * (h[finite_cook] / np.maximum((1 - h[finite_cook]) ** 2, 1e-12))
    ids = get_compound_ids(df_model)
    out.insert(0, "compound_id", ids)
    out["abs_residual"] = np.abs(out["residual"].astype(float))
    out["cook_d"] = cook
    out["cook_d_threshold_4_over_n"] = 4.0 / max(1, len(out))
    out["missing_prediction"] = ~np.isfinite(y_pred)
    out["flag_abs_std_residual_gt_3"] = np.where(np.isfinite(std_res), np.abs(std_res) > 3, False)
    out["flag_high_leverage"] = np.where(np.isfinite(h) & np.isfinite(np.asarray(out.get("h_crit", np.nan), dtype=float)), h > np.asarray(out.get("h_crit", np.nan), dtype=float), False)
    out["flag_high_cook_d"] = np.where(np.isfinite(cook), cook > (4.0 / max(1, len(out))), False)
    out = out.sort_values(["abs_residual", "cook_d"], ascending=[False, False])
    _atomic_write_csv(out, diag_dir / "residual_diagnostics.csv")
    logger.info("  diagnostics saved: %s", diag_dir / "residual_diagnostics.csv")
    return out


def _save_incremental_comparison(
    rt_col: str,
    tables_dir: Path,
    old_meta: Optional[Dict[str, Any]],
    new_summary: Dict[str, Any],
) -> None:
    comp_dir = tables_dir / "incremental"
    comp_dir.mkdir(parents=True, exist_ok=True)
    old_loo = old_meta.get("loo_r2") if old_meta else np.nan
    old_test = old_meta.get("test_r2") if old_meta else np.nan
    new_loo = new_summary.get("loo_cv_r2")
    new_test = new_summary.get("internal_test_r2")
    row = {
        "column": rt_col,
        "original_loo_r2": old_loo,
        "original_test_r2": old_test,
        "new_loo_r2": new_loo,
        "new_test_r2": new_test,
        "delta_loo_r2": (new_loo - old_loo) if pd.notna(old_loo) and pd.notna(new_loo) else np.nan,
        "delta_test_r2": (new_test - old_test) if pd.notna(old_test) and pd.notna(new_test) else np.nan,
        "original_min_r2": min(old_loo, old_test) if pd.notna(old_loo) and pd.notna(old_test) else np.nan,
        "new_min_r2": min(new_loo, new_test) if pd.notna(new_loo) and pd.notna(new_test) else np.nan,
        "accepted_or_retained": "new_final_saved",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    _atomic_write_csv(pd.DataFrame([row]), comp_dir / "v10_2_comparison.csv")


def run_incremental_column(
    rt_col: str,
    df_train_all: pd.DataFrame,
    feature_cols: Sequence[str],
    output_root: Path,
    logger: logging.Logger,
    stage_mode: str,
    resume: bool = True,
    force: bool = False,
    force_optimize: bool = False,
) -> Dict[str, Any]:
    col_tag = safe_col_tag(rt_col)
    col_dir = output_root / "model_building" / "columns" / col_tag
    tables_dir = col_dir / "tables"
    figs_dir = col_dir / "figures"
    models_dir = col_dir / "models"
    for d in [tables_dir, figs_dir, models_dir]:
        d.mkdir(parents=True, exist_ok=True)

    logger.info("\n%s", "#" * 78)
    logger.info("# Incremental column: %s | stage=%s | resume=%s | force=%s", rt_col, stage_mode, resume, force)
    logger.info("%s", "#" * 78)

    old_meta = load_final_metadata(rt_col, output_root)
    if old_meta and old_meta.get("pass_gate") and not force and not force_optimize and stage_mode in {"incremental", "near_miss", "stability_rescue", "ensemble"}:
        logger.info("  Existing model already passed the double gate; skipping. Use --force-optimize to continue anyway.")
        return _metadata_to_summary(old_meta, output_root)

    df_col = df_train_all.dropna(subset=[rt_col]).reset_index(drop=True)
    y_all = df_col[rt_col].values.astype(float)
    train_idx, test_idx = make_stratified_internal_split(y_all, TEST_SIZE, RANDOM_STATE)
    df_model = df_col.iloc[train_idx].reset_index(drop=True)
    df_test = df_col.iloc[test_idx].reset_index(drop=True)
    y_model = df_model[rt_col].values.astype(float)
    y_test = df_test[rt_col].values.astype(float)
    logger.info("  samples: total=%d, modeling=%d, internal_test=%d", len(df_col), len(df_model), len(df_test))

    if stage_mode == "diagnostics":
        run_residual_diagnostics(rt_col, df_model, y_model, col_dir, tables_dir, logger)
        if old_meta:
            return _metadata_to_summary(old_meta, output_root)
        return {"column": rt_col, "status": "diagnostics_only"}

    stage_results, metrics_frames, screen_frames = _load_existing_stage_results(
        tables_dir, df_model, y_model, df_test, y_test, feature_cols, logger
    )
    if not stage_results and not force:
        raise RuntimeError(f"No existing v10.1 stage results found for {rt_col}. Run v10.1/v10.2 baseline/deep first, or use ordinary --stage auto.")

    if stage_mode in {"near_miss", "incremental"}:
        should_run_near = True
        if stage_mode == "incremental" and old_meta:
            min_old = min(float(old_meta.get("loo_r2", -10)), float(old_meta.get("test_r2", -10)))
            should_run_near = min_old >= LOW_R2_FLOOR
        if should_run_near or force_optimize:
            logger.info("  Running/loading near_miss local refinement.")
            near = run_stage("near_miss", df_model, y_model, df_test, y_test, feature_cols,
                             NEAR_MISS_MAX_CANDIDATES, NEAR_MISS_SHORTLIST_SIZE, logger,
                             stage_dir=tables_dir / "near_miss", resume=resume, force=force)
            stage_results.append(near)
            metrics_frames.append(near["metrics_df"])
            screen_frames.append(("near_miss", near["screen_df"]))

    if stage_mode in {"stability_rescue", "incremental"}:
        should_run_stability = (stage_mode == "stability_rescue")
        if stage_mode == "incremental" and old_meta:
            min_old = min(float(old_meta.get("loo_r2", -10)), float(old_meta.get("test_r2", -10)))
            should_run_stability = min_old < LOW_R2_FLOOR
        if should_run_stability or force_optimize:
            logger.info("  Running/loading stability_rescue low-dimensional robust search.")
            stable = run_stage("stability_rescue", df_model, y_model, df_test, y_test, feature_cols,
                               STABILITY_RESCUE_MAX_CANDIDATES, STABILITY_RESCUE_SHORTLIST_SIZE, logger,
                               stage_dir=tables_dir / "stability_rescue", resume=resume, force=force)
            stage_results.append(stable)
            metrics_frames.append(stable["metrics_df"])
            screen_frames.append(("stability_rescue", stable["screen_df"]))

    if stage_mode in {"ensemble", "near_miss", "stability_rescue", "incremental"}:
        logger.info("  Running prediction-level top-model ensemble from existing/new candidates.")
        ens = run_prediction_level_ensemble_stage(tables_dir, df_model, y_model, df_test, y_test, feature_cols, logger)
        if ens is not None:
            stage_results.append(ens)
            metrics_frames.append(ens["metrics_df"])
            screen_frames.append(("ensemble", pd.DataFrame()))

    if not stage_results:
        raise RuntimeError(f"No stage result available for {rt_col}.")
    candidate_metrics_df = pd.concat(metrics_frames, ignore_index=True) if metrics_frames else _all_candidate_metrics_from_stages(tables_dir)
    final_res = choose_final_result(stage_results)
    new_summary = _save_final_artifacts(rt_col, col_dir, tables_dir, figs_dir, models_dir, output_root,
                                        final_res, candidate_metrics_df, screen_frames,
                                        df_col, df_model, df_test, y_model, feature_cols, logger)
    run_residual_diagnostics(rt_col, df_model, y_model, col_dir, tables_dir, logger)
    _save_incremental_comparison(rt_col, tables_dir, old_meta, new_summary)
    return new_summary

# -----------------------------------------------------------------------------
# Column pipeline
# -----------------------------------------------------------------------------

def choose_final_result(stage_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    rows = []
    for res in stage_results:
        r = res["best_row"].copy()
        r["result_index"] = len(rows)
        rows.append(r)
    df = pd.DataFrame(rows)
    best = select_best_candidate(df)
    return stage_results[int(best["result_index"])]


def _column_status_path(col_dir: Path) -> Path:
    return col_dir / "status.json"


def save_column_status(col_dir: Path, payload: Dict[str, Any]) -> None:
    payload = dict(payload)
    payload["last_update"] = datetime.now().isoformat(timespec="seconds")
    with open(_column_status_path(col_dir), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)


def load_column_status(col_dir: Path) -> Dict[str, Any]:
    p = _column_status_path(col_dir)
    if p.exists():
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _metadata_to_summary(meta: Dict[str, Any], output_root: Path) -> Dict[str, Any]:
    col_tag = safe_col_tag(meta["column"])
    return {
        "column": meta["column"],
        "best_model": meta.get("best_model"),
        "best_stage": meta.get("best_stage"),
        "pass_gate": meta.get("pass_gate"),
        "loo_cv_r2": meta.get("loo_r2"),
        "loo_cv_rmse": meta.get("loo_rmse"),
        "loo_cv_mae": meta.get("loo_mae"),
        "internal_test_r2": meta.get("test_r2"),
        "internal_test_rmse": meta.get("test_rmse"),
        "internal_test_mae": meta.get("test_mae"),
        "n_total": meta.get("n_total"),
        "n_modeling": meta.get("n_modeling"),
        "n_internal_test": meta.get("n_internal_test"),
        "n_features": meta.get("n_features"),
        "selected_features": meta.get("selected_features", []),
        "model_path": str(output_root / "model_building" / "columns" / col_tag / "models" / f"{col_tag}_final_model.pkl"),
    }


def load_final_metadata(rt_col: str, output_root: Path) -> Optional[Dict[str, Any]]:
    col_tag = safe_col_tag(rt_col)
    meta_file = output_root / "model_building" / "columns" / col_tag / "tables" / "final_model_metadata.json"
    if not meta_file.exists():
        return None
    with open(meta_file, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_final_artifacts(
    rt_col: str,
    col_dir: Path,
    tables_dir: Path,
    figs_dir: Path,
    models_dir: Path,
    output_root: Path,
    final_res: Dict[str, Any],
    candidate_metrics_df: pd.DataFrame,
    all_screen_results: List[Tuple[str, pd.DataFrame]],
    df_col: pd.DataFrame,
    df_model: pd.DataFrame,
    df_test: pd.DataFrame,
    y_model: np.ndarray,
    feature_cols: Sequence[str],
    logger: logging.Logger,
) -> Dict[str, Any]:
    col_tag = safe_col_tag(rt_col)
    final_row = final_res["best_row"].copy()
    final_model = final_res["best_model"]
    final_loo_pred = final_res["best_loo_pred"]
    final_test_pred = final_res["best_test_pred"]
    final_spec = final_res["best_spec"]

    if final_model is None:
        final_model = FittedQSRRModel(final_spec, feature_cols, logger=logger).fit(df_model, y_model)

    final_pass = bool(final_row["loo_cv_r2"] >= R2_THRESHOLD and final_row["internal_test_r2"] >= R2_THRESHOLD)
    logger.info("  FINAL: %s | LOO R²=%.4f | test R²=%.4f | pass=%s",
                final_row["model_name"], final_row["loo_cv_r2"], final_row["internal_test_r2"], final_pass)

    if SAVE_CANDIDATE_DETAILS:
        candidate_metrics_df.to_csv(tables_dir / "candidate_metrics.csv", index=False, encoding="utf-8-sig")
        for st, sdf in all_screen_results:
            if sdf is not None and not sdf.empty:
                sdf.to_csv(tables_dir / f"{st}_screen_results.csv", index=False, encoding="utf-8-sig")

    final_loo_pred.to_csv(tables_dir / "loo_cv_predictions.csv", index=False, encoding="utf-8-sig")
    final_test_pred.to_csv(tables_dir / "internal_test_predictions.csv", index=False, encoding="utf-8-sig")

    importance_df = final_model.feature_importance(df_model, y_model)
    importance_df.to_csv(tables_dir / "feature_importance.csv", index=False, encoding="utf-8-sig")

    ad_df = final_model.applicability_domain(df_model, y_model, final_loo_pred["y_pred"].values)
    ad_df.to_csv(tables_dir / "applicability_domain.csv", index=False, encoding="utf-8-sig")

    try:
        X_sel = pd.DataFrame(final_model.transform_X(df_model), columns=final_model.selected_features)
        X_sel.corr().to_csv(tables_dir / "selected_feature_correlation.csv", encoding="utf-8-sig")
    except Exception:
        pass

    metadata = {
        "column": rt_col,
        "best_model": str(final_row["model_name"]),
        "best_candidate_id": str(final_row["candidate_id"]),
        "best_stage": str(final_row["stage"]),
        "pass_gate": bool(final_pass),
        "loo_r2": float(final_row["loo_cv_r2"]),
        "loo_rmse": float(final_row["loo_cv_rmse"]),
        "loo_mae": float(final_row["loo_cv_mae"]),
        "test_r2": float(final_row["internal_test_r2"]),
        "test_rmse": float(final_row["internal_test_rmse"]),
        "test_mae": float(final_row["internal_test_mae"]),
        "n_total": int(len(df_col)),
        "n_modeling": int(len(df_model)),
        "n_internal_test": int(len(df_test)),
        "n_features": int(len(final_model.selected_features)),
        "selected_features": final_model.selected_features,
        "candidate_spec": spec_to_flat_dict(final_spec),
        "internal_test_size": TEST_SIZE,
        "model_selection_rule": "double gate: LOO CV R2 >= 0.85 and internal test R2 >= 0.85; otherwise weighted CV-dominant score",
    }
    with open(tables_dir / "final_model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)

    with open(models_dir / f"{col_tag}_final_model.pkl", "wb") as f:
        pickle.dump({"model": final_model, "metadata": metadata, "feature_cols": list(feature_cols)}, f)

    final_loo_pred.attrs["r2"] = float(final_row["loo_cv_r2"])
    final_loo_pred.attrs["rmse"] = float(final_row["loo_cv_rmse"])
    final_loo_pred.attrs["mae"] = float(final_row["loo_cv_mae"])
    final_test_pred.attrs["r2"] = float(final_row["internal_test_r2"])
    final_test_pred.attrs["rmse"] = float(final_row["internal_test_rmse"])
    final_test_pred.attrs["mae"] = float(final_row["internal_test_mae"])

    vis = QSRRVisualizer(figs_dir)
    vis.plot_prediction_scatter(final_loo_pred, final_test_pred, rt_col, metadata["best_model"])
    vis.plot_residuals(final_loo_pred, final_test_pred, metadata["best_model"])
    vis.plot_feature_importance(importance_df)
    vis.plot_model_comparison(candidate_metrics_df)
    vis.plot_williams(ad_df, metadata["best_model"])
    try:
        corr_df = pd.read_csv(tables_dir / "selected_feature_correlation.csv", index_col=0)
        vis.plot_correlation_heatmap(corr_df)
    except Exception:
        pass

    save_column_status(col_dir, {
        "column": rt_col,
        "status": "finalized" if final_pass else "unresolved",
        "baseline_done": (tables_dir / "baseline" / "baseline_candidate_metrics.csv").exists(),
        "deep_done": (tables_dir / "deep" / "deep_candidate_metrics.csv").exists(),
        "rescue_done": (tables_dir / "rescue" / "rescue_candidate_metrics.csv").exists(),
        "near_miss_done": (tables_dir / "near_miss" / "near_miss_candidate_metrics.csv").exists(),
        "stability_rescue_done": (tables_dir / "stability_rescue" / "stability_rescue_candidate_metrics.csv").exists(),
        "ensemble_done": (tables_dir / "ensemble" / "ensemble_candidate_metrics.csv").exists(),
        "finalized": True,
        "pass_gate": final_pass,
        "best_stage": metadata["best_stage"],
        "best_model": metadata["best_model"],
        "best_cv_r2": metadata["loo_r2"],
        "best_test_r2": metadata["test_r2"],
    })
    return _metadata_to_summary(metadata, output_root)


def run_column(
    rt_col: str,
    df_train_all: pd.DataFrame,
    feature_cols: Sequence[str],
    output_root: Path,
    logger: logging.Logger,
    stage_mode: str = "auto",
    resume: bool = False,
    force: bool = False,
    force_optimize: bool = False,
) -> Dict[str, Any]:
    col_tag = safe_col_tag(rt_col)
    col_dir = output_root / "model_building" / "columns" / col_tag
    tables_dir = col_dir / "tables"
    figs_dir = col_dir / "figures"
    models_dir = col_dir / "models"
    for d in [tables_dir, figs_dir, models_dir]:
        d.mkdir(parents=True, exist_ok=True)

    logger.info("\n%s", "#" * 78)
    logger.info("# Column: %s | stage=%s | resume=%s | force=%s | force_optimize=%s", rt_col, stage_mode, resume, force, force_optimize)
    logger.info("%s", "#" * 78)

    existing_meta = load_final_metadata(rt_col, output_root)
    if existing_meta and not force and not force_optimize:
        existing_stage = str(existing_meta.get("best_stage", ""))
        if stage_mode == "auto" or stage_mode == "baseline" or stage_mode == existing_stage:
            logger.info("  Existing final model found; skipping. Use --force to rerun or --force-optimize to continue optimization.")
            return _metadata_to_summary(existing_meta, output_root)

    df_col = df_train_all.dropna(subset=[rt_col]).reset_index(drop=True)
    y_all = df_col[rt_col].values.astype(float)
    train_idx, test_idx = make_stratified_internal_split(y_all, TEST_SIZE, RANDOM_STATE)
    df_model = df_col.iloc[train_idx].reset_index(drop=True)
    df_test = df_col.iloc[test_idx].reset_index(drop=True)
    y_model = df_model[rt_col].values.astype(float)
    y_test = df_test[rt_col].values.astype(float)
    logger.info("  samples: total=%d, modeling=%d, internal_test=%d", len(df_col), len(df_model), len(df_test))

    save_column_status(col_dir, {
        "column": rt_col,
        "status": "running",
        "stage_mode": stage_mode,
        "baseline_done": (tables_dir / "baseline" / "baseline_candidate_metrics.csv").exists(),
        "deep_done": (tables_dir / "deep" / "deep_candidate_metrics.csv").exists(),
        "rescue_done": (tables_dir / "rescue" / "rescue_candidate_metrics.csv").exists(),
        "finalized": False,
    })

    stage_results: List[Dict[str, Any]] = []
    all_candidate_metrics: List[pd.DataFrame] = []
    all_screen_results: List[Tuple[str, pd.DataFrame]] = []

    def get_or_run_stage(stage: str, max_candidates: int, shortlist_size: int) -> Dict[str, Any]:
        stage_dir = tables_dir / stage
        loaded = None if force else load_stage_result(stage, stage_dir, df_model, y_model, df_test, y_test, feature_cols, logger)
        if loaded is not None and resume:
            logger.info("  Loaded completed %s stage from disk.", stage)
            return loaded
        return run_stage(stage, df_model, y_model, df_test, y_test, feature_cols,
                         max_candidates, shortlist_size, logger,
                         stage_dir=stage_dir, resume=resume, force=force)

    try:
        # Baseline is needed as the reference for all modes except a forced stage-only rescue/deep with existing results.
        baseline = get_or_run_stage("baseline", MAX_BASELINE_CANDIDATES, BASELINE_SHORTLIST_SIZE)
        stage_results.append(baseline)
        all_candidate_metrics.append(baseline["metrics_df"])
        all_screen_results.append(("baseline", baseline["screen_df"]))
        b = baseline["best_row"]
        baseline_pass = bool(b["loo_cv_r2"] >= R2_THRESHOLD and b["internal_test_r2"] >= R2_THRESHOLD)
        logger.info("  baseline best: LOO R²=%.4f | test R²=%.4f | pass=%s", b["loo_cv_r2"], b["internal_test_r2"], baseline_pass)

        run_deep = False
        run_rescue = False
        if stage_mode == "baseline":
            run_deep = False
        elif stage_mode == "deep":
            run_deep = True
        elif stage_mode == "rescue":
            run_deep = True
            run_rescue = True
        elif stage_mode == "auto":
            run_deep = (not baseline_pass) or RUN_DEEP_FOR_PASSED_COLUMNS or force_optimize
        else:
            raise ValueError(f"Unsupported stage mode for run_column: {stage_mode}")

        if run_deep:
            logger.info("  Running/loading deep optimization.")
            deep = get_or_run_stage("deep", MAX_DEEP_CANDIDATES, DEEP_SHORTLIST_SIZE)
            stage_results.append(deep)
            all_candidate_metrics.append(deep["metrics_df"])
            all_screen_results.append(("deep", deep["screen_df"]))
            d = deep["best_row"]
            deep_pass = bool(d["loo_cv_r2"] >= R2_THRESHOLD and d["internal_test_r2"] >= R2_THRESHOLD)
            if stage_mode == "auto" and not deep_pass:
                run_rescue = True

        if run_rescue:
            logger.info("  Running/loading low-dimensional rescue optimization.")
            rescue = get_or_run_stage("rescue", max(240, MAX_DEEP_CANDIDATES // 2), max(24, DEEP_SHORTLIST_SIZE // 2))
            stage_results.append(rescue)
            all_candidate_metrics.append(rescue["metrics_df"])
            all_screen_results.append(("rescue", rescue["screen_df"]))

    except KeyboardInterrupt:
        save_column_status(col_dir, {
            "column": rt_col,
            "status": "interrupted",
            "stage_mode": stage_mode,
            "baseline_done": (tables_dir / "baseline" / "baseline_candidate_metrics.csv").exists(),
            "deep_done": (tables_dir / "deep" / "deep_candidate_metrics.csv").exists(),
            "rescue_done": (tables_dir / "rescue" / "rescue_candidate_metrics.csv").exists(),
            "finalized": False,
        })
        logger.warning("Column interrupted safely: %s. Resume with --column %s --stage %s --resume", rt_col, col_tag, stage_mode)
        raise

    candidate_metrics_df = pd.concat(all_candidate_metrics, ignore_index=True)
    final_res = choose_final_result(stage_results)
    return _save_final_artifacts(rt_col, col_dir, tables_dir, figs_dir, models_dir, output_root,
                                 final_res, candidate_metrics_df, all_screen_results,
                                 df_col, df_model, df_test, y_model, feature_cols, logger)


def rebuild_model_building_summary(output_root: Path, train_rt_cols: Sequence[str], logger: logging.Logger) -> pd.DataFrame:
    rows = []
    for rt_col in train_rt_cols:
        meta = load_final_metadata(rt_col, output_root)
        if meta:
            row = _metadata_to_summary(meta, output_root)
            rows.append(row)
    model_building_dir = output_root / "model_building"
    model_building_dir.mkdir(parents=True, exist_ok=True)
    if rows:
        summary_df = pd.DataFrame(rows)
        summary_df["selected_features"] = summary_df["selected_features"].apply(lambda x: ";".join(x) if isinstance(x, list) else x)
        summary_df.to_csv(model_building_dir / "all_columns_model_metrics.csv", index=False, encoding="utf-8-sig")
        QSRRVisualizer(model_building_dir / "figures").plot_all_columns_summary(summary_df)
    else:
        summary_df = pd.DataFrame()
    # Run status from per-column status.json
    status_rows = []
    for rt_col in train_rt_cols:
        col_dir = output_root / "model_building" / "columns" / safe_col_tag(rt_col)
        st = load_column_status(col_dir)
        if not st:
            st = {"column": rt_col, "status": "not_started"}
        status_rows.append(st)
    pd.DataFrame(status_rows).to_csv(model_building_dir / "run_status.csv", index=False, encoding="utf-8-sig")
    logger.info("Updated run status: %s", model_building_dir / "run_status.csv")
    return summary_df


def print_run_status(output_root: Path, train_rt_cols: Sequence[str]) -> None:
    rows = []
    for rt_col in train_rt_cols:
        col_dir = output_root / "model_building" / "columns" / safe_col_tag(rt_col)
        st = load_column_status(col_dir)
        if not st:
            st = {"column": rt_col, "status": "not_started"}
        rows.append(st)
    df = pd.DataFrame(rows)
    cols = [c for c in ["column", "status", "baseline_done", "deep_done", "rescue_done", "near_miss_done", "stability_rescue_done", "ensemble_done", "pass_gate", "best_stage", "best_model", "best_cv_r2", "best_test_r2", "last_update"] if c in df.columns]
    print(df[cols].to_string(index=False))

# -----------------------------------------------------------------------------
# Actual complex-sample application: not model building
# -----------------------------------------------------------------------------

def apply_to_real_samples(
    df_real: pd.DataFrame,
    train_rt_cols: Sequence[str],
    output_root: Path,
    logger: logging.Logger,
) -> None:
    logger.info("\n%s", "=" * 78)
    logger.info("Actual complex-sample application prediction")
    logger.info("%s", "=" * 78)
    app_dir = output_root / "real_sample_application"
    fig_dir = app_dir / "figures"
    tables_dir = app_dir / "tables"
    app_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    real_ids = get_compound_ids(df_real)
    pred_summary = pd.DataFrame({"compound_id": real_ids})
    rel_error_matrix = pd.DataFrame(index=real_ids)
    app_metric_rows = []

    for rt_col in train_rt_cols:
        col_tag = safe_col_tag(rt_col)
        model_file = output_root / "model_building" / "columns" / col_tag / "models" / f"{col_tag}_final_model.pkl"
        if not model_file.exists():
            logger.warning("  missing model for %s: %s", rt_col, model_file)
            continue
        with open(model_file, "rb") as f:
            payload = pickle.load(f)
        model: FittedQSRRModel = payload["model"]
        try:
            pred = model.predict(df_real)
        except Exception as e:
            logger.warning("  real-sample prediction failed for %s: %s", rt_col, e)
            pred = np.full(len(df_real), np.nan)
        pred_summary[f"{rt_col}_pred"] = pred

        # Real-sample actual RT columns, if available, are used only for application error analysis.
        real_rt_col = None
        if rt_col in df_real.columns:
            real_rt_col = rt_col
        else:
            for real_name, train_name in RT_COL_MAPPING.items():
                if train_name == rt_col and real_name in df_real.columns:
                    real_rt_col = real_name
                    break
        if real_rt_col is not None:
            actual = df_real[real_rt_col].values.astype(float)
            pred_summary[f"{rt_col}_actual"] = actual
            mask = np.isfinite(actual) & np.isfinite(pred)
            if mask.sum() >= 2:
                m = metrics_dict(actual[mask], pred[mask])
                app_metric_rows.append({
                    "column": rt_col,
                    "application_n": int(mask.sum()),
                    "application_rmse": m["rmse"],
                    "application_mae": m["mae"],
                    "application_mape": m["mape"],
                    # R2 is saved as descriptive application statistic only, not model-selection criterion.
                    "application_r2_descriptive": m["r2"],
                })
            rel_err = np.abs((actual - pred) / (actual + 1e-10)) * 100
            rel_error_matrix[rt_col] = rel_err

    pred_summary.to_csv(app_dir / "real_sample_prediction_summary.csv", index=False, encoding="utf-8-sig")
    if app_metric_rows:
        pd.DataFrame(app_metric_rows).to_csv(app_dir / "real_sample_application_metrics.csv", index=False, encoding="utf-8-sig")
    if not rel_error_matrix.empty:
        rel_error_matrix.to_csv(app_dir / "application_relative_error_matrix.csv", encoding="utf-8-sig")
        QSRRVisualizer(fig_dir).plot_application_error_heatmap(rel_error_matrix)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def normalize_column_token(token: str) -> str:
    token = str(token).strip()
    if token.upper().startswith("RT "):
        return token
    return f"RT {token}"


def resolve_requested_columns(args: argparse.Namespace, train_rt_cols: Sequence[str]) -> List[str]:
    if args.all:
        return list(train_rt_cols)
    raw: List[str] = []
    if args.column:
        raw.append(args.column)
    if args.columns:
        raw.extend(args.columns)
    if not raw and args.stage != "apply" and not args.status:
        # Safer default: do not silently run all 10 columns.
        raise ValueError("Please specify --column/--columns, or use --all explicitly. Use --status to inspect progress.")
    resolved = []
    lookup = {c.lower(): c for c in train_rt_cols}
    lookup.update({c.replace("RT ", "").lower(): c for c in train_rt_cols})
    lookup.update({safe_col_tag(c).lower(): c for c in train_rt_cols})
    for item in raw:
        key = str(item).strip().lower()
        if key in lookup:
            resolved.append(lookup[key])
            continue
        norm = normalize_column_token(item).lower()
        if norm in lookup:
            resolved.append(lookup[norm])
            continue
        raise ValueError(f"Unknown column: {item}. Available: {', '.join([c.replace('RT ', '') for c in train_rt_cols])}")
    # Preserve order and remove duplicates.
    out = []
    seen = set()
    for c in resolved:
        if c not in seen:
            out.append(c)
            seen.add(c)
    return out


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="QSRR v10.2: incremental optimization on existing v10.1 results.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--column", help="Run one chromatographic column, e.g. NBA or 'RT NBA'.")
    parser.add_argument("--columns", nargs="*", help="Run multiple columns, e.g. C18HCE NBA FC8HL.")
    parser.add_argument("--all", action="store_true", help="Run all RT columns explicitly.")
    parser.add_argument("--stage", choices=["auto", "baseline", "deep", "rescue", "incremental", "near_miss", "stability_rescue", "ensemble", "diagnostics", "apply"], default="auto",
                        help=("auto: baseline, then deep/rescue only if needed\n"
                              "baseline: run/finalize baseline only\n"
                              "deep: baseline + deep\n"
                              "rescue: baseline + deep + rescue\n"
                              "incremental: v10.2 load existing results, then add near_miss or stability_rescue plus ensemble\n"
                              "near_miss: v10.2 local refinement for columns close to 0.85\n"
                              "stability_rescue: v10.2 low-dimensional robust search for low-LOO columns\n"
                              "ensemble: v10.2 prediction-level top-model ensemble from existing candidates\n"
                              "diagnostics: residual/leverage/Cook's D diagnostics only\n"
                              "apply: actual complex-sample application prediction only"))
    parser.add_argument("--resume", action="store_true", help="Resume from saved candidate-level checkpoints.")
    parser.add_argument("--force", action="store_true", help="Ignore saved stage/final results and rerun selected work.")
    parser.add_argument("--force-rebuild", action="store_true", help="Alias for --force; mainly for v10.2 wording.")
    parser.add_argument("--force-optimize", action="store_true", help="Run deep optimization even if baseline/final model has already passed the double gate.")
    parser.add_argument("--completed-only", action="store_true", help="For --stage apply, apply only columns with completed final models.")
    parser.add_argument("--status", action="store_true", help="Print column run status and exit.")
    return parser.parse_args(argv)


def run_pipeline(argv: Optional[Sequence[str]] = None):
    args = parse_args(argv)
    if getattr(args, "force_rebuild", False):
        args.force = True
    t0 = time.time()
    output_root = Path(OUTPUT_DIR)
    output_root.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(output_root)

    logger.info("\n%s", "=" * 78)
    logger.info("QSRR pipeline v10.2: incremental optimization on existing v10.1 results")
    logger.info("%s", "=" * 78)
    logger.info("Target gate: LOO CV R² >= %.2f AND internal test R² >= %.2f", R2_THRESHOLD, R2_THRESHOLD)
    logger.info("Internal test size: %.0f%%", TEST_SIZE * 100)
    logger.info("Actual sample set is application-only and will not affect model building.")

    df_train = load_csv(TRAIN_DATA_FILE)
    train_rt_cols = get_rt_cols(df_train)
    feature_cols = get_feature_cols(df_train, train_rt_cols)
    logger.info("Loaded training data: %s", df_train.shape)
    logger.info("RT columns: %d | descriptors: %d", len(train_rt_cols), len(feature_cols))

    model_building_dir = output_root / "model_building"
    (model_building_dir / "figures").mkdir(parents=True, exist_ok=True)
    (model_building_dir / "columns").mkdir(parents=True, exist_ok=True)

    if args.status:
        rebuild_model_building_summary(output_root, train_rt_cols, logger)
        print_run_status(output_root, train_rt_cols)
        return

    if args.stage == "apply":
        if not Path(REAL_SAMPLE_FILE).exists():
            raise FileNotFoundError(f"Actual-sample file not found: {REAL_SAMPLE_FILE}")
        df_real = load_csv(REAL_SAMPLE_FILE)
        if args.completed_only:
            selected_cols = [c for c in train_rt_cols if load_final_metadata(c, output_root) is not None]
        else:
            selected_cols = resolve_requested_columns(args, train_rt_cols) if (args.column or args.columns or args.all) else train_rt_cols
        logger.info("Applying completed models to actual complex-sample set for %d columns.", len(selected_cols))
        apply_to_real_samples(df_real, selected_cols, output_root, logger)
        logger.info("Application prediction complete.")
        return

    selected_cols = resolve_requested_columns(args, train_rt_cols)
    summary_rows = []
    try:
        for i, rt_col in enumerate(selected_cols, start=1):
            logger.info("\nRunning requested column %d/%d", i, len(selected_cols))
            try:
                if args.stage in {"incremental", "near_miss", "stability_rescue", "ensemble", "diagnostics"}:
                    row = run_incremental_column(rt_col, df_train, feature_cols, output_root, logger,
                                                 stage_mode=args.stage, resume=True if args.resume or args.stage in {"incremental", "ensemble", "diagnostics"} else args.resume,
                                                 force=args.force, force_optimize=args.force_optimize)
                else:
                    row = run_column(rt_col, df_train, feature_cols, output_root, logger,
                                     stage_mode=args.stage, resume=args.resume, force=args.force,
                                     force_optimize=args.force_optimize)
                summary_rows.append(row)
            except KeyboardInterrupt:
                logger.warning("Run interrupted by user. Completed work has been checkpointed.")
                break
            except Exception as e:
                logger.error("Column failed: %s | %s", rt_col, e)
                logger.error(traceback.format_exc())
                col_dir = output_root / "model_building" / "columns" / safe_col_tag(rt_col)
                save_column_status(col_dir, {
                    "column": rt_col,
                    "status": "failed",
                    "error": str(e),
                    "baseline_done": (col_dir / "tables" / "baseline" / "baseline_candidate_metrics.csv").exists(),
                    "deep_done": (col_dir / "tables" / "deep" / "deep_candidate_metrics.csv").exists(),
                    "rescue_done": (col_dir / "tables" / "rescue" / "rescue_candidate_metrics.csv").exists(),
                    "finalized": False,
                })
            gc.collect()
    finally:
        summary_df = rebuild_model_building_summary(output_root, train_rt_cols, logger)
        with open(model_building_dir / "pipeline_summary.json", "w", encoding="utf-8") as f:
            json.dump({
                "version": "10.2.1_incremental_diagnostics_patch",
                "timestamp": datetime.now().isoformat(),
                "r2_threshold": R2_THRESHOLD,
                "internal_test_size": TEST_SIZE,
                "screen_cv_folds": SCREEN_CV_FOLDS,
                "final_cv": "LOO",
                "actual_sample_policy": "application only; not used for model building or selection",
                "selected_columns_this_run": selected_cols,
                "stage_mode": args.stage,
                "total_time_min": (time.time() - t0) / 60,
            }, f, indent=2, ensure_ascii=False, default=str)

    logger.info("\n%s", "=" * 78)
    logger.info("Pipeline command complete. Total time: %.1f min", (time.time() - t0) / 60)
    logger.info("Output root: %s", output_root.resolve())
    logger.info("Use --status to inspect column progress.")
    logger.info("%s", "=" * 78)

if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parents[2]
    os.chdir(script_dir)
    run_pipeline()
