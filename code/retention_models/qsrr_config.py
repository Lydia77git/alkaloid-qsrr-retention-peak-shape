# Manuscript use: Table 1; Table S3; Figure 2; Table S4 for peak-shape validation.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.
"""
QSRR pipeline v10 configuration
================================
模型构建与实际样品应用严格分离。
- RT_data.csv: 仅用于模型构建、LOO CV 和 15% internal test
- RT_descriptors_final.csv: 仅用于复杂样品实际应用预测，不参与调参、模型选择或重训
"""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)


from pathlib import Path

# -----------------------------
# Input / output
# -----------------------------
TRAIN_DATA_FILE = "data/RT_data.csv"
REAL_SAMPLE_FILE = "data/RT_descriptors_final.csv"
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "analysis_output/retention_pipeline"

# 预测集与训练集 RT 列名不一致时的映射：real sample column -> training column
RT_COL_MAPPING = {"RT Xamide": "RT XAmide"}

# -----------------------------
# Global validation policy
# -----------------------------
R2_THRESHOLD = 0.85
TEST_SIZE = 0.15
RANDOM_STATE = 42

# 100 个左右小样本：最终 CV 评价用 LOO；大规模候选筛选用 K-fold 加速。
SCREEN_CV_FOLDS = 5

# 候选数量控制。想更彻底优化时可以调大，但运行时间会明显增加。
MAX_BASELINE_CANDIDATES = 240
MAX_DEEP_CANDIDATES = 720
BASELINE_SHORTLIST_SIZE = 24
DEEP_SHORTLIST_SIZE = 48

# 若 baseline 已双达标，默认不再跑 deep optimization，避免把已合格色谱柱改坏。
RUN_DEEP_FOR_PASSED_COLUMNS = False

# 是否保存每个候选模型的明细表现。
SAVE_CANDIDATE_DETAILS = True

# -----------------------------
# Preprocessing / feature grids
# -----------------------------
BASELINE_PREPROCESS_GRID = {
    "n_features": [6, 8, 10, 12, 15, 20],
    "corr_threshold": [0.85, 0.90, 0.95, 0.98],
    "feature_selection": ["f_regression", "mi", "lasso", "rfe"],
    "target_transform": ["none", "sqrt", "log1p"],
}

DEEP_PREPROCESS_GRID = {
    "n_features": [5, 6, 7, 8, 9, 10, 12, 15, 18, 20, 25],
    "corr_threshold": [0.80, 0.85, 0.90, 0.92, 0.95, 0.98, 1.00],
    "feature_selection": ["f_regression", "mi", "lasso", "rfe", "elasticnet"],
    "target_transform": ["none", "sqrt", "log1p", "boxcox", "yeo_johnson"],
}

# 低维稳健救援网格：用于 CV/test 任一小于 0.85 的列。
# 该网格刻意偏向低特征数、强去相关、稳健模型，以抑制过拟合。
RESCUE_PREPROCESS_GRID = {
    "n_features": [5, 6, 8, 10, 12, 15],
    "corr_threshold": [0.80, 0.85, 0.90, 0.95],
    "feature_selection": ["f_regression", "mi", "lasso", "elasticnet"],
    "target_transform": ["none", "sqrt", "log1p", "yeo_johnson"],
}

# -----------------------------
# Model selection score
# -----------------------------
# 用户已确认：test 只有约 15 个样本，可信度不应高于 CV。
MODEL_SELECTION_WEIGHTS = {
    "loo_cv_r2": 0.60,
    "internal_test_r2": 0.30,
    "gap_penalty": 0.10,
}

# -----------------------------
# Plot output
# -----------------------------
FIG_FORMATS = ["svg"]
DPI = 300

# -----------------------------
# v10.2 incremental optimization
# -----------------------------
# These stages are meant to be run after v10.1 has already produced baseline/deep/rescue results.
# Existing completed stages are loaded from analysis_output/retention_pipeline and are not recomputed unless --force-rebuild is used.
NEAR_MISS_MAX_CANDIDATES = 360
NEAR_MISS_SHORTLIST_SIZE = 36
STABILITY_RESCUE_MAX_CANDIDATES = 480
STABILITY_RESCUE_SHORTLIST_SIZE = 40
ENSEMBLE_TOP_K_VALUES = [3, 5, 7, 10]
ENSEMBLE_WEIGHTING_MODES = ["mean", "loo_r2", "min_r2", "selection_score"]
LOW_R2_FLOOR = 0.80

# Local/near-threshold search: moderate size, centered on models that often work for near-miss columns.
NEAR_MISS_PREPROCESS_GRID = {
    "n_features": [8, 10, 12, 15, 18, 20, 25],
    "corr_threshold": [0.85, 0.90, 0.92, 0.95, 0.98, 1.00],
    "feature_selection": ["f_regression", "mi", "lasso", "elasticnet", "rfe"],
    "target_transform": ["none", "sqrt", "log1p", "yeo_johnson"],
}

# Stability rescue: deliberately low-dimensional and robust for low-LOO columns such as C8CE.
STABILITY_RESCUE_PREPROCESS_GRID = {
    "n_features": [5, 6, 8, 10, 12],
    "corr_threshold": [0.80, 0.85, 0.90, 0.95],
    "feature_selection": ["f_regression", "mi", "lasso", "elasticnet", "rfe"],
    "target_transform": ["none", "sqrt", "log1p", "yeo_johnson"],
}
