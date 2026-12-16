# Manuscript use: Table 1; Table S3; Figure 2; Table S4 for peak-shape validation.
# Inputs: training RT, descriptors and saved model settings. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: 42. Typical runtime: up to 12.7 hours for full nested CV, or about 29 seconds per bootstrap draw.
"""Combine complete RETENTION_NESTED and RETENTION_RESAMPLING records into the article's validation tables."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

import numpy as np
import pandas as pd

from paths import RESULTS, load_pipeline, report_section


def write_tables():
    nested = pd.read_csv(RESULTS / "retention_nested_cv/nested_cv_summary.csv")
    output = RESULTS / "retention_bootstrap_repeated_cv"
    resampling = pd.read_csv(output / "summary.csv")
    cv = resampling.loc[resampling.method == "repeated_cv", [
        "column", "r2_mean", "r2_sd", "rmse_mean", "rmse_sd"
    ]].rename(columns={m:f"repeated_cv_{m}" for m in ("r2_mean","r2_sd","rmse_mean","rmse_sd")})
    baseline = nested[["column", "n", "original_LOO_R2", "original_LOO_RMSE", "nested_cv_r2", "nested_cv_rmse"]]
    table = baseline.merge(cv, on="column", validate="one_to_one")
    fields = ["column", "n", "original_LOO_R2", "original_LOO_RMSE", "repeated_cv_r2_mean", "repeated_cv_r2_sd",
              "repeated_cv_rmse_mean", "repeated_cv_rmse_sd", "nested_cv_r2", "nested_cv_rmse"]
    assert len(table) == len(nested) == 10 and np.isfinite(table[fields[1:]].to_numpy()).all()
    pipeline = load_pipeline()
    pipeline._atomic_write_csv(table[fields], output/"retention_performance_summary.csv")
    pipeline._atomic_write_csv(nested[["column","n","original_holdout_R2","original_holdout_RMSE"]],
                               output/"internal_holdout_SI.csv")
    body = ["## 修订版表 1 草稿", "",
            "| 柱 | n | 原 LOO R² | 原 LOO RMSE（min） | 重复五折 R² | 重复五折 RMSE（min） | 嵌套 R² | 嵌套 RMSE（min） |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in table.itertuples():
        body.append(f"| {r.column} | {r.n} | {r.original_LOO_R2:.3f} | {r.original_LOO_RMSE:.3f} | "
                    f"{r.repeated_cv_r2_mean:.3f} ± {r.repeated_cv_r2_sd:.3f} | "
                    f"{r.repeated_cv_rmse_mean:.3f} ± {r.repeated_cv_rmse_sd:.3f} | "
                    f"{r.nested_cv_r2:.3f} | {r.nested_cv_rmse:.3f} |")
    body.extend(["", "[表 1 数据](results/detailed_outputs/retention_bootstrap_repeated_cv/retention_performance_summary.csv) · [SI 原留出集](results/detailed_outputs/retention_bootstrap_repeated_cv/internal_holdout_SI.csv)"])
    report_section("revision-table-1", "\n".join(body))
