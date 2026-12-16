# Manuscript use: Table 1; Table S3; Figure 2; Table S4 for peak-shape validation.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.
"""Regenerate QSRR v10.2 figures without retraining models.

Examples:
    python plot_only_v10_2.py --all
    python plot_only_v10_2.py --column NBA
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
import json
import os
from pathlib import Path

import pandas as pd

from qsrr_config import OUTPUT_DIR
from qsrr_visualization import QSRRVisualizer, regenerate_figures_from_tables


def safe_col_tag(rt_col: str) -> str:
    return rt_col.replace("RT ", "").replace(" ", "_").replace("/", "_").replace("\\", "_")


def regenerate_one_column(output_dir: str | Path, column_token: str) -> None:
    output_dir = Path(output_dir)
    tag = safe_col_tag(column_token if column_token.startswith("RT ") else f"RT {column_token}")
    col_dir = output_dir / "model_building" / "columns" / tag
    if not col_dir.exists():
        # Allow exact folder tag too.
        col_dir = output_dir / "model_building" / "columns" / column_token
    tables = col_dir / "tables"
    figs = col_dir / "figures"
    if not tables.exists():
        raise FileNotFoundError(f"No saved tables found for column: {column_token}")

    meta_path = tables / "final_model_metadata.json"
    meta = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    vis = QSRRVisualizer(figs)

    cv_file = tables / "loo_cv_predictions.csv"
    test_file = tables / "internal_test_predictions.csv"
    if cv_file.exists():
        cv_df = pd.read_csv(cv_file)
        test_df = pd.read_csv(test_file) if test_file.exists() else None
        metric_map = {
            "loo": cv_df,
            "test": test_df,
        }
        for prefix, df in metric_map.items():
            if df is None:
                continue
            for metric in ["r2", "rmse", "mae"]:
                key = f"{prefix}_{metric}"
                if key in meta:
                    df.attrs[metric] = float(meta[key])
        vis.plot_prediction_scatter(cv_df, test_df, meta.get("column", col_dir.name), meta.get("best_model", "model"))
        vis.plot_residuals(cv_df, test_df, meta.get("best_model", "model"))

    metrics_file = tables / "candidate_metrics.csv"
    if metrics_file.exists():
        vis.plot_model_comparison(pd.read_csv(metrics_file))
    imp_file = tables / "feature_importance.csv"
    if imp_file.exists():
        vis.plot_feature_importance(pd.read_csv(imp_file))
    ad_file = tables / "applicability_domain.csv"
    if ad_file.exists():
        vis.plot_williams(pd.read_csv(ad_file), meta.get("best_model", "model"))
    corr_file = tables / "selected_feature_correlation.csv"
    if corr_file.exists():
        vis.plot_correlation_heatmap(pd.read_csv(corr_file, index_col=0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate v10.2 figures without retraining.")
    parser.add_argument("--column", help="Regenerate figures for one column, e.g. NBA or C18HCE.")
    parser.add_argument("--all", action="store_true", help="Regenerate all available figures.")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parents[2]
    os.chdir(script_dir)
    if args.column:
        regenerate_one_column(OUTPUT_DIR, args.column)
        print(f"Figures regenerated for: {args.column}")
    else:
        regenerate_figures_from_tables(OUTPUT_DIR)
        print(f"Figures regenerated from saved tables under: {Path(OUTPUT_DIR).resolve()}")


if __name__ == "__main__":
    main()
