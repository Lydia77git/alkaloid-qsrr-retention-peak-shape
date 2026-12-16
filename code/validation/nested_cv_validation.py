# Manuscript use: Table 1; Table S3; Figure 2; Table S4 for peak-shape validation.
# Inputs: training RT, descriptors and saved model settings. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: 42. Typical runtime: up to 12.7 hours for full nested CV, or about 29 seconds per bootstrap draw.
"""
Nested cross-validation estimate of selection-corrected generalization.
=======================================================================

WHY THIS EXISTS
---------------
The main pipeline reports LOO CV R2 and internal-hold-out R2 for the *winning*
candidate, where the winner is chosen (by ``selection_score``) out of hundreds of
candidate pipelines. Because the same LOO/internal-test scores drive both the
selection AND the reporting, the headline LOO R2 is an optimistically biased
estimate of true generalization (classic "selection on the validation score").

This script quantifies that optimism with a proper *nested* CV:

    for each OUTER fold:
        outer_train, outer_test = split(all data for the column)
        # the ENTIRE model-selection procedure is re-run using ONLY outer_train
        inner_model, inner_test = stratified_internal_split(outer_train)
        best_spec = run_stage("baseline", inner_model, inner_test)   # screen -> LOO -> select
        model = FittedQSRRModel(best_spec).fit(outer_train)          # refit on full outer_train
        pred[outer_test] = model.predict(outer_test)                 # outer_test never seen
    nested_cv_r2 = R2(y, pred over all outer folds)

The outer-test predictions are produced by a selection procedure that never saw
them, so ``nested_cv_r2`` is an (approximately) unbiased generalization estimate.
Comparing it with the reported LOO R2 reveals the magnitude of selection optimism.

SCOPE / HONESTY NOTES
---------------------
* The inner selection replicates the BASELINE search stage (the common, tractable
  core of the real procedure). Columns whose final model came from the baseline
  stage (e.g. C18HD, SILICA, XAmide, CYS) are replicated faithfully; for columns
  that additionally used deep/ensemble search, the baseline-stage nested estimate
  is a representative proxy and, if anything, a lower bound on the true optimism.
* Nothing here modifies the finalized pipeline or its outputs. This is a read-only
  add-on that imports the existing, unmodified modeling logic and writes only to
  ``analysis_output/retention_pipeline/validation_nested_cv``.

USAGE
-----
    python nested_cv_validation.py                       # default: 3 representative columns, 5 outer folds
    python nested_cv_validation.py --columns "RT XAmide" --outer-folds 2 --max-candidates 40 --shortlist 8   # smoke test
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
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

import qsrr_config as cfg
from qsrr_pipeline_v10_2 import (
    setup_logger,
    load_csv,
    get_rt_cols,
    get_feature_cols,
    make_stratified_internal_split,
    run_stage,
    FittedQSRRModel,
    metrics_dict,
    safe_col_tag,
)

DEFAULT_COLUMNS = ["RT XAmide", "RT C18HD", "RT C8CE"]
OUT_DIR = cfg.OUTPUT_DIR / "validation_nested_cv"


def nested_cv_for_column(
    rt_col: str,
    df_all: pd.DataFrame,
    feature_cols,
    logger,
    outer_folds: int,
    max_candidates: int,
    shortlist: int,
):
    df_col = df_all.dropna(subset=[rt_col]).reset_index(drop=True)
    y_all = df_col[rt_col].values.astype(float)
    n = len(df_col)
    # Namespace the output directory by run configuration so that different
    # (outer_folds, max_candidates) settings (e.g. a smoke test vs the real run)
    # never reuse each other's stale stage checkpoints under resume=True.
    col_dir = OUT_DIR / f"{safe_col_tag(rt_col)}_of{outer_folds}_mc{max_candidates}"
    col_dir.mkdir(parents=True, exist_ok=True)

    outer = KFold(n_splits=min(outer_folds, n), shuffle=True, random_state=cfg.RANDOM_STATE)
    oof_pred = np.full(n, np.nan)
    fold_rows = []

    for k, (tr_idx, te_idx) in enumerate(outer.split(df_col), start=1):
        outer_train = df_col.iloc[tr_idx].reset_index(drop=True)
        outer_test = df_col.iloc[te_idx].reset_index(drop=True)
        y_tr = outer_train[rt_col].values.astype(float)
        y_te = outer_test[rt_col].values.astype(float)

        # Inner split mirrors exactly what the real pipeline does on its training data.
        in_tr, in_te = make_stratified_internal_split(y_tr, cfg.TEST_SIZE, cfg.RANDOM_STATE)
        inner_model = outer_train.iloc[in_tr].reset_index(drop=True)
        inner_test = outer_train.iloc[in_te].reset_index(drop=True)
        y_im = inner_model[rt_col].values.astype(float)
        y_it = inner_test[rt_col].values.astype(float)

        stage_dir = col_dir / f"fold{k}_baseline"
        res = run_stage(
            "baseline",
            inner_model, y_im,
            inner_test, y_it,
            feature_cols,
            max_candidates, shortlist,
            logger,
            stage_dir=stage_dir,
            resume=True,
            force=False,
        )
        best_spec = res["best_spec"]

        # Refit the selected pipeline on the FULL outer-train, then predict the held-out outer-test.
        model = FittedQSRRModel(best_spec, feature_cols, logger=logger).fit(outer_train, y_tr)
        pred = model.predict(outer_test)
        oof_pred[te_idx] = pred

        m = metrics_dict(y_te, pred)
        fold_rows.append({
            "column": rt_col,
            "fold": k,
            "n_outer_train": len(outer_train),
            "n_outer_test": len(outer_test),
            "selected_model": best_spec.model_name,
            "selected_n_features": best_spec.n_features,
            "selected_fs": best_spec.feature_selection,
            "selected_transform": best_spec.target_transform,
            "outer_test_r2": m["r2"],
            "outer_test_rmse": m["rmse"],
            "outer_test_mae": m["mae"],
        })
        logger.info("  [%s] outer fold %d/%d: test R2=%.4f rmse=%.4f model=%s",
                    rt_col, k, outer.get_n_splits(), m["r2"], m["rmse"], best_spec.model_name)

    overall = metrics_dict(y_all, oof_pred)
    oof_df = pd.DataFrame({
        "row_index": df_col.index.values,
        "y_true": y_all,
        "y_pred_nested": oof_pred,
        "residual": y_all - oof_pred,
        "abs_error": np.abs(y_all - oof_pred),
    })
    oof_df.to_csv(col_dir / "nested_cv_oof_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_rows).to_csv(col_dir / "nested_cv_fold_details.csv", index=False, encoding="utf-8-sig")
    return overall, fold_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--columns", nargs="*", default=None, help="RT column names; default = 3 representative columns")
    ap.add_argument("--outer-folds", type=int, default=5)
    ap.add_argument("--max-candidates", type=int, default=cfg.MAX_BASELINE_CANDIDATES)
    ap.add_argument("--shortlist", type=int, default=cfg.BASELINE_SHORTLIST_SIZE)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(OUT_DIR)
    df_all = load_csv(cfg.TRAIN_DATA_FILE)
    rt_cols = get_rt_cols(df_all)
    feature_cols = get_feature_cols(df_all, rt_cols)
    logger.info("Loaded %d compounds, %d RT columns, %d descriptors", len(df_all), len(rt_cols), len(feature_cols))

    columns = args.columns if args.columns else DEFAULT_COLUMNS
    summary = []
    for rt_col in columns:
        if rt_col not in df_all.columns:
            logger.warning("Column %s not found; skipping", rt_col)
            continue
        t0 = time.time()
        logger.info("\n==== Nested CV: %s | outer_folds=%d | max_candidates=%d ====",
                    rt_col, args.outer_folds, args.max_candidates)
        overall, fold_rows = nested_cv_for_column(
            rt_col, df_all, feature_cols, logger,
            args.outer_folds, args.max_candidates, args.shortlist,
        )
        elapsed = time.time() - t0
        summary.append({
            "column": rt_col,
            "nested_cv_r2": overall["r2"],
            "nested_cv_rmse": overall["rmse"],
            "nested_cv_mae": overall["mae"],
            "n": overall["n"],
            "outer_folds": args.outer_folds,
            "max_candidates": args.max_candidates,
            "elapsed_sec": round(elapsed, 1),
        })
        logger.info("==== %s done: nested CV R2=%.4f rmse=%.4f (%.0fs) ====",
                    rt_col, overall["r2"], overall["rmse"], elapsed)
        # Write/refresh the summary after each column so partial progress is preserved.
        pd.DataFrame(summary).to_csv(OUT_DIR / "nested_cv_summary.csv", index=False, encoding="utf-8-sig")

    logger.info("\nAll done. Summary written to %s", OUT_DIR / "nested_cv_summary.csv")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
