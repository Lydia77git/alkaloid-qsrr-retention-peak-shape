# Manuscript use: Table 1; Table S3; Figure 2; Table S4 for peak-shape validation.
# Inputs: training RT, descriptors and saved model settings. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: 42. Typical runtime: up to 12.7 hours for full nested CV, or about 29 seconds per bootstrap draw.
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Y-randomization and descriptor-space applicability-domain validation for QSRR.

This script is intentionally independent from the main training pipeline. It
does not retrain or overwrite final models; it reads the existing final metadata
and writes validation outputs under analysis_output/retention_pipeline/validation by default.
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
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import pairwise_distances


def _as_2d_float_array(x: Any) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError("Expected a 2D numeric matrix")
    return arr


def _standardize_with_training(X_train: np.ndarray, X_query: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    X_train = _as_2d_float_array(X_train)
    X_query = _as_2d_float_array(X_query)
    if X_train.shape[1] != X_query.shape[1]:
        raise ValueError("Training and query matrices must have the same number of columns")

    train = X_train.copy()
    query = X_query.copy()
    train[~np.isfinite(train)] = np.nan
    query[~np.isfinite(query)] = np.nan
    col_mean = np.nanmean(train, axis=0)
    col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)

    train = np.where(np.isfinite(train), train, col_mean)
    query = np.where(np.isfinite(query), query, col_mean)

    col_std = np.nanstd(train, axis=0)
    col_std = np.where((np.isfinite(col_std)) & (col_std > 1e-12), col_std, 1.0)
    return (train - col_mean) / col_std, (query - col_mean) / col_std


def descriptor_distance_ad(
    X_train: Any,
    X_query: Any,
    percentile: float = 0.95,
    query_ids: Optional[Sequence[Any]] = None,
    train_ids: Optional[Sequence[Any]] = None,
) -> pd.DataFrame:
    """Nearest-neighbor descriptor-space AD using training LOO distances.

    The threshold is the selected percentile of leave-one-out nearest-neighbor
    distances within the training set. Query samples are inside AD when their
    nearest training-set distance is no larger than this threshold.
    """
    if not 0 < percentile <= 1:
        raise ValueError("percentile must be in (0, 1]")
    train_z, query_z = _standardize_with_training(X_train, X_query)
    n_train = train_z.shape[0]
    n_query = query_z.shape[0]
    if n_train < 2:
        raise ValueError("At least two training samples are required for distance AD")

    train_dist = pairwise_distances(train_z, train_z, metric="euclidean")
    np.fill_diagonal(train_dist, np.inf)
    train_nn = np.min(train_dist, axis=1)
    finite_train_nn = train_nn[np.isfinite(train_nn)]
    threshold = float(np.quantile(finite_train_nn, percentile)) if len(finite_train_nn) else math.inf

    query_dist = pairwise_distances(query_z, train_z, metric="euclidean")
    nearest_idx = np.argmin(query_dist, axis=1)
    query_nn = query_dist[np.arange(n_query), nearest_idx]
    if query_ids is None:
        query_ids = list(range(n_query))
    if train_ids is None:
        train_ids = list(range(n_train))

    out = pd.DataFrame({
        "query_id": list(query_ids),
        "nearest_training_id": [train_ids[int(i)] for i in nearest_idx],
        "nearest_training_index": nearest_idx.astype(int),
        "nn_distance": query_nn.astype(float),
        "ad_threshold": threshold,
        "in_ad": query_nn <= threshold,
    })
    out.attrs["threshold"] = threshold
    out.attrs["train_nn_mean"] = float(np.mean(finite_train_nn)) if len(finite_train_nn) else np.nan
    out.attrs["train_nn_median"] = float(np.median(finite_train_nn)) if len(finite_train_nn) else np.nan
    return out


def summarize_y_randomization(
    column: str,
    observed_r2: float,
    randomized_r2: Sequence[float],
    observed_rmse: float = np.nan,
    randomized_rmse: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Summarize randomized-label performance against the observed model."""
    r2 = np.asarray(randomized_r2, dtype=float)
    r2 = r2[np.isfinite(r2)]
    if randomized_rmse is None:
        rmse = np.asarray([], dtype=float)
    else:
        rmse = np.asarray(randomized_rmse, dtype=float)
        rmse = rmse[np.isfinite(rmse)]

    n = int(len(r2))
    if n:
        empirical_p = float((np.sum(r2 >= observed_r2) + 1) / (n + 1))
        r2_mean = float(np.mean(r2))
        r2_median = float(np.median(r2))
        r2_max = float(np.max(r2))
        delta = float(observed_r2 - r2_mean)
    else:
        empirical_p = np.nan
        r2_mean = np.nan
        r2_median = np.nan
        r2_max = np.nan
        delta = np.nan

    return {
        "column": column,
        "observed_r2": float(observed_r2) if np.isfinite(observed_r2) else np.nan,
        "observed_rmse": float(observed_rmse) if np.isfinite(observed_rmse) else np.nan,
        "n_permutations": n,
        "randomized_r2_mean": r2_mean,
        "randomized_r2_median": r2_median,
        "randomized_r2_max": r2_max,
        "observed_minus_randomized_mean_r2": delta,
        "empirical_p_ge_observed_r2": empirical_p,
        "randomized_rmse_mean": float(np.mean(rmse)) if len(rmse) else np.nan,
        "randomized_rmse_median": float(np.median(rmse)) if len(rmse) else np.nan,
    }


def load_y_randomization_progress(progress_path: Path) -> Tuple[List[Dict[str, Any]], set]:
    if not progress_path.exists():
        return [], set()
    df = pd.read_csv(progress_path)
    if df.empty or "permutation" not in df.columns:
        return [], set()
    completed = set(int(v) for v in df["permutation"].dropna().astype(int).tolist())
    return df.to_dict("records"), completed


def write_y_randomization_progress(progress_path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values("permutation").to_csv(progress_path, index=False, encoding="utf-8-sig")


def setup_logger() -> logging.Logger:
    for handler in list(logging.root.handlers):
        logging.root.removeHandler(handler)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    return logging.getLogger("qsrr_validation")


def import_pipeline_module():
    import qsrr_pipeline_v10_2 as pipe
    return pipe


def normalize_requested_column(token: str, rt_cols: Sequence[str]) -> str:
    token = str(token).strip()
    if token in rt_cols:
        return token
    if not token.upper().startswith("RT "):
        token = "RT " + token
    aliases = {"RT Xamide": "RT XAmide", "RT SILICA": "RT SILICA"}
    token = aliases.get(token, token)
    if token not in rt_cols:
        raise ValueError(f"Column not found in training data: {token}")
    return token


def read_final_metadata(pipe, rt_col: str, output_root: Path) -> Optional[Dict[str, Any]]:
    return pipe.load_final_metadata(rt_col, output_root)


def metadata_to_candidate_spec(pipe, meta: Dict[str, Any]):
    candidate_spec = meta.get("candidate_spec", {})
    row = pd.Series({
        "candidate_id": meta.get("best_candidate_id", "final_model"),
        "stage": meta.get("best_stage", "baseline"),
        "model_name": meta.get("best_model"),
        "n_features": candidate_spec.get("n_features", meta.get("n_features", 10)),
        "corr_threshold": candidate_spec.get("corr_threshold", 0.95),
        "feature_selection": candidate_spec.get("feature_selection", "f_regression"),
        "target_transform": candidate_spec.get("target_transform", "none"),
        "model_params": candidate_spec.get("model_params", "{}"),
    })
    return pipe.spec_from_metrics_row(row)


def load_member_specs_from_ensemble_metadata(pipe, meta: Dict[str, Any], tables_dir: Path, logger: logging.Logger):
    candidate_spec = meta.get("candidate_spec", {})
    params_raw = candidate_spec.get("model_params", "{}")
    try:
        params = json.loads(params_raw) if isinstance(params_raw, str) else dict(params_raw)
    except Exception:
        params = {}
    labels = params.get("members", [])
    weights = params.get("weights", [])
    specs = []
    kept_labels = []
    kept_weights = []

    all_metrics_path = tables_dir / "candidate_metrics.csv"
    all_metrics = pd.read_csv(all_metrics_path) if all_metrics_path.exists() else pd.DataFrame()
    for i, label in enumerate(labels):
        try:
            stage, candidate_id, _model_name = str(label).split(":", 2)
        except ValueError:
            logger.warning("Cannot parse ensemble member label: %s", label)
            continue
        stage_metrics_path = tables_dir / stage / f"{stage}_candidate_metrics.csv"
        if stage_metrics_path.exists():
            metrics_df = pd.read_csv(stage_metrics_path)
        else:
            metrics_df = all_metrics
        if metrics_df.empty or "candidate_id" not in metrics_df.columns:
            logger.warning("No metrics available for ensemble member: %s", label)
            continue
        matched = metrics_df[metrics_df["candidate_id"].astype(str) == candidate_id]
        if matched.empty:
            logger.warning("Cannot find metrics row for ensemble member: %s", label)
            continue
        try:
            specs.append(pipe.spec_from_metrics_row(matched.iloc[0]))
            kept_labels.append(label)
            kept_weights.append(float(weights[i]) if i < len(weights) else 1.0)
        except Exception as exc:
            logger.warning("Cannot reconstruct ensemble member %s: %s", label, exc)

    if not specs:
        raise RuntimeError("No ensemble members could be reconstructed")
    w = np.asarray(kept_weights, dtype=float)
    if not np.isfinite(w).all() or w.sum() <= 0:
        w = np.ones(len(specs), dtype=float)
    w = w / w.sum()
    return specs, w, kept_labels


def evaluate_single_spec(pipe, spec, df_model, y_model, df_test, y_test, feature_cols, logger):
    loo_row, _ = pipe.evaluate_candidate_loo(spec, df_model, y_model, feature_cols, logger)
    test_row, _, _ = pipe.evaluate_candidate_test(spec, df_model, y_model, df_test, y_test, feature_cols, logger)
    return {
        "loo_r2": loo_row["loo_cv_r2"],
        "loo_rmse": loo_row["loo_cv_rmse"],
        "test_r2": test_row["internal_test_r2"],
        "test_rmse": test_row["internal_test_rmse"],
    }


def evaluate_ensemble_specs(pipe, specs, weights, df_model, y_model, df_test, y_test, feature_cols, logger):
    pred_loo = np.full(len(y_model), np.nan)
    loo = LeaveOneOut()
    for tr_idx, va_idx in loo.split(df_model):
        fold_preds = []
        fold_weights = []
        for spec, weight in zip(specs, weights):
            try:
                model = pipe.FittedQSRRModel(spec, feature_cols, logger=logger)
                model.fit(df_model.iloc[tr_idx], y_model[tr_idx])
                fold_preds.append(model.predict(df_model.iloc[va_idx])[0])
                fold_weights.append(weight)
            except Exception:
                continue
        if fold_preds:
            w = np.asarray(fold_weights, dtype=float)
            w = w / w.sum() if w.sum() > 0 else np.ones(len(fold_preds)) / len(fold_preds)
            pred_loo[va_idx] = float(np.average(fold_preds, weights=w))

    test_preds = []
    test_weights = []
    for spec, weight in zip(specs, weights):
        try:
            model = pipe.FittedQSRRModel(spec, feature_cols, logger=logger)
            model.fit(df_model, y_model)
            test_preds.append(model.predict(df_test))
            test_weights.append(weight)
        except Exception:
            continue
    if test_preds:
        w = np.asarray(test_weights, dtype=float)
        w = w / w.sum() if w.sum() > 0 else np.ones(len(test_preds)) / len(test_preds)
        pred_test = np.average(np.vstack(test_preds), axis=0, weights=w)
    else:
        pred_test = np.full(len(y_test), np.nan)

    loo_m = pipe.metrics_dict(y_model, pred_loo)
    test_m = pipe.metrics_dict(y_test, pred_test)
    return {
        "loo_r2": loo_m["r2"],
        "loo_rmse": loo_m["rmse"],
        "test_r2": test_m["r2"],
        "test_rmse": test_m["rmse"],
    }


def run_y_randomization_for_column(
    pipe,
    rt_col: str,
    train_df: pd.DataFrame,
    feature_cols: Sequence[str],
    output_root: Path,
    n_permutations: int,
    seed: int,
    logger: logging.Logger,
    progress_path: Optional[Path] = None,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    meta = read_final_metadata(pipe, rt_col, output_root)
    if meta is None:
        raise RuntimeError(f"No final metadata found for {rt_col}")

    col_tag = pipe.safe_col_tag(rt_col)
    tables_dir = output_root / "model_building" / "columns" / col_tag / "tables"
    df_col = train_df.dropna(subset=[rt_col]).reset_index(drop=True)
    y_all = df_col[rt_col].values.astype(float)
    train_idx, test_idx = pipe.make_stratified_internal_split(y_all, pipe.TEST_SIZE, pipe.RANDOM_STATE)
    df_model = df_col.iloc[train_idx].reset_index(drop=True)
    df_test = df_col.iloc[test_idx].reset_index(drop=True)

    if str(meta.get("best_model")) == "PredictionLevelEnsemble":
        specs, weights, labels = load_member_specs_from_ensemble_metadata(pipe, meta, tables_dir, logger)
        evaluator_name = "PredictionLevelEnsemble"
        member_note = ";".join(labels)
    else:
        specs = [metadata_to_candidate_spec(pipe, meta)]
        weights = np.ones(1, dtype=float)
        evaluator_name = str(meta.get("best_model"))
        member_note = ""

    if progress_path is not None:
        rows, completed_permutations = load_y_randomization_progress(progress_path)
        if completed_permutations:
            logger.info("  %s loaded %d completed permutations from %s",
                        rt_col, len(completed_permutations), progress_path)
    else:
        rows, completed_permutations = [], set()
    rng = np.random.RandomState(seed)
    for perm in range(1, n_permutations + 1):
        y_perm = y_all.copy()
        rng.shuffle(y_perm)
        if perm in completed_permutations:
            continue
        y_model_perm = y_perm[train_idx]
        y_test_perm = y_perm[test_idx]
        if len(specs) == 1 and evaluator_name != "PredictionLevelEnsemble":
            m = evaluate_single_spec(pipe, specs[0], df_model, y_model_perm, df_test, y_test_perm, feature_cols, logger)
        else:
            m = evaluate_ensemble_specs(pipe, specs, weights, df_model, y_model_perm, df_test, y_test_perm, feature_cols, logger)
        rows.append({
            "column": rt_col,
            "permutation": perm,
            "model_name": evaluator_name,
            "loo_r2_random": m["loo_r2"],
            "loo_rmse_random": m["loo_rmse"],
            "internal_test_r2_random": m["test_r2"],
            "internal_test_rmse_random": m["test_rmse"],
            "ensemble_members_used": member_note,
        })
        logger.info("  %s permutation %d/%d | random LOO R2=%.4f | random test R2=%.4f",
                    rt_col, perm, n_permutations, m["loo_r2"], m["test_r2"])
        if progress_path is not None:
            write_y_randomization_progress(progress_path, rows)

    result_df = pd.DataFrame(rows).sort_values("permutation").reset_index(drop=True)
    summary = summarize_y_randomization(
        column=rt_col,
        observed_r2=float(meta.get("loo_r2", np.nan)),
        randomized_r2=result_df["loo_r2_random"].values,
        observed_rmse=float(meta.get("loo_rmse", np.nan)),
        randomized_rmse=result_df["loo_rmse_random"].values,
    )
    summary.update({
        "model_name": evaluator_name,
        "observed_internal_test_r2": float(meta.get("test_r2", np.nan)),
        "randomized_internal_test_r2_mean": float(np.nanmean(result_df["internal_test_r2_random"].values)) if not result_df.empty else np.nan,
        "n_total": int(meta.get("n_total", len(df_col))),
        "n_modeling": int(meta.get("n_modeling", len(train_idx))),
        "n_internal_test": int(meta.get("n_internal_test", len(test_idx))),
    })
    return summary, result_df


def run_application_ad_for_column(
    pipe,
    rt_col: str,
    train_df: pd.DataFrame,
    real_df: pd.DataFrame,
    output_root: Path,
    percentile: float,
) -> pd.DataFrame:
    meta = read_final_metadata(pipe, rt_col, output_root)
    if meta is None:
        raise RuntimeError(f"No final metadata found for {rt_col}")
    selected = [f for f in meta.get("selected_features", []) if f in train_df.columns and f in real_df.columns]
    if len(selected) < 2:
        raise RuntimeError(f"Fewer than two selected descriptors available for AD in {rt_col}")

    df_col = train_df.dropna(subset=[rt_col]).reset_index(drop=True)
    train_ids = pipe.get_compound_ids(df_col)
    real_ids = pipe.get_compound_ids(real_df)
    ad = descriptor_distance_ad(
        df_col[selected].values,
        real_df[selected].values,
        percentile=percentile,
        query_ids=real_ids,
        train_ids=train_ids,
    )
    ad.insert(0, "column", rt_col)
    ad["ad_method"] = "standardized_selected_descriptor_nearest_neighbor"
    ad["ad_percentile"] = percentile
    ad["selected_feature_count"] = len(selected)
    ad["model_name"] = meta.get("best_model")
    ad["observed_loo_r2"] = meta.get("loo_r2")
    ad["observed_internal_test_r2"] = meta.get("test_r2")
    return ad


def write_validation_summary(out_dir: Path, y_summary: pd.DataFrame, ad_df: pd.DataFrame) -> None:
    lines = [
        "# QSRR Validation Summary",
        "",
        "This report summarizes post hoc validation outputs generated by `qsrr_validation_y_randomization_ad.py`.",
        "",
    ]
    if not y_summary.empty:
        lines.append("## Y-randomization")
        lines.append("")
        for _, row in y_summary.iterrows():
            lines.append(
                f"- {row['column']}: observed LOO R2={row['observed_r2']:.3f}; "
                f"randomized mean LOO R2={row['randomized_r2_mean']:.3f}; "
                f"empirical p={row['empirical_p_ge_observed_r2']:.4f}; "
                f"n={int(row['n_permutations'])}."
            )
        lines.append("")
    if not ad_df.empty:
        lines.append("## Applicability domain")
        lines.append("")
        for column, sub in ad_df.groupby("column"):
            inside = int(sub["in_ad"].sum())
            total = int(len(sub))
            lines.append(f"- {column}: {inside}/{total} real-sample compounds inside descriptor-distance AD.")
        lines.append("")
    (out_dir / "validation_summary.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run QSRR Y-randomization and application AD validation.")
    parser.add_argument("--columns", nargs="*", default=None, help="Columns to validate, e.g. C18HD C18HCE. Default: all completed RT columns.")
    parser.add_argument("--permutations", type=int, default=20, help="Number of Y-randomization permutations per column.")
    parser.add_argument("--seed", type=int, default=20260603, help="Random seed for label permutation.")
    parser.add_argument("--ad-percentile", type=float, default=0.95, help="Training LOO nearest-neighbor distance percentile used as AD threshold.")
    parser.add_argument("--skip-y-randomization", action="store_true", help="Only run applicability-domain analysis.")
    parser.add_argument("--skip-ad", action="store_true", help="Only run Y-randomization.")
    parser.add_argument("--output-dir", default=None, help="Validation output directory. Default: analysis_output/retention_pipeline/validation.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logger = setup_logger()
    pipe = import_pipeline_module()

    train_df = pipe.load_csv(pipe.TRAIN_DATA_FILE)
    real_df = pipe.load_csv(pipe.REAL_SAMPLE_FILE)
    rt_cols = pipe.get_rt_cols(train_df)
    feature_cols = pipe.get_feature_cols(train_df, rt_cols)
    output_root = Path(pipe.OUTPUT_DIR)
    out_dir = Path(args.output_dir) if args.output_dir else output_root / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.columns:
        selected_cols = [normalize_requested_column(c, rt_cols) for c in args.columns]
    else:
        selected_cols = [c for c in rt_cols if read_final_metadata(pipe, c, output_root) is not None]
    logger.info("Validation columns: %s", ", ".join(selected_cols))

    y_summaries = []
    y_rows = []
    if not args.skip_y_randomization:
        for col in selected_cols:
            logger.info("Running Y-randomization for %s", col)
            progress_path = out_dir / f"{pipe.safe_col_tag(col)}_y_randomization_progress.csv"
            summary, rows = run_y_randomization_for_column(
                pipe, col, train_df, feature_cols, output_root, args.permutations, args.seed, logger, progress_path
            )
            y_summaries.append(summary)
            y_rows.append(rows)
        if y_summaries:
            pd.DataFrame(y_summaries).to_csv(out_dir / "y_randomization_summary.csv", index=False, encoding="utf-8-sig")
        if y_rows:
            pd.concat(y_rows, ignore_index=True).to_csv(out_dir / "y_randomization_permutation_results.csv", index=False, encoding="utf-8-sig")

    ad_frames = []
    if not args.skip_ad:
        for col in selected_cols:
            logger.info("Running application AD for %s", col)
            try:
                ad_frames.append(run_application_ad_for_column(pipe, col, train_df, real_df, output_root, args.ad_percentile))
            except Exception as exc:
                logger.warning("AD failed for %s: %s", col, exc)
        if ad_frames:
            pd.concat(ad_frames, ignore_index=True).to_csv(out_dir / "application_applicability_domain.csv", index=False, encoding="utf-8-sig")

    y_summary_df = pd.DataFrame(y_summaries)
    ad_df = pd.concat(ad_frames, ignore_index=True) if ad_frames else pd.DataFrame()
    write_validation_summary(out_dir, y_summary_df, ad_df)
    logger.info("Validation outputs written to %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
