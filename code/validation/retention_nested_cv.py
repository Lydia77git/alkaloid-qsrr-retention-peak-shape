# Manuscript use: Table 1; Table S3; Figure 2; Table S4 for peak-shape validation.
# Inputs: training RT, descriptors and saved model settings. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: 42. Typical runtime: up to 12.7 hours for full nested CV, or about 29 seconds per bootstrap draw.
"""Run one column through the original nested CV function with per-fold checkpoints."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

import importlib.util

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from paths import (
    APP, ARCHIVED, COLS, NESTED_ARCHIVE, NESTED_SCRIPT, PRIORITY, REMAINING,
    RESULTS, REVISION, TRAIN, atomic_json, limit_estimator, limit_spec,
    load_json, load_pipeline, metadata, report_section, thread_params,
)

OUT = RESULTS / "retention_nested_cv"
FOLDS = 5
CANDIDATES = 240


def source_module():
    spec = importlib.util.spec_from_file_location("original_nested_cv", NESTED_SCRIPT)
    nested = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nested)
    return nested


def column_dir(col):
    return OUT / f"{col}_of{FOLDS}_mc{CANDIDATES}"


def outer_splits(table, seed):
    return list(KFold(n_splits=FOLDS, shuffle=True, random_state=seed).split(table))


def run_column(col, *, fold_limit=None):
    pipeline = load_pipeline()
    nested = source_module()
    nested.OUT_DIR = OUT
    model_space = pipeline.model_space

    def thread_limited_space(stage):
        return {name: (limit_estimator(model), {**grid, **{key: [1] for key in thread_params(grid)}})
                for name, (model, grid) in model_space(stage).items()}

    pipeline.model_space = thread_limited_space
    raw = pipeline.load_csv(TRAIN)
    features = pipeline.get_feature_cols(raw, pipeline.get_rt_cols(raw))
    rt_col = f"RT {col}"
    data = raw.dropna(subset=[rt_col]).reset_index(drop=True)
    splits = outer_splits(data, pipeline.RANDOM_STATE)
    output = column_dir(col)
    logger = pipeline.setup_logger(REVISION / "logs" / "retention_nested_cv" / col)
    for fold_number, (tr, te) in enumerate(splits[:fold_limit], 1):
        checkpoint = output / "checkpoints" / f"fold{fold_number}.json"
        if checkpoint.is_file():
            print(f"{col} fold {fold_number} complete", flush=True)
            continue

        class CurrentFold(nested_original_kfold):
            def split(self, X, y=None, groups=None):
                # Keep the original seeded five-fold split; execute only the designated fold.
                yield list(super().split(X, y, groups))[fold_number - 1]

        captured = []

        def capture_fit(spec, feature_cols, logger=None):
            model = pipeline.FittedQSRRModel(limit_spec(spec), feature_cols, logger=logger)
            captured.append(model)
            return model

        nested.KFold = CurrentFold
        nested.enumerate = lambda iterable, start=1: enumerate(iterable, start=fold_number)
        nested.FittedQSRRModel = capture_fit
        started = perf_counter()
        _, folds = nested.nested_cv_for_column(
            rt_col, raw, features, logger, FOLDS, CANDIDATES, pipeline.BASELINE_SHORTLIST_SIZE
        )
        native = pd.read_csv(output / "nested_cv_oof_predictions.csv")
        assert len(folds) == len(captured) == 1 and folds[0]["fold"] == fold_number
        np.testing.assert_array_equal(np.flatnonzero(native.y_pred_nested.notna()), np.sort(te))
        model = captured[0]
        atomic_json(checkpoint, dict(
            seed=pipeline.RANDOM_STATE, elapsed_sec=perf_counter()-started, fold=folds[0],
            test_index=te.tolist(), y_pred=native.y_pred_nested.iloc[te].tolist(),
            selected_features=model.selected_features, candidate_id=model.spec.candidate_id,
            outer_train_size=len(tr),
        ))

    if fold_limit is not None:
        return
    checkpoints = [load_json(output / "checkpoints" / f"fold{k}.json") for k in range(1, FOLDS+1)]
    prediction = np.full(len(data), np.nan)
    for saved in checkpoints:
        prediction[saved["test_index"]] = saved["y_pred"]
    assert np.isfinite(prediction).all()
    target = data[rt_col].to_numpy()
    residual = target - prediction
    result = pd.DataFrame(dict(row_index=data.index, y_true=target, y_pred_nested=prediction,
                               residual=residual, abs_error=np.abs(residual)))
    pipeline._atomic_write_csv(result, output / "nested_cv_oof_predictions.csv")
    pipeline._atomic_write_csv(pd.DataFrame([c["fold"] for c in checkpoints]),
                               output / "nested_cv_fold_details.csv")
    atomic_json(output / "complete.json", dict(seed=pipeline.RANDOM_STATE, outer_folds=FOLDS,
                max_candidates=CANDIDATES, elapsed_sec=sum(c["elapsed_sec"] for c in checkpoints)))


nested_original_kfold = KFold


def is_complete(col):
    return (column_dir(col) / "complete.json").is_file()


def archive_dir(col):
    return NESTED_ARCHIVE / f"{col}_of{FOLDS}_mc{CANDIDATES}"


def report_results(priority_only):
    pipeline = load_pipeline()
    cols = PRIORITY if priority_only else COLS
    raw = pipeline.load_csv(TRAIN)
    real = pipeline.load_csv(APP)
    features = pipeline.get_feature_cols(raw, pipeline.get_rt_cols(raw))
    rows, cases, ipc_rows = [], [], []
    for col in cols:
        old = col in ARCHIVED
        folder = archive_dir(col) if old else column_dir(col)
        rt_col = f"RT {col}"
        table = raw.dropna(subset=[rt_col]).reset_index(drop=True)
        ids = pipeline.get_compound_ids(table)
        saved = metadata(col)
        native = pd.read_csv(folder / "nested_cv_oof_predictions.csv")
        fold = pd.read_csv(folder / "nested_cv_fold_details.csv")
        np.testing.assert_allclose(table[rt_col], native.y_true, rtol=0, atol=1e-12)
        assert len(fold) == 5 and native.y_pred_nested.notna().all()
        metrics = pipeline.metrics_dict(native.y_true, native.y_pred_nested)
        rows.append(dict(column=col, n=metrics["n"], nested_cv_r2=metrics["r2"],
                         nested_cv_rmse=metrics["rmse"], nested_cv_mae=metrics["mae"],
                         original_LOO_R2=saved["loo_r2"], original_LOO_RMSE=saved["loo_rmse"],
                         original_holdout_R2=saved["test_r2"], original_holdout_RMSE=saved["test_rmse"],
                         fold_R2_min=fold.outer_test_r2.min(), fold_R2_max=fold.outer_test_r2.max(),
                         seed=pipeline.RANDOM_STATE, source="archived" if old else "revision"))
        modeling_idx, _ = pipeline.make_stratified_internal_split(table[rt_col].to_numpy())
        modeling_ipc = table.Ipc.iloc[modeling_idx]
        out_of_range = (real.Ipc < modeling_ipc.min()) | (real.Ipc > modeling_ipc.max())
        splits = outer_splits(table, pipeline.RANDOM_STATE)
        fold_numbers = {ids[i]: k for k, (_, test) in enumerate(splits[:fold_limit], 1) for i in test if ids[i] in {"N29", "N56"}}
        ipc_rows.append(dict(column=col, final_uses_Ipc="Ipc" in saved["selected_features"],
                             modeling_Ipc_min=modeling_ipc.min(), modeling_Ipc_max=modeling_ipc.max(),
                             application_count=len(real), application_Ipc_missing=int(real.Ipc.isna().sum()),
                             application_outside_Ipc=" ".join(real.loc[out_of_range, "NO.QSRR"].astype(str)),
                             N29_outer_fold=fold_numbers.get("N29"), N56_outer_fold=fold_numbers.get("N56")))
        for k in fold.loc[fold.outer_test_r2 < 0, "fold"].astype(int):
            tr, te = splits[k-1]
            if old:
                model = recover_archived_fit(pipeline, folder, k, table.iloc[tr], rt_col, features)
                selected = model.selected_features
                check = model.predict(table.iloc[te])
                verified = bool(np.allclose(check, native.y_pred_nested.iloc[te], rtol=1e-8, atol=1e-8))
            else:
                selected = load_json(folder / "checkpoints" / f"fold{k}.json")["selected_features"]
                verified = True
            idx = int(native.abs_error.iloc[te].idxmax())
            ranges = table.iloc[tr][features].replace([np.inf, -np.inf], np.nan).agg(["min", "max"])
            outside = [{"descriptor": f, "value": float(table.loc[idx,f]), "min": float(ranges.loc["min",f]),
                        "max": float(ranges.loc["max",f]), "selected": f in selected} for f in features
                       if np.isfinite(table.loc[idx,f]) and (table.loc[idx,f] < ranges.loc["min",f] or table.loc[idx,f] > ranges.loc["max",f])]
            without = native.drop(index=idx)
            sensitivity = pipeline.metrics_dict(without.y_true, without.y_pred_nested)
            cases.append(dict(column=col, fold=k, r2=float(fold.loc[fold.fold==k,"outer_test_r2"].iloc[0]),
                              model=fold.loc[fold.fold==k,"selected_model"].iloc[0], selected_features=selected,
                              archived_refit_agrees=verified, compound=ids[idx], observed=float(native.y_true.iloc[idx]),
                              predicted=float(native.y_pred_nested.iloc[idx]), descriptors_outside_range=outside,
                              sensitivity={m:sensitivity[m] for m in ("n","r2","rmse","mae")}))
    name = "priority" if priority_only else "summary"
    pipeline._atomic_write_csv(pd.DataFrame(rows), OUT / f"nested_cv_{name}.csv")
    pipeline._atomic_write_csv(pd.DataFrame(ipc_rows), OUT / f"ipc_{name}.csv")
    atomic_json(OUT / f"negative_fold_diagnostics_{name}.json", cases)
    lines = [f"## RETENTION_NESTED {'优先两柱' if priority_only else '十柱结果'}", "",
             "外层为原五折。每折重做 baseline 阶段，以单次内层留出和 LOO 选模，再在该折外层训练集上拟合。",
             "", "| 柱 | n | 嵌套 R² | RMSE（min） | MAE（min） | 逐折 R² 范围 |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['column']} | {r['n']} | {r['nested_cv_r2']:.4f} | {r['nested_cv_rmse']:.4f} | "
                     f"{r['nested_cv_mae']:.4f} | {r['fold_R2_min']:.4f} 至 {r['fold_R2_max']:.4f} |")
    for case in cases:
        sens = case["sensitivity"]
        ranges = "，".join(f"{x['descriptor']}={x['value']:.6g}（训练 {x['min']:.6g} 至 {x['max']:.6g}）"
                          for x in case["descriptors_outside_range"])
        lines.extend(["", f"- {case['column']} 第 {case['fold']} 折 R²={case['r2']:.4f}，模型为 {case['model']}，"
                      f"入选描述符为 {', '.join(case['selected_features'])}。{case['compound']} 的实测与预测分别为 "
                      f"{case['observed']:.4f}、{case['predicted']:.4f} min。超范围描述符为 {ranges or '无'}。"
                      f"去掉该化合物的敏感性结果为 R²={sens['r2']:.4f}、RMSE={sens['rmse']:.4f}、MAE={sens['mae']:.4f}。"
                      + ("" if case["archived_refit_agrees"] else "历史折的配置重建预测与归档值存在差异，请核对描述符。")])
    lines.extend(["", f"原模型 Ipc 入选与实样范围见 [Ipc 核对](results/detailed_outputs/retention_nested_cv/ipc_{name}.csv)。",
                  f"异常折诊断见 [逐折记录](results/detailed_outputs/retention_nested_cv/negative_fold_diagnostics_{name}.json)。"])
    report_section(f"RETENTION_NESTED-{name}", "\n".join(lines))
    print("\n".join(lines[:7+len(rows)]), flush=True)


def recover_archived_fit(pipeline, folder, k, outer_train, rt_col, features):
    stage = folder / f"fold{k}_baseline"
    candidate = load_json(stage / "stage_status.json")["best_candidate_id"]
    metrics = pd.read_csv(stage / "baseline_candidate_metrics.csv").set_index("candidate_id", drop=False)
    spec = limit_spec(pipeline.spec_from_metrics_row(metrics.loc[candidate]))
    return pipeline.FittedQSRRModel(spec, features).fit(outer_train.reset_index(drop=True), outer_train[rt_col].to_numpy())

