# Manuscript use: Table 1; Table S3; Figure 2; Table S4 for peak-shape validation.
# Inputs: training RT, descriptors and saved model settings. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: 42. Typical runtime: up to 12.7 hours for full nested CV, or about 29 seconds per bootstrap draw.
"""Diagnose extreme nested-CV errors using only saved predictions and fitted-feature records."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

import json

import paths as common

common.single_thread_env()
import retention_nested_cv as t1
import numpy as np
import pandas as pd

OUT = common.RESULTS / "retention_nested_cv"
THRESHOLD_MIN = 10.0


def inspect_existing():
    rt = common.load_pipeline()
    raw = rt.load_csv(common.TRAIN)
    features = rt.get_feature_cols(raw, rt.get_rt_cols(raw))
    prior = pd.read_csv(OUT / "nested_cv_summary.csv").set_index("column", verify_integrity=True)
    diagnosed = common.load_json(OUT / "negative_fold_diagnostics_summary.json")
    diagnosed = {(item["column"], item["fold"]): item for item in diagnosed}
    events, ranges_rows, sensitivity = [], [], []
    for col in common.COLS:
        is_archive = col in common.ARCHIVED
        source = t1.archive_dir(col) if is_archive else t1.column_dir(col)
        colname = f"RT {col}"
        table = raw.dropna(subset=[colname]).reset_index(drop=True)
        target = table[colname].to_numpy(dtype=float)
        compounds = rt.get_compound_ids(table)
        oof = pd.read_csv(source / "nested_cv_oof_predictions.csv")
        folds = pd.read_csv(source / "nested_cv_fold_details.csv").set_index("fold", verify_integrity=True)
        np.testing.assert_array_equal(oof.row_index, np.arange(len(table)))
        np.testing.assert_allclose(oof.y_true, target, rtol=0, atol=1e-12)
        prediction = oof.y_pred_nested.to_numpy(dtype=float)
        assert len(folds) == 5 and np.isfinite(prediction).all()
        np.testing.assert_allclose(oof.abs_error, np.abs(prediction-target), rtol=0, atol=1e-12)
        splits = t1.outer_splits(table, rt.RANDOM_STATE)
        exclude = np.zeros(len(table), dtype=bool)
        for k, (outer_train, outer_test) in enumerate(splits, start=1):
            metrics = rt.metrics_dict(target[outer_test], prediction[outer_test])
            np.testing.assert_allclose(
                [metrics["r2"],metrics["rmse"],metrics["mae"]],
                folds.loc[k,["outer_test_r2","outer_test_rmse","outer_test_mae"]].to_numpy(dtype=float),
                rtol=1e-10, atol=1e-12,
            )
            cases = outer_test[np.abs(prediction[outer_test]-target[outer_test]) > THRESHOLD_MIN]
            if not len(cases):
                continue
            if is_archive:
                archive_info = diagnosed[(col,k)]
                assert archive_info["archived_refit_agrees"] and archive_info["model"] == folds.loc[k,"selected_model"]
                selected = archive_info["selected_features"]
                descriptor_source = "saved original RETENTION_NESTED diagnostic"
            else:
                checkpoint = common.load_json(source / "checkpoints" / f"fold{k}.json")
                assert checkpoint["test_index"] == outer_test.tolist()
                np.testing.assert_allclose(checkpoint["y_pred"], prediction[outer_test], rtol=0, atol=1e-12)
                selected = checkpoint["selected_features"]
                descriptor_source = "original RETENTION_NESTED fold checkpoint"
            assert set(selected).issubset(features)
            training = table.iloc[outer_train][features].replace([np.inf,-np.inf], np.nan)
            minimum, maximum = training.min(), training.max()
            for row in cases:
                exclude[row] = True
                observed = table.loc[row,features].astype(float)
                outside = observed[np.isfinite(observed)&((observed<minimum)|(observed>maximum))]
                bounds = [dict(descriptor=f, value=float(v), train_min=float(minimum[f]),
                               train_max=float(maximum[f]), selected=f in selected) for f,v in outside.items()]
                base = dict(column=col, fold=k, compound_id=compounds[row])
                ranges_rows.extend({**base, **entry} for entry in bounds)
                events.append(dict(**base, observed_min=target[row], predicted_min=prediction[row],
                    abs_error_min=abs(prediction[row]-target[row]), selected_model=folds.loc[k,"selected_model"],
                    selected_descriptors="; ".join(selected), selected_descriptor_source=descriptor_source,
                    n_outside_training_range=len(bounds),
                    n_selected_outside_training_range=sum(entry["selected"] for entry in bounds),
                    descriptors_outside_training_range=json.dumps(bounds,ensure_ascii=False, allow_nan=False)))
        all_scores = rt.metrics_dict(target,prediction)
        for key in ("r2","rmse","mae"):
            np.testing.assert_allclose(all_scores[key],prior.loc[col,"nested_cv_"+key],rtol=1e-10,atol=1e-12)
        if col in {"C8CE","NBA"}:
            reduced = rt.metrics_dict(target[~exclude],prediction[~exclude])
            sensitivity.append(dict(column=col, excluded_compounds="; ".join(compounds[exclude]),
                exclusion_abs_error_gt_min=THRESHOLD_MIN,
                **{f"original_{key}":all_scores[key] for key in ("n","r2","rmse","mae")},
                **{f"sensitivity_{key}":reduced[key] for key in ("n","r2","rmse","mae")}))
    return pd.DataFrame(events), pd.DataFrame(ranges_rows), pd.DataFrame(sensitivity)


def main():
    events, bounds, sensitivity = inspect_existing()
    events.to_csv(OUT / "extreme_errors_all_columns.csv", index=False, encoding="utf-8-sig")
    bounds.to_csv(OUT / "extreme_error_descriptor_bounds.csv", index=False, encoding="utf-8-sig")
    sensitivity.to_csv(OUT / "extreme_error_sensitivity.csv", index=False, encoding="utf-8-sig")
    ipc = pd.read_csv(OUT / "ipc_summary.csv").set_index("column", verify_integrity=True).reindex(common.COLS)
    assert len(ipc) == len(common.COLS) and ipc.application_count.eq(18).all()
    assert ipc.application_Ipc_missing.eq(0).all()
    ipc_models = ipc.index[ipc.final_uses_Ipc].tolist()
    all_in_range = ipc.application_outside_Ipc.fillna("").str.strip().eq("").all()
    lines = ["## T1b 嵌套 CV 极端误差诊断", "",
             "核对十柱全部 50 个外层折的已保存逐化合物预测。按绝对误差严格大于 10 min 筛选。",
             "逐化合物描述符范围使用该外层折的训练集原始有限值。已选与未选的超范围描述符均列入长表。",
             "", "| 柱 | 折 | 化合物 | 实测（min） | 预测（min） | 绝对误差（min） | 入选模型 | 入选且超范围的描述符 |",
             "|---|---:|---|---:|---:|---:|---|---|"]
    for event in events.itertuples():
        subset = bounds[(bounds.column==event.column)&(bounds.fold==event.fold)&
                        (bounds.compound_id==event.compound_id)&bounds.selected]
        outside = "；".join(f"{r.descriptor}={r.value:.6g}（{r.train_min:.6g}–{r.train_max:.6g}）"
                            for r in subset.itertuples())
        lines.append(f"| {event.column} | {event.fold} | {event.compound_id} | {event.observed_min:.4f} | "
                     f"{event.predicted_min:.4f} | {event.abs_error_min:.4f} | {event.selected_model} | {outside or '无'} |")
    lines.extend(["", "敏感性结果只删除当柱命中阈值的记录，使用其余原外层预测重新计算合并指标。主结果沿用原十柱汇总。",
                  "", "| 柱 | 排除 ID | 原 n | 原 R² | 原 RMSE | 原 MAE | 敏感性 n | 敏感性 R² | 敏感性 RMSE | 敏感性 MAE |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for item in sensitivity.itertuples():
        lines.append(f"| {item.column} | {item.excluded_compounds} | {item.original_n} | {item.original_r2:.4f} | "
                     f"{item.original_rmse:.4f} | {item.original_mae:.4f} | {item.sensitivity_n} | "
                     f"{item.sensitivity_r2:.4f} | {item.sensitivity_rmse:.4f} | {item.sensitivity_mae:.4f} |")
    lines.extend(["", f"十柱原最终模型中，Ipc 入选柱为 {'、'.join(ipc_models)}。"
                  + ("18 个实样化合物的 Ipc 在十根柱对应的原建模集范围内，且无缺失。"
                     if all_in_range else "逐柱超范围的实样编号见 Ipc 汇总。"),
                  "", "[逐化合物诊断](results/detailed_outputs/retention_nested_cv/extreme_errors_all_columns.csv) · "
                  "[超范围描述符长表](results/detailed_outputs/retention_nested_cv/extreme_error_descriptor_bounds.csv) · "
                  "[敏感性指标](results/detailed_outputs/retention_nested_cv/extreme_error_sensitivity.csv) · [Ipc 汇总](results/detailed_outputs/retention_nested_cv/ipc_summary.csv)"])
    common.report_section("T1b", "\n".join(lines))
    print(events[["column","fold","compound_id","observed_min","predicted_min","abs_error_min"]].to_string(index=False))
    print(sensitivity.to_string(index=False))


if __name__ == "__main__":
    main()
