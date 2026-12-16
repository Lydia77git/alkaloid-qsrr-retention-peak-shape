# Manuscript use: Table 1; Table S3; Figure 2; Table S4 for peak-shape validation.
# Inputs: frozen Q70 labels, descriptor data and classifier settings. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: 42. Typical runtime: about 20 minutes for all columns.
"""Nested assessment of the frozen Q70 peak-shape selection procedure."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

import argparse
import hashlib
import sys
from time import perf_counter

import paths as common

common.single_thread_env()
SOURCE = common.ROOT / "code/peak_shape_classifiers"
sys.path.insert(0, str(SOURCE))
import tf_shape_model_final_column_specific as shape
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

OUT = common.RESULTS / "peak_shape_nested_cv"
FROZEN = common.ROOT / "models/peak_shape"
TRAIN = common.ROOT / "data/tf_data_enhanced.csv"
CONFIG = FROZEN / "pipeline_config_final_column_specific.json"
LABELS = FROZEN / "column_label_and_severity_info.csv"
ORIGINAL_OOF = FROZEN / "model_comparison_reliability.csv"
OUTER_SPLITS = 5
OUTER_REPEATS = 5
METRICS = {
    "AP": "auc_pr", "macro_F1": "f1_macro", "recall_bad": "recall_bad",
    "precision_bad": "precision_bad", "balanced_accuracy": "balanced_accuracy", "ROC_AUC": "auc_roc",
}
N_FILES = (TRAIN, CONFIG, LABELS, ORIGINAL_OOF, SOURCE / "tf_shape_model_final_column_specific.py")


def inputs():
    cfg = shape.Config(**common.load_json(CONFIG))
    assert cfg.n_jobs <= 2 and cfg.random_state == 42
    assert cfg.relative_percentile == 70 and cfg.gray_zone_mode == "drop"
    data = pd.read_csv(TRAIN)
    info = pd.read_csv(LABELS).set_index("column_short", verify_integrity=True)
    original = pd.read_csv(ORIGINAL_OOF).set_index("column_short", verify_integrity=True)
    assert set(info.index) == set(original.index) == set(common.COLS)
    descriptors = shape.infer_feature_cols(data, shape.get_tf_cols(data), shape.find_id_col(data))
    return cfg, data, info, original, descriptors


def archived_metrics(data, cfg, info, original):
    rows = []
    for col in common.COLS:
        label = info.loc[col]
        oof = original.loc[col]
        tf = pd.to_numeric(data[label.column], errors="coerce").dropna().to_numpy()
        q70 = float(label.label_threshold_tf)
        np.testing.assert_allclose(np.percentile(tf, cfg.relative_percentile), q70, rtol=0, atol=1e-12)
        high = tf > q70
        keep = shape.compute_gray_keep_mask(tf, q70, float(label.iqr_tf), cfg)
        assert len(tf) == label.n_label_total and high.sum() == label.n_label_bad_total
        assert keep.sum() == oof.n_samples and high[keep].sum() == oof.n_bad
        classifier, k = oof.best_candidate.rsplit("__k", 1)
        rows.append(dict(column=col, n_all=len(tf), n_high=int(high.sum()),
                         n_gray=int((~keep).sum()), n_original_OOF=int(keep.sum()),
                         classifier_original=classifier, k_original=k, threshold_original=oof.decision_threshold,
                         Q70=q70, **{metric:float(oof[f"selected_{key}"]) for metric,key in METRICS.items()}))
    frame = pd.DataFrame(rows).set_index("column")
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "shape_original_oof.csv", encoding="utf-8-sig")
    lines = ["## PEAK_NESTED 原峰形 OOF 对照", "",
             "冻结配置、标签阈值和报告 OOF 的原文件位于峰形评估/output_tf_shape_final_column_specific。",
             "依次使用 pipeline_config_final_column_specific.json、column_label_and_severity_info.csv 和 model_comparison_reliability.csv。原对照指标与手稿峰形性能表所用字段对应。",
             "", "| 柱 | 原 OOF n | 分类器 | k | 阈值 | AP | 宏 F1 | 高拖尾召回 | 高拖尾精确率 | 平衡准确率 | ROC AUC |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c, r in frame.iterrows():
        scores = " | ".join(f"{r[m]:.4f}" for m in METRICS)
        lines.append(f"| {c} | {r.n_original_OOF} | {r.classifier_original} | {r.k_original} | "
                     f"{r.threshold_original:.2f} | {scores} |")
    lines.extend(["", "[原 OOF 精确值](results/detailed_outputs/peak_shape_nested_cv/shape_original_oof.csv)"])
    common.report_section("PEAK_NESTED-original-oof", "\n".join(lines))
    return frame


def outer_column(data, label, cfg):
    tf_col = label.column
    tf = pd.to_numeric(data[tf_col], errors="coerce")
    column = data.loc[tf.notna()].copy()
    tf = tf.loc[column.index]
    q70 = float(label.label_threshold_tf)
    target = (tf.to_numpy() > q70).astype(int)
    test_kept = shape.compute_gray_keep_mask(tf.to_numpy(), q70, float(label.iqr_tf), cfg)
    splits = RepeatedStratifiedKFold(n_splits=OUTER_SPLITS, n_repeats=OUTER_REPEATS,
                                    random_state=cfg.random_state)
    plans = []
    for index, (train, test) in enumerate(splits.split(column, target)):
        training_tf = tf.iloc[train]
        iqr = float(training_tf.quantile(.75) - training_tf.quantile(.25))
        train_kept = shape.compute_gray_keep_mask(training_tf.to_numpy(), q70, iqr, cfg)
        train_classes = np.bincount(target[train][train_kept], minlength=2)
        if min(train_classes) < max(cfg.min_class_samples, cfg.max_cv_splits):
            raise ValueError(
                f"{tf_col}, outer repeat {index//5+1}, fold {index%5+1}: "
                f"post-gray negative/positive counts {train_classes.tolist()}, "
                f"cannot run fixed inner {cfg.max_cv_splits} folds."
            )
        plans.append((train,test,iqr,train_classes,test_kept[test]))
    return column, target, plans


def fingerprint():
    result = {}
    for path in N_FILES:
        result[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def fit_column(col, cfg, data, info, original, descriptors, *, fold_limit=None):
    label = info.loc[col]
    tf_col = label.column
    table, target, plans = outer_column(data, label, cfg)
    id_col = shape.find_id_col(table)
    saved = []
    inputs_hash = fingerprint()
    for i, (train,test,iqr,classes,test_kept) in enumerate(plans[:fold_limit], 1):
        path = OUT / "checkpoints" / col / f"fold_{i:02d}.json"
        if path.is_file():
            record = common.load_json(path)
            assert record["input_sha256"] == inputs_hash and record["test_rows"] == table.index[test].tolist()
            saved.append(record)
            continue
        clock = perf_counter()
        outer_train = table.iloc[train]
        original_info = label.to_frame().T.copy()
        original_info.loc[:, "iqr_tf"] = iqr
        feature_cols = descriptors
        if cfg.max_descriptor_features and len(feature_cols) > cfg.max_descriptor_features:
            variance = outer_train[feature_cols].apply(pd.to_numeric, errors="coerce").var(axis=0)
            feature_cols = variance.fillna(0).sort_values(ascending=False).head(cfg.max_descriptor_features).index.tolist()
        models, summary, _ = shape.train_column_specific_models(
            outer_train, [tf_col], feature_cols, original_info, cfg
        )
        if len(summary) != 1 or tf_col not in models or summary.iloc[0].status != "ok":
            raise RuntimeError(f"{col}: original selection failed in outer fold {i}; {summary.to_dict('records')}")
        fit = summary.iloc[0]
        assert fit.n_bad == classes[1] and fit.n_good == classes[0]
        held = table.iloc[test]
        probabilities = models[tf_col].predict_proba(shape.get_X(held, feature_cols))[:,1]
        assert np.isfinite(probabilities).all()
        same_model = fit.best_candidate == original.best_candidate
        threshold = float(fit.decision_threshold)
        same_threshold = bool(np.isclose(threshold, original.decision_threshold, rtol=0, atol=1e-12))
        record = dict(column=col, repeat=(i-1)//5+1, fold=(i-1)%5+1, seed=cfg.random_state,
                      n_outer_train=len(train), n_train_after_gray=int(classes.sum()), n_train_high=int(classes[1]),
                      n_train_gray=len(train)-int(classes.sum()), inner_folds=cfg.max_cv_splits,
                      inner_repeats=cfg.repeated_cv, train_iqr=iqr, candidate=fit.best_candidate,
                      threshold=threshold, inner_selection_score=float(fit.selection_score),
                      same_classifier_k=bool(same_model), same_threshold=same_threshold,
                      same_all=bool(same_model and same_threshold),
                      test_rows=held.index.tolist(), test_ids=held[id_col].astype(str).tolist(),
                      targets=target[test].tolist(), probs=probabilities.tolist(),
                      test_keep_frozen_gray=test_kept.tolist(), input_sha256=inputs_hash,
                      elapsed_sec=perf_counter()-clock)
        common.atomic_json(path, record)
        saved.append(record)
        print(f"{col} {i:02d}/{len(plans)}: {fit.best_candidate}, threshold {threshold:.2f}, "
              f"elapsed {record['elapsed_sec']:.1f}s", flush=True)
    return saved


def summaries(records, historical):
    fold_data = []
    hidden = {"test_rows","test_ids","targets","probs","test_keep_frozen_gray","input_sha256"}
    for record in records:
        row = {k:v for k,v in record.items() if k not in hidden}
        row["classifier"], row["k"] = record["candidate"].rsplit("__k", 1)
        target = np.asarray(record["targets"])
        probs = np.asarray(record["probs"])
        for prefix, mask in [("all", np.ones(len(target), dtype=bool)),
                             ("non_gray", np.asarray(record["test_keep_frozen_gray"]))]:
            scores = shape.calculate_metrics(target[mask], probs[mask], threshold=record["threshold"])
            row[f"{prefix}_n"] = len(target[mask])
            row[f"{prefix}_n_high"] = int(target[mask].sum())
            for metric, source in METRICS.items():
                row[f"{prefix}_{metric}"] = scores[source]
        fold_data.append(row)
    df = pd.DataFrame(fold_data)
    summary = []
    for col, group in df.groupby("column", sort=False):
        prior = historical.loc[col]
        row = {k:v for k,v in prior.to_dict().items() if k not in METRICS}
        row.update(dict(column=col, n_folds=len(group), elapsed_sec=group.elapsed_sec.sum(),
                        n_same_classifier_k=int(group.same_classifier_k.sum()),
                        n_same_threshold=int(group.same_threshold.sum()), n_same_all=int(group.same_all.sum())))
        for metric in METRICS:
            row[f"original_{metric}"] = prior[metric]
            for prefix in ("all", "non_gray"):
                name = f"{prefix}_{metric}"
                series = group[name]
                row.update({f"{name}_mean":series.mean(), f"{name}_min":series.min(),
                            f"{name}_max":series.max(), f"{name}_defined_folds":int(series.count())})
        summary.append(row)
    return pd.DataFrame(summary), df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--column", choices=common.COLS, default="HSCX")
    parser.add_argument("--preflight", action="store_true")
    opt = parser.parse_args()
    cfg, data, info, original, descriptors = inputs()
    historical = archived_metrics(data, cfg, info, original)
    for col in common.COLS:
        _, _, plans = outer_column(data, info.loc[col], cfg)
        minimum = np.min([plan[3] for plan in plans], axis=0)
        print(f"{col}: {len(plans)} feasible folds, minimum non-gray outer-train class counts {minimum.tolist()}", flush=True)
    if opt.preflight:
        return
    records = fit_column(opt.column, cfg, data, info, original.loc[opt.column], descriptors)
    all_records = []
    for col in common.COLS:
        paths = sorted((OUT / "checkpoints" / col).glob("fold_*.json"))
        if len(paths) == OUTER_SPLITS * OUTER_REPEATS:
            all_records.extend(common.load_json(path) for path in paths)
    summary, folds = summaries(all_records, historical)
    summary.to_csv(OUT / "shape_nested_cv.csv", index=False, encoding="utf-8-sig")
    folds.to_csv(OUT / "shape_nested_cv_folds.csv", index=False, encoding="utf-8-sig")
    row = summary.set_index("column").loc[opt.column]
    sec = float(row.elapsed_sec)
    estimate = sec*len(common.COLS)/3600
    common.atomic_json(OUT / f"timing_{opt.column}.json",
                       dict(column=opt.column, elapsed_seconds=sec, outer_folds=len(records), n_jobs=cfg.n_jobs,
                            seed=cfg.random_state, serial_10_columns_hours=estimate, exceeds_3h=estimate>3))
    lines = [f"## PEAK_NESTED {opt.column} 单柱计时", "",
             f"5 次重复分层五折，共 {len(records)} 个外层折。单进程、每候选 n_jobs={cfg.n_jobs}，耗时 {sec:.1f} 秒。"
             f"十柱串行按同等单柱耗时外推为 {estimate:.2f} 小时。不同柱的样本量与候选耗时会影响实际总时长。",
             "", f"{opt.column} 共 {row.n_all} 个有 Tf 样本，按冻结 Q70 有 {row.n_high} 个高拖尾样本，原灰区 {row.n_gray} 个。"
             f"{int(row.n_same_classifier_k)}/25 折复现原分类器和 k，{int(row.n_same_threshold)}/25 折复现原阈值，"
             f"三项均一致为 {int(row.n_same_all)}/25。",
             "",
             "类别使用原每柱 Q70 阈值。每个外层训练折在剔除灰区前计算描述符方差上限和 Tf IQR，随后直接调用原峰形选模与拟合函数。主结果保留外层测试的全部样本。对照子集使用原灰区定义筛选外层测试预测，使样本范围对应原 OOF。折均值及范围按每项有定义的折汇总。",
             "", "| 指标 | 原 OOF | 全部外层测试，均值 [最小, 最大] | 去灰区外层测试，均值 [最小, 最大] |",
             "|---|---:|---:|---:|"]
    for metric in METRICS:
        cells = []
        for kind in ("all", "non_gray"):
            name = f"{kind}_{metric}"
            cells.append(f"{row[name+'_mean']:.4f} [{row[name+'_min']:.4f}, {row[name+'_max']:.4f}]"
                         f"（{int(row[name+'_defined_folds'])} 折）")
        lines.append(f"| {metric} | {row['original_'+metric]:.4f} | {' | '.join(cells)} |")
    lines.extend(["", "[逐柱结果](results/detailed_outputs/peak_shape_nested_cv/shape_nested_cv.csv) · [逐折结果](results/detailed_outputs/peak_shape_nested_cv/shape_nested_cv_folds.csv)"
                  f" · [计时](results/detailed_outputs/peak_shape_nested_cv/timing_{opt.column}.json)"])
    common.report_section(f"PEAK_NESTED-pilot-{opt.column}", "\n".join(lines))
    print(f"{opt.column}: {sec:.1f}s for {len(records)} outer folds; ten-column serial projection {estimate:.2f}h",
          flush=True)


if __name__ == "__main__":
    main()
