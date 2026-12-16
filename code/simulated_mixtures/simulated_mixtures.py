# Manuscript use: Figure 6; Tables S7 and S8.
# Inputs: saved RT predictions, observed RT and scoring parameters. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: 20261130 (random mixtures) or 20261201 (sensitivity). Typical runtime: about 19–20 minutes per full analysis.
"""Evaluate the prespecified scheme B shortlist using saved training-set predictions."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter

import paths as common

common.single_thread_env()
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import retention_nested_cv as t1
from intercolumn_retention import BANDS, BINS
from rule_b_and_three_layers import COLUMNS, OUT, PAIRS, PAIR_FIELDS, PASS_LIMIT, SHORTLIST, csv_atomic, quality_inputs, rec

SEED = 20261130
WORKERS = 4
SAMPLE_SIZES = (18, 10)
MAX_ESTIMATE_SEC = 3 * 60 * 60
NESTED_EXCLUSIONS = {"C8CE": ("N29",), "NBA": ("N56", "N29")}
COL_INDEX = pd.Index(COLUMNS, name="Column")
PAIR_INDEX = pd.MultiIndex.from_tuples(PAIRS, names=["Column_1", "Column_2"])
ID_COL = "NO.QSRR"
REPORT = common.ROOT / "analysis_output/analysis_notes.md"
METHODS = ("main", "amplified", "nested")
METHOD_LABELS = {"main": "主口径", "amplified": "误差放大", "nested": "嵌套口径"}


def read_predictions(path, subset, rt_col, prediction_col):
    frame = pd.read_csv(path).set_index("row_index", verify_integrity=True).sort_index()
    np.testing.assert_array_equal(frame.index.to_numpy(), np.arange(len(subset)))
    np.testing.assert_allclose(frame.y_true, subset[rt_col], rtol=0, atol=1e-12)
    np.testing.assert_allclose(frame.abs_error, abs(frame.y_pred_nested - frame.y_true)
                               if prediction_col == "y_pred_nested" else abs(frame.y_pred - frame.y_true),
                               rtol=1e-12, atol=1e-12)
    assert np.isfinite(frame[prediction_col]).all(), str(path)
    return pd.Series(frame[prediction_col].to_numpy(), index=subset[ID_COL], name=rt_col)


def intersect(actual, predictions):
    predicted = pd.concat(predictions, axis=1).reindex(index=actual.index, columns=actual.columns)
    in_pool = actual.notna().all(axis=1) & predicted.notna().all(axis=1)
    return actual.loc[in_pool], predicted.loc[in_pool]


def prepare():
    pipeline = common.load_pipeline()
    training = pipeline.load_csv(common.TRAIN)
    actual = training.set_index(ID_COL, verify_integrity=True)[[f"RT {c}" for c in COLUMNS]].set_axis(COLUMNS, axis=1)
    mae = pd.read_csv(common.RESULTS / "real_sample_errors/rt_errors_all.csv").set_index("Column", verify_integrity=True)
    loo_dir = {col: common.ORIGINAL / col / "tables" for col in COLUMNS}
    fallback = any(not (folder / "loo_cv_predictions.csv").is_file() for folder in loo_dir.values())
    main, nested, coverage = [], [], []
    for col in COLUMNS:
        rt_col = f"RT {col}"
        subset = training.dropna(subset=[rt_col]).reset_index(drop=True)
        folder = loo_dir[col]
        loo_path = folder / "loo_cv_predictions.csv"
        holdout_path = folder / "internal_test_predictions.csv"
        nested_dir = t1.archive_dir(col) if col in common.ARCHIVED else t1.column_dir(col)
        nested_path = nested_dir / "nested_cv_oof_predictions.csv"
        nested_raw = read_predictions(nested_path, subset, rt_col, "y_pred_nested")
        excluded = NESTED_EXCLUSIONS.get(col, ())
        nested_pred = nested_raw.drop(list(excluded))
        nested.append(nested_pred.rename(col))
        final_meta = common.metadata(col)
        loo_mae = float(final_meta["loo_mae"])
        n_loo = n_holdout = None
        if not fallback:
            modelling, external = pipeline.make_stratified_internal_split(subset[rt_col].to_numpy())
            loo = read_predictions(loo_path, subset.iloc[modelling], rt_col, "y_pred")
            holdout = read_predictions(holdout_path, subset.iloc[external], rt_col, "y_pred")
            assert not loo.index.intersection(holdout.index).size
            main_pred = pd.concat([loo, holdout], verify_integrity=True)
            assert main_pred.index.difference(subset[ID_COL]).empty and len(main_pred) == len(subset)
            np.testing.assert_allclose(abs(loo - actual.loc[loo.index, col]).mean(), loo_mae, rtol=1e-10, atol=1e-12)
            n_loo, n_holdout = len(loo), len(holdout)
        else:
            main_pred = nested_raw
        main.append(main_pred.rename(col))
        external_mae = float(mae.at[col, "MAE_min"])
        scale = max(1.0, external_mae / loo_mae)
        coverage.append(dict(column=col, training_measured_n=len(subset), LOO_n=n_loo, holdout_n=n_holdout,
                             main_n=len(main_pred), nested_raw_n=len(nested_raw), nested_n=len(nested_pred),
                             nested_excluded_ids=" ".join(excluded), LOO_MAE_min=loo_mae, T4_MAE_min=external_mae,
                             error_multiplier=scale, LOO_path=loo_path.relative_to(common.ROOT).as_posix(),
                             holdout_path=holdout_path.relative_to(common.ROOT).as_posix(),
                             nested_path=nested_path.relative_to(common.ROOT).as_posix()))
    coverage = pd.DataFrame(coverage)
    csv_atomic(coverage, OUT / "training_prediction_sources.csv")
    observed, predicted = intersect(actual, main)
    observed_nested, predicted_nested = intersect(actual, nested)
    factors = coverage.set_index("column").error_multiplier
    amplified = observed + factors * (predicted - observed)
    datasets = {"main": {
            "measured": observed, "main": predicted, "amplified": amplified},
        "nested": {"measured": observed_nested, "nested": predicted_nested}}
    pool = []
    baseline = []
    for name, data in datasets.items():
        measured = data["measured"]
        for id_ in measured.index:
            pool.append(dict(cohort=name, compound_id=id_))
        if len(measured) >= 30:
            for ca, cb in PAIRS:
                rho, _ = rec.spearman_score(measured[ca], measured[cb])
                baseline.append(dict(cohort=name, Column_1=ca, Column_2=cb, pool_n=len(measured), pool_rho_measured=rho))
    csv_atomic(pd.DataFrame(pool), OUT / "pseudo_pool_ids.csv")
    bands = pd.DataFrame(baseline, columns=["cohort", *PAIR_INDEX.names, "pool_n", "pool_rho_measured"])
    bands["pool_abs_rho_band"] = pd.cut(bands.pool_rho_measured.abs(), BINS, labels=BANDS, right=False)
    csv_atomic(bands, OUT / "pseudo_pool_pair_rho.csv")
    mode = ("七柱主口径统一改用 RETENTION_NESTED 外层预测，因存在未保存的逐化合物 LOO 文件。"
            if fallback else "七柱主口径均使用已保存的最终模型 LOO 与内部留出预测。")
    lines = ["## SIMULATION-2 伪样本输入核对", "",
             mode + "按原内部划分映射 row_index 后，与 RT_data 的对应实测 RT 逐行核对。"
             "实样只贡献误差放大公式中的逐柱 APPLICATION MAE。嵌套预测按指定 ID 排除与核对。", "",
             "| 柱 | LOO | 留出 | 主口径覆盖 | 嵌套覆盖（排除后） | LOO MAE | APPLICATION MAE | 放大倍数 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in coverage.itertuples():
        lines.append(f"| {r.column} | {r.LOO_n if not fallback else '—'} | "
                     f"{r.holdout_n if not fallback else '—'} | {r.main_n} | {r.nested_n} | "
                     f"{r.LOO_MAE_min:.4f} | {r.T4_MAE_min:.4f} | {r.error_multiplier:.4f} |")
    base = common.ORIGINAL.relative_to(common.ROOT).as_posix()
    lines.extend(["", f"主口径工件位于 {base}/<柱>/tables/ 的 loo_cv_predictions.csv 和 internal_test_predictions.csv。"
                  "嵌套逐化合物预测来自 RETENTION_NESTED；C18HD 和 C8CE 使用该轮核对过的历史 5 折、240 候选归档。",
                  f"主口径和误差放大共用 {len(observed)} 个化合物。嵌套口径在按列排除 C8CE 的 N29、"
                  f"NBA 的 N56 和 N29 后，交集为 {len(observed_nested)} 个。"
                  f"误差放大公式直接产生 {int(amplified.lt(0).sum().sum())} 个低于零的预测 RT，按原式保留。", "",
                  "[逐柱来源、覆盖与倍数](results/detailed_outputs/simulated_mixtures/training_prediction_sources.csv) · "
                  "[伪样本池 ID](results/detailed_outputs/simulated_mixtures/pseudo_pool_ids.csv) · [池内实测绝对 ρ 分档](results/detailed_outputs/simulated_mixtures/pseudo_pool_pair_rho.csv)"])
    if min(len(observed), len(observed_nested)) < 30:
        lines.extend(["", "有化合物池不足 30，按预设条件停止抽样。"])
    common.report_section("SIMULATION-2-inputs", "\n".join(lines))
    print(f"Prediction provenance checked. Main pool {len(observed)}, nested pool {len(observed_nested)}.", flush=True)
    return datasets, bands


def evaluate(series, positions):
    rt = series.iloc[positions].copy()
    sample = rt.index.to_frame(index=False, name=ID_COL)
    rt.index = sample.index
    weights = rec.compute_area_weights(sample, None)
    single, _ = rec.compute_single_column_scores(sample, rt, weights, {}, ID_COL, None)
    pairs, _, _ = rec.compute_2d_recommendations(sample, rt, weights, single, ID_COL)
    css = single.set_index("Column").loc[COL_INDEX, "CSS"].to_numpy()
    scores = pairs.set_index(PAIR_INDEX.names).loc[PAIR_INDEX, PAIR_FIELDS].to_numpy()
    assert np.isfinite(css).all() and np.isfinite(scores).all(), rt
    return css, scores


def init_worker(datasets, pair_quality):
    global DATASETS, PAIR_QUALITY
    DATASETS = datasets
    PAIR_QUALITY = pair_quality


def ranking_agreement(predicted, measured, top):
    # Canonical v4 column and pair order breaks exact ties for the fixed-size shortlist.
    shortlist = np.argsort(-predicted, kind="stable")[:top]
    hit = int(np.argmax(measured) in shortlist)
    return float(spearmanr(predicted, measured).statistic), hit


def run_chunk(cohort, n, start, draws):
    data = DATASETS[cohort]
    methods = [name for name in data if name != "measured"]
    rows, details = [], []
    for draw, pos in enumerate(draws, start):
        a_css, a_scores = evaluate(data["measured"], pos)
        a_toss = a_scores[:, 0]
        a_integrated = 0.5 * (a_toss + PAIR_QUALITY)
        for name in methods:
            p_css, p_scores = evaluate(data[name], pos)
            p_toss = p_scores[:, 0]
            t_rho, t_hit = ranking_agreement(p_toss, a_toss, SHORTLIST)
            i_rho, i_hit = ranking_agreement(0.5 * (p_toss + PAIR_QUALITY), a_integrated, SHORTLIST)
            c_rho, c_hit = ranking_agreement(p_css, a_css, 2)
            rows.append((name, n, draw, t_rho, t_hit, i_rho, i_hit, c_rho, c_hit))
            details.append((name, n, draw, p_scores, a_scores))
    return rows, details


DRAW_FIELDS = ["method", "n", "draw", "TOSS_rank_rho", "TOSS_top5_hit",
               "Integrated2D_B_rank_rho", "Integrated2D_B_top5_hit", "CSS_rank_rho", "CSS_top2_hit"]
RATE_FIELDS = ["TOSS_top5_hit", "Integrated2D_B_top5_hit", "CSS_top2_hit"]
RHO_FIELDS = ["TOSS_rank_rho", "Integrated2D_B_rank_rho", "CSS_rank_rho"]
DETAIL_FIELDS = [*PAIR_INDEX.names, "method", "n", "draw",
                 *(f"{field}_{mode}" for mode in ("predicted", "measured") for field in PAIR_FIELDS)]


def schedule(executor, datasets):
    # The parallel pilot measures runtime only. Its selections are regenerated for the final run.
    pilot_start = perf_counter()
    pilot = [executor.submit(run_chunk, "main", 18, 0, np.tile(np.arange(18), (3, 1)))
             for _ in range(WORKERS)]
    for future in pilot:
        future.result()
    pilot_elapsed = perf_counter() - pilot_start
    pilot_evaluations = WORKERS * 3 * 3
    estimated = pilot_elapsed * (len(SAMPLE_SIZES) * 1000 * 5) / pilot_evaluations
    total = 500 if estimated > MAX_ESTIMATE_SEC else 1000
    print(f"Parallel timing: {pilot_elapsed:.2f} s, projected {estimated / 60:.1f} min. {total} draws per n.", flush=True)

    jobs = []
    selections = []
    for cohort, data in datasets.items():
        ids = data["measured"].index
        rng = np.random.default_rng(SEED)
        for n in SAMPLE_SIZES:
            # Draw 10-compound and 18-compound samples from deterministic separate sections of the same stream.
            all_draws = np.stack([np.sort(rng.choice(len(ids), n, replace=False)) for _ in range(1000)])
            draws = all_draws[:total]
            for i, selected in enumerate(draws, 1):
                selections.append(dict(cohort=cohort, n=n, draw=i, compound_ids=" ".join(ids[selected])))
            for start in range(0, total, 50):
                jobs.append(executor.submit(run_chunk, cohort, n, start + 1, draws[start:start + 50]))
    csv_atomic(pd.DataFrame(selections), OUT / "pseudo_draw_compounds.csv")
    return jobs, total, estimated


def simulation(datasets, bands):
    _, _, pair_quality = quality_inputs()
    start = perf_counter()
    rows, detail_chunks = [], []
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=init_worker,
                             initargs=(datasets, pair_quality.loc[PAIR_INDEX].to_numpy())) as executor:
        jobs, total, estimated = schedule(executor, datasets)
        for number, task in enumerate(as_completed(jobs), 1):
            chunk_rows, chunk_details = task.result()
            rows.extend(chunk_rows)
            for name, n, draw, predicted, measured in chunk_details:
                data = pd.DataFrame(np.column_stack((predicted, measured)), columns=DETAIL_FIELDS[5:])
                data = data.assign(method=name, n=n, draw=draw, Column_1=PAIR_INDEX.get_level_values(0),
                                   Column_2=PAIR_INDEX.get_level_values(1))
                detail_chunks.append(data)
            if number % 8 == 0 or number == len(jobs):
                print(f"Simulation blocks {number}/{len(jobs)} complete after {perf_counter()-start:.0f} s.", flush=True)
    draws = pd.DataFrame(rows, columns=DRAW_FIELDS).sort_values(["method", "n", "draw"])
    assert draws.groupby(["method", "n"]).size().eq(total).all() and len(draws) == len(METHODS) * len(SAMPLE_SIZES) * total
    assert not draws.duplicated(["method", "n", "draw"]).any()
    csv_atomic(draws, OUT / "pseudo_draw_metrics.csv")
    details = pd.concat(detail_chunks, ignore_index=True)[DETAIL_FIELDS]
    details["cohort"] = np.where(details.method.eq("nested"), "nested", "main")
    keys = ["cohort", *PAIR_INDEX.names]
    details = details.merge(bands[keys + ["pool_abs_rho_band"]], on=keys, validate="many_to_one")
    details["delta_abs_rho"] = details.Spearman_r_predicted.abs() - details.Spearman_r_measured.abs()
    assert len(details) == len(draws) * len(PAIRS) and details.pool_abs_rho_band.notna().all()
    details = details.sort_values(["method", "n", "draw", *PAIR_INDEX.names])
    path = OUT / "pseudo_pair_components.csv.gz"
    temp = path.with_suffix(".tmp")
    details.to_csv(temp, index=False, encoding="utf-8-sig", compression={"method": "gzip", "mtime": 0})
    temp.replace(path)
    elapsed = perf_counter() - start
    common.atomic_json(OUT / "pseudo_run_settings.json", dict(
        seed=SEED, draws_per_size=total, workers=WORKERS, projected_seconds_for_1000=estimated, elapsed_seconds=elapsed))
    return draws, details, total, elapsed


def distribution(vals):
    q = vals.quantile([0.025, 0.5, 0.975])
    return dict(q025=q.loc[0.025], median=q.loc[0.5], q975=q.loc[0.975])


def summaries(draws, details, total, elapsed):
    rows, orthogonal = [], []
    for (method, n), group in draws.groupby(["method", "n"]):
        for field in RHO_FIELDS:
            rows.append(dict(method=method, n=n, metric=field, draws=total, **distribution(group[field])))
        for field in RATE_FIELDS:
            rows.append(dict(method=method, n=n, metric=field, draws=total,
                             hits=int(group[field].sum()), hit_rate=group[field].mean()))
    summary = pd.DataFrame(rows)
    csv_atomic(summary, OUT / "pseudo_summary.csv")
    for (method, n, band), group in details.groupby(["method", "n", "pool_abs_rho_band"], observed=True):
        x = distribution(group.delta_abs_rho)
        across_draws = distribution(group.groupby("draw").delta_abs_rho.median())
        orthogonal.append(dict(method=method, n=n, pool_abs_rho_band=band, draws=group.draw.nunique(),
                               n_pairs_per_draw=len(group) // group.draw.nunique(), **x,
                               **{f"draw_median_{k}": v for k, v in across_draws.items()}))
    orth = pd.DataFrame(orthogonal)
    csv_atomic(orth, OUT / "pseudo_orthogonality_bands.csv")
    lines = ["## SIMULATION-2 伪样本检验结果", "",
             f"n=18 和 n=10 分别抽样 {total} 次。种子为 {SEED}，抽样在每个池内无放回。"
             f"主口径与误差放大复用同一批抽样，嵌套按其适用池抽样。四个单线程进程用时 {elapsed/60:.1f} 分钟。",
             "CSS、TOSS 与等面积权重均由 v4 计算。Spearman 对并列分采用平均秩，短名单和实测首位遇完全并列时"
             "按 v4 的固定柱顺序决胜。TOSS 前五和 CSS 前二的随机参考分别为 5/21 和 2/7。",
             "下表秩相关括号内为抽样分布的 2.5–97.5% 分位。Integrated2D_B 的预测与实测共用固定峰形分，"
             "该指标只作参考。", "",
             "| 口径 | n | TOSS ρ | TOSS 前五命中 | Integrated2D_B ρ | Integrated2D_B 前五命中 | CSS ρ | CSS 前二命中 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        for n in SAMPLE_SIZES:
            lookup = summary[(summary.method == method) & (summary.n == n)].set_index("metric")
            result = []
            for rho, hit in zip(RHO_FIELDS, RATE_FIELDS):
                vals = lookup.loc[rho]
                rate = lookup.loc[hit]
                result.extend([f"{vals['median']:.4f} [{vals.q025:.4f}, {vals.q975:.4f}]",
                               f"{int(rate.hits)}/{total} ({rate.hit_rate:.4f})"])
            lines.append(f"| {METHOD_LABELS[method]} | {n} | " + " | ".join(result) + " |")
    lines.extend(["", "正交性分档按各化合物池全体实测绝对 ρ 固定。下表为每档的 |ρ预测| − |ρ实测| 中位数，"
                  "跨抽样的配对分布分位和逐次样本内中位数的分位均在 CSV 中。", "",
                  "| 口径 | n | <0.4 | 0.4–<0.7 | ≥0.7 |", "|---|---:|---:|---:|---:|"])
    for method in METHODS:
        for n in SAMPLE_SIZES:
            g = orth[(orth.method == method) & (orth.n == n)].set_index("pool_abs_rho_band")
            display = [f"{g.at[band,'median']:.4f} ({g.at[band,'n_pairs_per_draw']} 组)" if band in g.index else "—"
                       for band in BANDS]
            lines.append(f"| {METHOD_LABELS[method]} | {n} | " + " | ".join(display) + " |")
    lines.extend(["", "[汇总指标](results/detailed_outputs/simulated_mixtures/pseudo_summary.csv) · [正交分档](results/detailed_outputs/simulated_mixtures/pseudo_orthogonality_bands.csv) · "
                  "[逐次指标](results/detailed_outputs/simulated_mixtures/pseudo_draw_metrics.csv) · [逐次样本 ID](results/detailed_outputs/simulated_mixtures/pseudo_draw_compounds.csv) · "
                  "[逐次 TOSS 分项与柱间 ρ](results/detailed_outputs/simulated_mixtures/pseudo_pair_components.csv.gz)"])
    common.report_section("SIMULATION-2-results", "\n".join(lines))
    return summary


def verdict(summary):
    criteria = {"二维短名单": [("TOSS_top5_hit", "TOSS 前五命中率", "hit_rate"),
                                 ("TOSS_rank_rho", "TOSS 排名 Spearman 中位数", "median")],
                "单柱排序": [("CSS_top2_hit", "CSS 前二命中率", "hit_rate"),
                             ("CSS_rank_rho", "CSS 排名 Spearman 中位数", "median")]}
    table = []
    indexed = summary[summary.n.eq(18)].set_index(["method", "metric"], verify_integrity=True)
    for claim, metrics in criteria.items():
        for method in METHODS[:2]:
            for field, label, stat in metrics:
                value = float(indexed.loc[(method, field), stat])
                table.append(dict(claim=claim, method=method, metric=field, label=label,
                                  n=18, value=value, threshold=PASS_LIMIT, passes=value >= PASS_LIMIT))
    decisions = pd.DataFrame(table)
    csv_atomic(decisions, OUT / "prespecified_decision.csv")
    lines = ["## SIMULATION-3 方案 B 预设判定", "",
             "判定使用 n=18 的主口径与误差放大口径。每项门槛均为 ≥0.50。具体结果如下。", "",
             "| 论点 | 口径 | 指标 | 数值 | 过线 |", "|---|---|---|---:|---|"]
    for row in decisions.itertuples():
        lines.append(f"| {row.claim} | {METHOD_LABELS[row.method]} | {row.label} | {row.value:.4f} | "
                     f"{'是' if row.passes else '否'} |")
    lines.append("")
    for claim, group in decisions.groupby("claim", sort=False):
        lines.append(f"- **{claim}论点：{'成立' if group.passes.all() else '不成立'}。**")
    lines.extend(["", "n=10、嵌套口径、Integrated2D_B 和正交性为描述项。"])
    common.report_section("SIMULATION-3", "\n".join(lines))
    print(decisions.to_string(index=False), flush=True)


def main():
    datasets, bands = prepare()
    if min(len(data["measured"]) for data in datasets.values()) < 30:
        print("A pool has fewer than 30 compounds. Stopped at the prespecified gate.", flush=True)
        return
    summary = summaries(*simulation(datasets, bands))
    verdict(summary)


if __name__ == "__main__":
    main()
