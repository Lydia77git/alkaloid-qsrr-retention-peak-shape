# Manuscript use: Figure 6; Tables S7 and S8. Post hoc.
# Inputs: saved RT predictions, observed RT and scoring parameters. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: 20261130 (random mixtures) or 20261201 (sensitivity). Typical runtime: about 19–20 minutes per full analysis.
"""Post hoc sensitivity analysis using the frozen SIMULATION pool and v4 scoring."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter
from unittest.mock import patch

import paths as common

common.single_thread_env()
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

import simulated_mixtures as r6
from intercolumn_retention import BANDS, matched_sets
from shortlist_application_diagnostics import OUT, md_table

SEED = 20261201
NEIGHBORS = {18: 30, 10: 20}
RANDOM, CLUSTERED = "random", "clustered"
MAIN, ALL, NEW = "main", "amplified", "new_amplified"
DESIGNS = {RANDOM: (NEW,), CLUSTERED: (MAIN, NEW)}
DESIGN_LABELS = {RANDOM: "随机", CLUSTERED: "聚集"}
ERROR_LABELS = {MAIN: "LOO / 留出", ALL: "全部化合物放大", NEW: "新化合物放大"}
HIGH_BAND = BANDS[-1]
NOMINAL_DRAWS = 1000


def prepare_inputs():
    with patch.object(r6, "csv_atomic"), patch.object(common, "report_section"):
        datasets, baseline_bands = r6.prepare()
    pool = datasets["main"]["measured"]
    main = datasets["main"]["main"]
    saved = pd.read_csv(r6.OUT / "pseudo_pool_ids.csv").query("cohort == 'main'")
    np.testing.assert_array_equal(pool.index, saved.compound_id)
    assert len(pool) == 69 and pool.index.equals(main.index)
    prior_inputs = pd.read_csv(r6.OUT / "training_prediction_sources.csv").set_index("column", verify_integrity=True)
    t4 = pd.read_csv(common.RESULTS / "real_sample_errors/rt_errors_new.csv").set_index("Column", verify_integrity=True)
    factors = prior_inputs[["LOO_MAE_min"]].copy()
    factors["T4_new_n"] = t4.n
    factors["T4_new_MAE_min"] = t4.MAE_min
    factors["s_c"] = (factors.T4_new_MAE_min / factors.LOO_MAE_min).clip(lower=1)
    assert factors.s_c.notna().all()
    factors = factors.loc[list(r6.COLUMNS)]
    amplified = pool + factors.s_c * (main - pool)
    factors["negative_prediction_n_in_pool"] = amplified.lt(0).sum()
    r6.csv_atomic(factors.reset_index(), OUT / "new_compound_error_factors.csv")
    common_inputs = {"measured": pool, NEW: amplified}
    return {RANDOM: common_inputs, CLUSTERED: {**common_inputs, MAIN: main}}, baseline_bands, factors


def indexed_smiles(path, id_col):
    return pd.read_csv(path, usecols=[id_col, "SMILES"]).set_index(id_col, verify_integrity=True).SMILES


def fingerprint_matrix(smiles):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fingerprints = []
    for compound, structure in smiles.items():
        molecule = Chem.MolFromSmiles(structure)
        if molecule is None:
            raise ValueError(f"Invalid SMILES for {compound}")
        fingerprints.append(generator.GetFingerprint(molecule))
    similarity = np.asarray([DataStructs.BulkTanimotoSimilarity(fp, fingerprints) for fp in fingerprints])
    np.testing.assert_array_equal(similarity, similarity.T)
    np.testing.assert_array_equal(np.diag(similarity), np.ones(len(fingerprints)))
    return similarity


def similarity_inputs(pool):
    training = indexed_smiles(common.ROOT / "data/tf_data_enhanced.csv", r6.ID_COL)
    release = indexed_smiles(common.ROOT / "data/training_compounds.csv", "compound_id")
    pd.testing.assert_series_equal(training.reindex(pool.index), release.reindex(pool.index), check_names=False)
    _, _, measured = matched_sets()
    application = indexed_smiles(common.ROOT / "data/real_sample_area.csv", "compound_id")
    return fingerprint_matrix(training.loc[pool.index]), fingerprint_matrix(application.loc[measured.index]), measured


def make_draws(pool, similarities, count):
    rng = np.random.default_rng(SEED)
    draws, rows = {}, []
    # Force the seed itself to be first if several fingerprints have Tanimoto=1.
    order_scores = similarities.copy()
    np.fill_diagonal(order_scores, np.inf)
    nearest = np.argsort(-order_scores, axis=1, kind="stable")
    for size, neighbor_count in NEIGHBORS.items():
        for design in (RANDOM, CLUSTERED):
            samples = []
            for number in range(1, count + 1):
                seed = int(rng.integers(len(pool))) if design == CLUSTERED else None
                eligible = len(pool) if seed is None else nearest[seed, :neighbor_count]
                positions = np.sort(rng.choice(eligible, size, replace=False))
                rows.append(dict(sampling=design, n=size, draw=number, neighbor_n=len(pool) if seed is None else neighbor_count,
                                 seed_compound="" if seed is None else pool.index[seed],
                                 compound_ids=" ".join(pool.index[positions])))
                samples.append(positions)
            draws[design, size] = np.stack(samples)
    r6.csv_atomic(pd.DataFrame(rows), OUT / "pseudo_draw_compounds.csv")
    return draws


def mean_pair_similarity(similarity):
    return float(similarity[np.triu_indices(len(similarity), k=1)].mean())


def calibration(draws, pool, similarity, application_similarity, application_rt):
    actual = {"mean_pairwise_Tanimoto": mean_pair_similarity(application_similarity),
              **{f"RT_SD_{c}": application_rt[c].std(ddof=1) for c in r6.COLUMNS}}
    counts = {"mean_pairwise_Tanimoto": len(application_rt),
              **{f"RT_SD_{c}": int(application_rt[c].count()) for c in r6.COLUMNS}}
    rows = []
    for (design, n), positions in draws.items():
        for number, ids in enumerate(positions, 1):
            sds = pool.iloc[ids].std(ddof=1)
            rows.append(dict(sampling=design, n=n, draw=number,
                             mean_pairwise_Tanimoto=mean_pair_similarity(similarity[np.ix_(ids, ids)]),
                             **{f"RT_SD_{c}": sds[c] for c in r6.COLUMNS}))
    values = pd.DataFrame(rows)
    r6.csv_atomic(values, OUT / "calibration_draw_metrics.csv")
    rows = []
    for (design, n), group in values.groupby(["sampling", "n"]):
        for metric, reference in actual.items():
            summary = r6.distribution(group[metric])
            rows.append(dict(sampling=design, n=n, metric=metric, application_n=counts[metric],
                             application_value=reference, **summary,
                             absolute_median_gap=abs(summary["median"] - reference)))
    summary = pd.DataFrame(rows)
    r6.csv_atomic(summary, OUT / "sampling_calibration.csv")
    return summary


def simulate(datasets, positions, bands):
    _, _, pair_quality = r6.quality_inputs()
    since = perf_counter()
    steps, rows, differences = {}, [], []
    with ProcessPoolExecutor(max_workers=r6.WORKERS, initializer=r6.init_worker,
                             initargs=(datasets, pair_quality.loc[r6.PAIR_INDEX].to_numpy())) as executor:
        for (design, n), draws in positions.items():
            for start in range(0, len(draws), 50):
                task = executor.submit(r6.run_chunk, design, n, start + 1, draws[start:start + 50])
                steps[task] = design
        for i, task in enumerate(as_completed(steps), 1):
            design = steps[task]
            results, details = task.result()
            rows.extend((design, *row) for row in results)
            for method, n, draw, pred, actual in details:
                differences.append(pd.DataFrame(dict(sampling=design, method=method, n=n, draw=draw,
                    Column_1=r6.PAIR_INDEX.get_level_values(0), Column_2=r6.PAIR_INDEX.get_level_values(1),
                    rho_predicted=pred[:, -1], rho_measured=actual[:, -1])))
            if i % 8 == 0 or i == len(steps):
                print(f"SENSITIVITY-2 blocks {i}/{len(steps)} complete after {perf_counter()-since:.0f} s.", flush=True)
    draws = pd.DataFrame(rows, columns=["sampling", *r6.DRAW_FIELDS]).sort_values(["sampling", "method", "n", "draw"])
    r6.csv_atomic(draws, OUT / "pseudo_draw_metrics.csv")
    keys = list(r6.PAIR_INDEX.names)
    baseline = bands[bands.cohort.eq("main")][keys + ["pool_abs_rho_band"]]
    rho = pd.concat(differences, ignore_index=True).merge(baseline, on=keys, validate="many_to_one")
    rho["delta_abs_rho"] = rho.rho_predicted.abs() - rho.rho_measured.abs()
    rho = rho.sort_values(["sampling", "method", "n", "draw", *keys])
    path = OUT / "pseudo_pair_orthogonality.csv.gz"
    temp = path.with_suffix(".tmp")
    rho.to_csv(temp, index=False, encoding="utf-8-sig", compression={"method": "gzip", "mtime": 0})
    temp.replace(path)
    return draws, rho, perf_counter()-since


def summarize(draws, differences):
    scores, orthogonality = [], []
    labels = ["sampling", "method", "n"]
    for key, group in draws.groupby(labels):
        key = dict(zip(labels, key))
        for metric in r6.RHO_FIELDS:
            scores.append(dict(**key, metric=metric, draws=len(group), **r6.distribution(group[metric])))
        for metric in r6.RATE_FIELDS:
            scores.append(dict(**key, metric=metric, draws=len(group), hits=int(group[metric].sum()),
                               hit_rate=group[metric].mean()))
    for key, group in differences.groupby([*labels, "pool_abs_rho_band"], observed=True):
        key = dict(zip([*labels, "pool_abs_rho_band"], key))
        draw_medians = group.groupby("draw").delta_abs_rho.median()
        orthogonality.append(dict(**key, draws=len(draw_medians), n_pairs_per_draw=len(group)//len(draw_medians),
                                 **r6.distribution(group.delta_abs_rho),
                                 **{f"draw_median_{k}": v for k, v in r6.distribution(draw_medians).items()}))
    summaries = pd.DataFrame(scores)
    orth = pd.DataFrame(orthogonality)
    r6.csv_atomic(summaries, OUT / "new_pseudo_summary.csv")
    r6.csv_atomic(orth, OUT / "new_pseudo_orthogonality_bands.csv")
    return summaries, orth


def combined_table(summary, orth):
    historical = pd.read_csv(r6.OUT / "pseudo_summary.csv").assign(sampling=RANDOM)
    historical_orth = pd.read_csv(r6.OUT / "pseudo_orthogonality_bands.csv").assign(sampling=RANDOM)
    score = pd.concat([historical[historical.method.isin([MAIN, ALL])], summary], ignore_index=True)
    rho = pd.concat([historical_orth[historical_orth.method.isin([MAIN, ALL])], orth], ignore_index=True)
    metrics = dict(TOSS_top5_hit="hit_rate", TOSS_rank_rho="median", CSS_top2_hit="hit_rate", CSS_rank_rho="median")
    rows = []
    for design in (RANDOM, CLUSTERED):
        for method in (MAIN, ALL, NEW):
            for n in NEIGHBORS:
                indices = score[(score.sampling == design) & (score.method == method) & (score.n == n)].set_index(
                    "metric", verify_integrity=True)
                band = rho[(rho.sampling == design) & (rho.method == method) & (rho.n == n)
                           & (rho.pool_abs_rho_band == HIGH_BAND)]
                label = "未运行" if indices.empty else "simulated_mixtures" if design == RANDOM and method != NEW else "mixture_sensitivity"
                row = dict(sampling=design, method=method, n=n, source=label)
                if not indices.empty:
                    row["draws"] = int(indices.draws.iloc[0])
                    row.update({metric: indices.at[metric, stat] for metric, stat in metrics.items()})
                    row["high_band_delta_abs_rho_median"] = band["median"].item()
                rows.append(row)
    table = pd.DataFrame(rows)
    r6.csv_atomic(table, OUT / "post_hoc_sensitivity_summary.csv")
    return table


def report(factors, calibrations, combined, summary, orth, settings):
    def interval(row):
        return f"{row['median']:.4f} [{row.q025:.4f}, {row.q975:.4f}]"

    lines = ["## SENSITIVITY-2 伪样本事后敏感性（post hoc sensitivity）", "",
             "沿用 SIMULATION 的同一 69 个化合物、等面积权重和 v4 评分。SIMULATION-3 预设判定保持原值。"
             "这里的 LOO 口径沿用 SIMULATION 的已保存主预测，建模集使用 LOO，内部留出集使用已保存留出预测。"
             "新化合物放大使用 APPLICATION 新化合物子集 MAE 与 LOO MAE 的比值，下限为 1，逐柱作用于主预测残差。",
             f"随机种子为 {SEED}。新计算 n=18、n=10 各 {settings['draws_per_size']} 次。"
             f"根据 SIMULATION 同等规模用时预估 {settings['estimated_seconds_for_1000']/60:.1f} 分钟。"
             f"本轮正式评分耗时 {settings['elapsed_seconds']/60:.1f} 分钟。",
             "聚集抽样先随机选种子，按 Morgan 位指纹（半径 2，2048 位）的 Tanimoto 取最近 30 个（n=18）"
             "或 20 个（n=10），再在邻域内无放回抽样。邻域含种子，抽中种子由随机抽样决定。"
             "同分邻居按 SIMULATION 化合物池顺序确定。两套聚集误差口径使用同一批抽样。"
             "聚集 × 全部化合物放大留空，本轮预设的聚集计算为主口径和新化合物放大。", "",
             "### 新化合物误差放大系数", "",
             *md_table(factors.reset_index(), ["column", "T4_new_n", "T4_new_MAE_min", "LOO_MAE_min", "s_c"],
                       ["柱", "APPLICATION 新化合物 n", "APPLICATION 新化合物 MAE", "LOO MAE", "s_c"]), "",
             "### 抽样方式与误差口径汇总", ""]
    display = combined.copy().fillna("—")
    display.sampling = display.sampling.map(DESIGN_LABELS)
    display.method = display.method.map(ERROR_LABELS)
    lines.extend(md_table(display, ["sampling", "method", "n", "source", "TOSS_top5_hit", "TOSS_rank_rho",
                                    "CSS_top2_hit", "CSS_rank_rho", "high_band_delta_abs_rho_median"],
                          ["抽样", "误差", "n", "来源", "TOSS 前五命中率", "TOSS ρ 中位数", "CSS 前二命中率",
                           "CSS ρ 中位数", "实测绝对 ρ≥0.7 档差中位数"]))
    lines.extend(["", "### 新运行的完整秩相关与命中率", "",
                  "括号为 2.5–97.5% 抽样分位。前五命中和前二命中分别以 5/21 和 2/7 为随机参考。",
                  "", "| 抽样 | 误差 | n | TOSS ρ | TOSS 前五 | Integrated2D_B ρ | Integrated2D_B 前五 | CSS ρ | CSS 前二 |",
                  "|---|---|---:|---|---:|---|---:|---|---:|"])
    for (design, method, n), group in summary.groupby(["sampling", "method", "n"], sort=False):
        idx = group.set_index("metric")
        values = []
        for rho_metric, hit_metric in zip(r6.RHO_FIELDS, r6.RATE_FIELDS):
            hit = idx.loc[hit_metric]
            values.extend([interval(idx.loc[rho_metric]), f"{int(hit.hits)}/{int(hit.draws)} ({hit.hit_rate:.4f})"])
        lines.append(f"| {DESIGN_LABELS[design]} | {ERROR_LABELS[method]} | {n} | " + " | ".join(values) + " |")
    lines.extend(["", "### 各正交性档的预测与实测绝对 ρ 之差", "",
                  "各档按 SIMULATION 整体化合物池的实测绝对 ρ 固定。分位数描述该档的成对差值分布。", ""])
    o = orth.copy()
    o["sampling"] = o["sampling"].map(DESIGN_LABELS)
    o["method"] = o["method"].map(ERROR_LABELS)
    o["delta"] = [interval(row) for _, row in o.iterrows()]
    lines.extend(md_table(o, ["sampling", "method", "n", "pool_abs_rho_band", "n_pairs_per_draw", "delta"],
                          ["抽样", "误差", "n", "整池实测绝对 ρ 档", "每次组合数", "差值中位数与分位数"]))
    lines.extend(["", "### 对实样结构相似度和保留时间离散度的校准", "",
                  "实样结构相似度为 18 个化合物的平均两两 Tanimoto。实样 RT 为逐柱可用实测值的样本标准差"
                  "（分母 n−1）。靠近程度按伪样本中位数与实样值的绝对差判断。", ""])
    for n in NEIGHBORS:
        group = calibrations[calibrations.n.eq(n)].set_index(["metric", "sampling"])
        comparison = []
        for metric in calibrations.metric.unique():
            random = group.loc[(metric, RANDOM)]
            cluster = group.loc[(metric, CLUSTERED)]
            gaps = (random.absolute_median_gap, cluster.absolute_median_gap)
            closer = "相同" if np.isclose(*gaps, rtol=0, atol=1e-12) else DESIGN_LABELS[[RANDOM, CLUSTERED][np.argmin(gaps)]]
            comparison.append(dict(metric=metric, n=random.application_n.astype(int), actual=random.application_value,
                                   random=interval(random), clustered=interval(cluster), closer=closer))
        comp = pd.DataFrame(comparison)
        closer_rts = comp[comp.metric.str.startswith("RT_SD")].closer
        lines.extend([f"#### 伪样本 n={n}", "",
                      *md_table(comp, ["metric", "n", "actual", RANDOM, CLUSTERED, "closer"],
                                ["指标", "实样 n", "实样值", "随机中位数与分位数", "聚集中位数与分位数", "更接近"]),
                      "", f"平均 Tanimoto 以{comp.iloc[0].closer}抽样更接近实样。七柱 RT 标准差中，"
                      f"{int(closer_rts.eq('随机').sum())} 根以随机更近，"
                      f"{int(closer_rts.eq('聚集').sum())} 根以聚集更近，"
                      f"{int(closer_rts.eq('相同').sum())} 根相同。", ""])
    lines.extend(["[敏感性汇总](results/detailed_outputs/mixture_sensitivity/post_hoc_sensitivity_summary.csv) · "
                  "[所有新指标](results/detailed_outputs/mixture_sensitivity/new_pseudo_summary.csv) · [正交性分档](results/detailed_outputs/mixture_sensitivity/new_pseudo_orthogonality_bands.csv) · "
                  "[校准](results/detailed_outputs/mixture_sensitivity/sampling_calibration.csv) · [后续 SI 草稿](results/detailed_outputs/mixture_sensitivity/mixture_sensitivity_notes.md)"])
    common.report_section("SENSITIVITY-2", "\n".join(lines))


def si_draft(combined, calibration_table):
    focal = pd.read_csv(OUT / "c8ce_fc8hl_correlation.csv").iloc[0]
    main = combined.loc[combined.source.ne("未运行")].copy()
    main.method = main.method.map({MAIN: "LOO / holdout", ALL: "All-application MAE", NEW: "New-compound MAE"})
    tanimoto = calibration_table.query("metric == 'mean_pairwise_Tanimoto'")
    lines = ["# Post hoc sensitivity", "",
             "These analyses were added after the prespecified scheme B evaluation. "
             "The prespecified decisions for the two-dimensional shortlist and single-column ranking were retained.",
             "", "## Application shortlists (post hoc sensitivity)", "",
             f"C8CE × FC8HL ranked first for the matched measured RTs and ranked ninth and eleventh "
             f"for the full and matched predictions, respectively. The matched set comprised {int(focal.n)} compounds "
             f"with a summed peak-area fraction of {focal.matched_area_sum:.4f}. The intercolumn Spearman correlations "
             f"were {focal.rho_predicted:.4f} for predicted RTs and {focal.rho_measured:.4f} for measured RTs.", "",
             "The [21 pair-system rankings](application_pairs_three_layers.csv), "
             "[shortlist cross-ranks](application_shortlist_cross_ranks.csv), "
             "[seven single-column rankings](application_single_three_layers.csv), and "
             "[compound-level C8CE × FC8HL RTs](c8ce_fc8hl_compound_rt.csv) accompany this analysis.", "",
             "## Pseudo-sample evaluation (post hoc sensitivity)", "",
             "The analysis retained the 69-compound pool, equal-area weighting, and v4 scoring functions. "
             "The new-compound error multiplier was the ratio of the application MAE for new compounds to the LOO MAE, "
             "with a minimum of 1. The multiplier was applied to the saved modeling-set LOO and internal holdout residuals. "
             "Clustered samples were drawn from the nearest 30 or 20 compounds to a randomly selected seed for "
             "sample sizes of 18 or 10, respectively. Neighbors were ranked by Tanimoto similarity from radius-2, "
             "2048-bit Morgan fingerprints. The random baseline and random all-application MAE results came from SIMULATION.",
             "", *md_table(main, ["sampling", "method", "n", "TOSS_top5_hit", "TOSS_rank_rho",
                                   "CSS_top2_hit", "CSS_rank_rho", "high_band_delta_abs_rho_median"],
                           ["Sampling", "Error basis", "n", "TOSS top-five hit rate", "Median TOSS rank ρ",
                            "CSS top-two hit rate", "Median CSS rank ρ", "Median absolute ρ difference in high band"]),
             "", "## Sample calibration (post hoc sensitivity)", "",
             *md_table(tanimoto, ["sampling", "n", "application_value", "median", "q025", "q975"],
                       ["Sampling", "n", "Application mean Tanimoto", "Median", "2.5th percentile", "97.5th percentile"]),
             "", "The [calibration table](sampling_calibration.csv) includes sample standard deviations for the seven "
             "columns using measured RTs and absolute distances from the application values. "
             "[Full ranking metrics](new_pseudo_summary.csv), [orthogonality strata](new_pseudo_orthogonality_bands.csv), "
             "and [new-compound error multipliers](new_compound_error_factors.csv) are provided as source data."]
    (OUT / "mixture_sensitivity_notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    datasets, bands, factors = prepare_inputs()
    pool = datasets[RANDOM]["measured"]
    similarity, app_similarity, app_rt = similarity_inputs(pool)
    prior = common.load_json(r6.OUT / "pseudo_run_settings.json")
    # Each round uses 5 official evaluations per replicate across its scenarios.
    estimated = prior["elapsed_seconds"] * NOMINAL_DRAWS / prior["draws_per_size"]
    count = 500 if estimated > 3600 else NOMINAL_DRAWS
    print(f"SENSITIVITY-2 estimate {estimated/60:.1f} min from SIMULATION. Running {count} draws per size and design.", flush=True)
    positions = make_draws(pool, similarity, count)
    calibration_table = calibration(positions, pool, similarity, app_similarity, app_rt)
    draws, differences, seconds = simulate(datasets, positions, bands)
    assert len(draws) == count * 2 * 3 and len(differences) == len(draws) * len(r6.PAIRS)
    summary, orth = summarize(draws, differences)
    combined = combined_table(summary, orth)
    settings = dict(seed=SEED, draws_per_size=count, workers=r6.WORKERS, estimated_seconds_for_1000=estimated,
                    elapsed_seconds=seconds)
    common.atomic_json(OUT / "pseudo_run_settings.json", settings)
    si_draft(combined, calibration_table)
    report(factors, calibration_table, combined, summary, orth, settings)
    print("SENSITIVITY-2 complete.", flush=True)


if __name__ == "__main__":
    main()
