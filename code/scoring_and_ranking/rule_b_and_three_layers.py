# Manuscript use: Figures 3, 4 and 6; Tables S5, S6 and S9–S16.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.
"""Run the prespecified preparative scoring rule on the application sample."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

from itertools import combinations

import paths as common

common.single_thread_env()
import numpy as np
import pandas as pd

from peak_area_analysis import NEW, SINGLE, TWO, rec
from matched_retention_analysis import MATCHED, csv_atomic, COMPONENTS
from intercolumn_retention import matched_sets, subset_area

OUT = common.RESULTS / "simulated_mixtures"
COLUMNS = ("C18HCE", "C18HD", "C8CE", "NBA", "PHPCE", "HSCX", "FC8HL")
PAIRS = list(combinations(COLUMNS, 2))
SINGLE_FIELDS = ["CSS", "Weighted_pairwise_resolution_score", "Retention_coverage_score",
                 "Weighted_RT_span_score", "RT_entropy_score", "Early_retention_score"]
PAIR_FIELDS = ["TOSS", *COMPONENTS, "Spearman_r"]
LABELS = (common.ROOT / "models/peak_shape"
          / "column_label_and_severity_info.csv")
SHORTLIST = 5
PASS_LIMIT = 0.50


def quality_inputs():
    severity = pd.read_csv(LABELS).set_index("column_short", verify_integrity=True).loc[list(COLUMNS), "severity_factor"]
    assert severity.between(0.5, 2).all()
    pqs = 1 - (severity - 0.5) / 1.5
    pqs = pqs.rename("PQS_B").rename_axis("Column")
    pair = pd.DataFrame(PAIRS, columns=["Column_1", "Column_2"])
    quality = pair.apply(lambda col: col.map(pqs))
    pair["PairPQS_B"] = 0.5 * quality.mean(axis=1) + 0.5 * quality.min(axis=1)
    pair = pair.set_index(["Column_1", "Column_2"])["PairPQS_B"]
    return severity, pqs, pair


def write_quality_baseline():
    severity, pqs, pair = quality_inputs()
    csv_atomic(pd.concat([severity, pqs], axis=1).rename_axis("Column").reset_index(),
               OUT / "rule_B_column_quality.csv")
    csv_atomic(pair.reset_index(), OUT / "rule_B_pair_quality.csv")
    common.report_section("SIMULATION-0", "\n".join([
        "## SIMULATION-0 方案 B 预设规则", "",
        "制备推荐限于 3 µL 组七柱与 21 个组合。PQS_B = 1 − (C_c − 0.5)/1.5，C_c 取冻结的 severity_factor。"
        "ICRS_B 等权平均 CSS 与 PQS_B。PairPQS_B 等权平均两柱 PQS_B 的均值与最小值。"
        "Integrated2D_B 等权平均 TOSS 与 PairPQS_B，前五进入二维短名单。排名输入为数值分，"
        "未使用分类器概率、组内 min–max、等级或峰形标记。", "",
        "[七柱固定分](results/detailed_outputs/simulated_mixtures/rule_B_column_quality.csv) · [21 组固定分](results/detailed_outputs/simulated_mixtures/rule_B_pair_quality.csv)",
    ]))
    return pqs, pair


def application_tables(pqs, pair_quality):
    area, _, measured = matched_sets()
    outputs = []
    for keys, full_name, matched_name, components, quality, original_score, b_score in [
        (["Column"], SINGLE, "single_column_measured_vs_predicted.csv", SINGLE_FIELDS, pqs,
         "ICRS", "ICRS_B"),
        (["Column_1", "Column_2"], TWO, "two_dim_measured_vs_predicted.csv", PAIR_FIELDS, pair_quality,
         "Integrated_2D_score", "Integrated2D_B"),
    ]:
        full = pd.read_csv(NEW / full_name).set_index(keys, verify_integrity=True).reindex(quality.index)
        matched = pd.read_csv(MATCHED / matched_name).set_index(keys, verify_integrity=True).reindex(quality.index)
        table = quality.to_frame()
        for level, fields, suffix in [("A", full, ""), ("B", matched, "_predicted"), ("C", matched, "_measured")]:
            for field in components:
                table[f"{field}_{level}"] = fields[f"{field}{suffix}"]
            table[f"{b_score}_{level}"] = 0.5 * table[f"{components[0]}_{level}"] + 0.5 * quality
            table[f"rank_scheme_B_{level}"] = table[f"{b_score}_{level}"].rank(ascending=False, method="min").astype(int)
            original = fields[f"{original_score}{suffix}"]
            table[f"{original_score}_variant_a_{level}"] = original
            table[f"rank_variant_a_{level}"] = original.rank(ascending=False, method="min").astype(int)
        tuples = [(col,) for col in table.index] if len(keys) == 1 else table.index
        sizes = [subset_area(measured, area, cols) for cols in tuples]
        np.testing.assert_array_equal(matched.n, [n for n, _ in sizes])
        table["n_A"] = 18
        table["matched_n"] = [n for n, _ in sizes]
        table["matched_area_sum"] = [w for _, w in sizes]
        table = table.sort_values("rank_scheme_B_C", kind="stable").reset_index()
        filename = "application_single_three_layers.csv" if len(keys) == 1 else "application_pairs_three_layers.csv"
        csv_atomic(table, OUT / filename)
        outputs.append(table)
    return outputs


def rank_three_layers(pqs, pair_quality):
    single, pairs = application_tables(pqs, pair_quality)
    best = pairs.iloc[0]
    lines = ["## SIMULATION-1 方案 B 实样三层对照", "",
             "A 用全 18 个预测值。B、C 在逐柱或逐组合的同一可用实测集合中比较预测和实测。"
             "CSS 和 TOSS 分项取自 MATCHED 的 v4 正式计算。原算法变体 a 的名次也在同一可行集内计算。", "",
             f"C 层首选 **{best.Column_1} × {best.Column_2}**，n={best.matched_n}，"
             f"匹配面积合计 {best.matched_area_sum:.4f}，Integrated2D_B 为 {best.Integrated2D_B_C:.4f}。"
             f"A 层第 {best.rank_scheme_B_A}（{'进入' if best.rank_scheme_B_A <= SHORTLIST else '未进入'}前五），"
             f"B 层第 {best.rank_scheme_B_B}（{'进入' if best.rank_scheme_B_B <= SHORTLIST else '未进入'}前五）。", "",
             "| C 层单柱前二 | A 名次 | B 名次 | C 名次 | 匹配 n |",
             "|---|---:|---:|---:|---:|"]
    for row in single.head(2).itertuples():
        lines.append(f"| {row.Column} | {row.rank_scheme_B_A} | {row.rank_scheme_B_B} | "
                     f"{row.rank_scheme_B_C} | {row.matched_n} |")
    lines.extend(["", "[七柱三层表](results/detailed_outputs/simulated_mixtures/application_single_three_layers.csv) · "
                  "[21 组三层表](results/detailed_outputs/simulated_mixtures/application_pairs_three_layers.csv)"])
    common.report_section("SIMULATION-1", "\n".join(lines))


def application():
    OUT.mkdir(exist_ok=True)
    pqs, pair = write_quality_baseline()
    rank_three_layers(pqs, pair)
    print("SIMULATION-0 and SIMULATION-1 complete.", flush=True)


if __name__ == "__main__":
    application()
