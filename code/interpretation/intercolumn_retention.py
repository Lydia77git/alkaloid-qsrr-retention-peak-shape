# Manuscript use: Figure 5; Figures S7 and S8.
# Inputs: frozen descriptor, SHAP or cross-column RT data. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: 42 where fitting is used. Typical runtime: seconds to minutes by column.
"""Audit the new area-v2 recommendations against matched measurements."""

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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from peak_area_analysis import COLS, validate
from matched_retention_analysis import DETAIL, MATCHED, csv_atomic

OUT = common.RESULTS / "intercolumn_retention"
SINGLE_FIELDS = ["CSS", "Weighted_pairwise_resolution_score", "Retention_coverage_score",
                 "Early_retention_score", "peak_quality_score", "ICRS"]
KEYS = {"single": ["Column"], "two_dim": ["Column_1", "Column_2"]}
BINS = [0, 0.4, 0.7, np.inf]
BANDS = ["<0.4", "0.4–<0.7", "≥0.7"]


def matched_sets():
    identities, matrix, rt = validate()
    measured = matrix.pivot(index="compound_id", columns="column", values="RT_measured").loc[identities.index, COLS]
    predicted = rt.loc[identities.index, [f"RT {col}_pred" for col in COLS]].set_axis(COLS, axis=1)
    return identities.Area.astype(float), predicted, measured


def subset_area(measured, area, columns):
    include = measured[list(columns)].notna().all(axis=1)
    return int(include.sum()), float(area[include].sum())


def focal_pair_retention(measured, area):
    layers = pd.read_csv(MATCHED / "three_level_comparison.csv")
    lines = ["## INTERCOLUMN-1 新首选系统的三层对照", "",
             "沿用变体 a 和更正面积。A 为全 18 个化合物预测，B 为匹配集合预测，C 为同一集合实测。"
             "面积合计为匹配化合物的原始更正面积之和。"]
    settings = [
        ("single", 5, "single_column_measured_vs_predicted.csv", SINGLE_FIELDS),
        ("two_dim", 10, "two_dim_measured_vs_predicted.csv", DETAIL),
    ]
    for scope, count, source, components in settings:
        keys = KEYS[scope]
        subset = layers[layers.scope.eq(scope)][keys + ["n_A", "rank_A", "score_A", "n_B", "rank_B", "score_B",
                                                       "n_C", "rank_C", "score_C"]].copy()
        sizes = [subset_area(measured, area, cols) for cols in subset[keys].itertuples(index=False, name=None)]
        np.testing.assert_array_equal(subset.n_B, [n for n, _ in sizes])
        assert subset.n_B.equals(subset.n_C)
        subset["matched_area_sum"] = [weight for _, weight in sizes]
        top_a = subset.nsmallest(count, "rank_A")
        if scope == "single":
            assert top_a.Column.tolist() == ["NBA", "C18HCE", "C8CE", "SILICA", "FC8HL"]
        csv_atomic(top_a, OUT / f"{scope}_top_A_three_layers.csv")

        matched = pd.read_csv(MATCHED / source).merge(subset[keys + ["matched_area_sum"]], on=keys, validate="one_to_one")
        top_tables = []
        for level, kind in [("B", "predicted"), ("C", "measured")]:
            fields = keys + ["n", "matched_area_sum", *(f"{f}_{kind}" for f in ["rank", *components])]
            top = matched.nsmallest(count, f"rank_{kind}")[fields].copy()
            top.columns = [f.removesuffix(f"_{kind}") for f in fields]
            top.insert(0, "layer", level)
            top_tables.append(top)
        csv_atomic(pd.concat(top_tables, ignore_index=True), OUT / f"{scope}_top_B_C_components.csv")
        lines.extend(["", f"### {'单柱' if scope == 'single' else '二维'} A 层前 {count}", "",
                      "| 系统 | A 名次 | B 名次 | C 名次 | 匹配 n | 面积合计 |",
                      "|---|---:|---:|---:|---:|---:|"])
        for _, row in top_a.iterrows():
            label = " × ".join(row[keys])
            lines.append(f"| {label} | {row.rank_A} | {row.rank_B} | {row.rank_C} | {row.n_B} | {row.matched_area_sum:.4f} |")
        lines.extend(["", f"[A 层前 {count} 三层明细](results/detailed_outputs/intercolumn_retention/{scope}_top_A_three_layers.csv) · "
                      f"[B、C 各自前 {count} 与分项](results/detailed_outputs/intercolumn_retention/{scope}_top_B_C_components.csv)"])
    common.report_section("INTERCOLUMN-1", "\n".join(lines))


def pairwise_retention_correlations(area, predicted, measured):
    rows = []
    for ca, cb in combinations(COLS, 2):
        columns = [ca, cb]
        actual = measured[columns].dropna()
        n = len(actual)
        rho_pred = rho_meas = np.nan
        if n >= 6:
            pred = predicted.loc[actual.index, columns]
            rho_pred = spearmanr(pred[ca], pred[cb]).statistic
            rho_meas = spearmanr(actual[ca], actual[cb]).statistic
        rows.append(dict(Column_1=ca, Column_2=cb, n=n, matched_area_sum=area.loc[actual.index].sum(),
                         rho_predicted=rho_pred, rho_measured=rho_meas))
    pairs = pd.DataFrame(rows)
    pairs["eligible_n_ge_6"] = pairs.n.ge(6)
    pairs["delta_abs_rho"] = pairs.rho_predicted.abs() - pairs.rho_measured.abs()
    pairs["measured_abs_rho_band"] = pd.cut(pairs.rho_measured.abs(), BINS, labels=BANDS, right=False)
    eligible = pairs[pairs.eligible_n_ge_6]
    assert len(pairs) == 45 and eligible.delta_abs_rho.notna().all()
    bands = eligible.groupby("measured_abs_rho_band", observed=False).delta_abs_rho.agg(
        n_pairs="size", median_delta_abs_rho="median").reset_index()
    csv_atomic(pairs, OUT / "pairwise_RT_spearman.csv")
    csv_atomic(bands, OUT / "pairwise_RT_spearman_bands.csv")

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.75}):
        fig, ax = plt.subplots(figsize=(4.5, 4.4), layout="constrained")
        ax.plot([-1, 1], [-1, 1], color="#73777d", linestyle="--", linewidth=0.8, zorder=1)
        ax.scatter(eligible.rho_measured, eligible.rho_predicted, s=27, c="#26768a",
                   alpha=0.82, linewidth=0.35, edgecolors="white", zorder=2)
        ax.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05), aspect="equal",
               xlabel=r"Measured RT Spearman $\rho$", ylabel=r"Predicted RT Spearman $\rho$")
        ax.set_xticks(np.linspace(-1, 1, 5))
        ax.set_yticks(np.linspace(-1, 1, 5))
        fig.savefig(OUT / "pairwise_RT_spearman.png", dpi=300)
        plt.close(fig)

    lower = int(eligible.delta_abs_rho.lt(0).sum())
    lines = ["## INTERCOLUMN-2 全部组合的柱间相关", "",
             f"45 个组合中有 {len(eligible)} 个达到 n≥6，其中 {lower} 个的 |ρ预测| 小于 |ρ实测|。"
             "两个相关都在两柱均有实测的同一化合物集合上计算。图中每点对应一个组合，虚线为相等线。",
             "", "| 实测 |ρ| 档 | 组合数 | |ρ预测| − |ρ实测| 中位数 |".replace("| 实测 |ρ| 档 |", "| 实测绝对 ρ 档 |").replace(
                 "| |ρ预测| − |ρ实测| 中位数 |", "| 预测与实测绝对 ρ 之差中位数 |"),
             "|---|---:|---:|"]
    lines.extend(f"| {bound} | {n} | {value:.4f} |" if n else f"| {bound} | 0 | — |"
                 for bound, n, value in bands.itertuples(index=False, name=None))
    lines.extend(["", "[全部组合](results/detailed_outputs/intercolumn_retention/pairwise_RT_spearman.csv) · "
                  "[分档汇总](results/detailed_outputs/intercolumn_retention/pairwise_RT_spearman_bands.csv) · [散点图](results/detailed_outputs/intercolumn_retention/pairwise_RT_spearman.png)"])
    common.report_section("INTERCOLUMN-2", "\n".join(lines))
    return eligible.set_index(["Column_1", "Column_2"])


def leading_system_components(area, predicted, measured, correlations):
    columns = ["C8CE", "NBA"]
    table = pd.DataFrame({"compound_id": area.index, "Area": area.to_numpy()})
    for col in columns:
        table[f"{col}_RT_pred"] = predicted[col].to_numpy()
        actual = measured[col]
        table[f"{col}_RT_measured"] = actual.to_numpy()
        table[f"{col}_status"] = np.where(actual.notna(), "measured", "not_detected")
    table["in_matched_pair"] = measured[columns].notna().all(axis=1).to_numpy()
    csv_atomic(table, OUT / "c8ce_nba_compound_rt.csv")
    pair = correlations.loc[tuple(columns)]
    assert len(table) == 18 and int(table.in_matched_pair.sum()) == pair.n
    common.report_section("INTERCOLUMN-3", "\n".join([
        "## INTERCOLUMN-3 C8CE × NBA 逐化合物对照", "",
        f"两柱均有实测的集合含 {pair.n:.0f} 个化合物，面积合计 {pair.matched_area_sum:.4f}。"
        f"柱间 Spearman ρ 在预测和实测输入下分别为 {pair.rho_predicted:.4f} 和 {pair.rho_measured:.4f}。",
        "", "[18 个化合物逐柱 RT、状态和面积](results/detailed_outputs/intercolumn_retention/c8ce_nba_compound_rt.csv)",
    ]))


def main():
    OUT.mkdir(exist_ok=True)
    area, predicted, measured = matched_sets()
    focal_pair_retention(measured, area)
    correlations = pairwise_retention_correlations(area, predicted, measured)
    leading_system_components(area, predicted, measured, correlations)
    print("INTERCOLUMN complete.", flush=True)


if __name__ == "__main__":
    main()
