# Manuscript use: Figures 3, 4 and 6; Tables S5, S6 and S9–S16.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.
"""Report the scheme B application ranking from saved results."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

import paths as common

common.single_thread_env()
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from intercolumn_retention import OUT as INTERCOLUMN, matched_sets
from rule_b_and_three_layers import OUT as SIMULATION, PAIR_FIELDS, SINGLE_FIELDS, csv_atomic

OUT = common.RESULTS / "mixture_sensitivity"
LAYERS = "ABC"


def md_table(frame, columns, labels=None):
    out = ["| " + " | ".join(labels or columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for values in frame[columns].itertuples(index=False, name=None):
        cells = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in values]
        out.append("| " + " | ".join(cells) + " |")
    return out


def saved_rankings(lines):
    pair = pd.read_csv(SIMULATION / "application_pairs_three_layers.csv")
    pair["组合"] = pair.Column_1 + " × " + pair.Column_2
    assert len(pair) == 21 and pair["组合"].is_unique
    rank_cols = [f"rank_scheme_B_{level}" for level in LAYERS]
    original = [f"rank_variant_a_{level}" for level in LAYERS]
    display = [f"rank_{level}_with_top5" for level in LAYERS]
    for level, rank, name in zip(LAYERS, rank_cols, display):
        pair[f"top5_{level}"] = pair[rank].le(5)
        pair[name] = [f"**{r}**" if r <= 5 else str(r) for r in pair[rank]]
    pair = pair.sort_values("rank_scheme_B_C")
    csv_atomic(pair.drop(columns=["组合", *display]), OUT / "application_pairs_three_layers.csv")
    labels = ["方案 B A", "方案 B B", "方案 B C", "变体 a A", "变体 a B", "变体 a C", "匹配 n", "面积合计"]
    lines.extend(["", "### 21 个可行组合的三层排名", "",
                  "A 为全 18 个化合物预测，B 为匹配预测，C 为匹配实测。粗体为相应层方案 B 前五。"
                  "面积为匹配集合的更正原始面积合计。原算法名次在相同的 21 个组合内计算。", "",
                  *md_table(pair, ["组合", *display, *original, "matched_n", "matched_area_sum"], ["组合", *labels])])
    for level in LAYERS:
        cols = [f"Integrated2D_B_{level}", *(f"{k}_{level}" for k in PAIR_FIELDS[:-1]), "PairPQS_B"]
        lines.extend(["", f"### {level} 层二维综合分与分项", "",
                      *md_table(pair, ["组合", *cols], ["组合", "Integrated2D_B", "TOSS", "平均 CSS",
                                                       "正交性", "冲突挽救", "二维覆盖", "PairPQS_B"])])
    selections = []
    for level in "CAB":
        top = pair.nsmallest(5, f"rank_scheme_B_{level}").assign(selection_layer=level)
        selections.append(top[["selection_layer", "Column_1", "Column_2", *rank_cols]])
        lines.extend(["", f"### {level} 层前五在三层的名次", "",
                      *md_table(top, ["组合", *display], ["组合", "A", "B", "C"])])
    csv_atomic(pd.concat(selections, ignore_index=True), OUT / "application_shortlist_cross_ranks.csv")

    single = pd.read_csv(SIMULATION / "application_single_three_layers.csv")
    assert len(single) == 7 and single.Column.is_unique
    csv_atomic(single, OUT / "application_single_three_layers.csv")
    lines.extend(["", "### 七柱的三层排名", "",
                  *md_table(single, ["Column", *rank_cols, *original, "matched_n", "matched_area_sum"], ["柱", *labels])])
    for level in LAYERS:
        cols = [*(f"{k}_{level}" for k in SINGLE_FIELDS), "PQS_B", f"ICRS_B_{level}"]
        lines.extend(["", f"### {level} 层单柱综合分与分项", "",
                      *md_table(single, ["Column", *cols], ["柱", "CSS", "加权两两分离", "保留覆盖",
                                                           "加权 RT 跨度分", "RT 熵分", "早出峰分", "PQS_B", "ICRS_B"])])
    lines.extend(["", "[二维三层表](results/detailed_outputs/mixture_sensitivity/application_pairs_three_layers.csv) · "
                  "[三个前五列表](results/detailed_outputs/mixture_sensitivity/application_shortlist_cross_ranks.csv) · "
                  "[单柱三层表](results/detailed_outputs/mixture_sensitivity/application_single_three_layers.csv)"])


def focal_pair(lines):
    area, predicted, measured = matched_sets()
    columns = ["C8CE", "FC8HL"]
    raw = pd.DataFrame({"compound_id": area.index, "Area": area.to_numpy()})
    display = raw.copy()
    for col in columns:
        actual = measured[col]
        raw[f"{col}_RT_pred"] = predicted[col].to_numpy()
        raw[f"{col}_RT_measured"] = actual.to_numpy()
        raw[f"{col}_status"] = np.where(actual.notna(), "measured", "not_detected")
        display[f"{col} 预测 RT"] = raw[f"{col}_RT_pred"].map(lambda value: f"{value:.4f}")
        display[f"{col} 实测 RT"] = raw[f"{col}_RT_measured"].map(
            lambda value: f"{value:.4f}" if pd.notna(value) else "not_detected")
    matched = measured[columns].dropna().index
    raw["in_matched_pair"] = raw.compound_id.isin(matched)
    previous = pd.read_csv(INTERCOLUMN / "pairwise_RT_spearman.csv").set_index(["Column_1", "Column_2"]).loc[tuple(columns)]
    rho_p = spearmanr(*predicted.loc[matched, columns].to_numpy().T).statistic
    rho_m = spearmanr(*measured.loc[matched, columns].to_numpy().T).statistic
    total_area = area.loc[matched].sum()
    comparison = dict(n=len(matched), matched_area_sum=total_area, rho_predicted=rho_p, rho_measured=rho_m)
    assert len(raw) == 18
    np.testing.assert_allclose(list(comparison.values()), previous[list(comparison)].to_numpy(dtype=float),
                               rtol=0, atol=1e-12)
    csv_atomic(raw, OUT / "c8ce_fc8hl_compound_rt.csv")
    csv_atomic(pd.DataFrame([{"Column_1": columns[0], "Column_2": columns[1], **comparison,
                              **{f"R5_{key}": value for key, value in previous.items()}}]),
               OUT / "c8ce_fc8hl_correlation.csv")
    lines.extend(["", "### C8CE × FC8HL 逐化合物对照", "",
                  f"共同实测 n={len(matched)}，面积合计 {total_area:.4f}。同一集合上，预测和实测柱间 "
                  f"Spearman ρ 分别为 {rho_p:.4f} 和 {rho_m:.4f}。与 INTERCOLUMN-2 的 n、面积和两项 ρ 逐项一致。"
                  f"INTERCOLUMN-2 的绝对 ρ 差为 {previous.delta_abs_rho:.4f}，实测绝对 ρ 档为 {previous.measured_abs_rho_band}。", "",
                  *md_table(display, list(display.columns), ["ID", "更正面积", "C8CE 预测 RT", "C8CE 实测 RT",
                                                             "FC8HL 预测 RT", "FC8HL 实测 RT"]), "",
                  "[逐化合物 RT](results/detailed_outputs/mixture_sensitivity/c8ce_fc8hl_compound_rt.csv) · "
                  "[与 INTERCOLUMN-2 逐项核对](results/detailed_outputs/mixture_sensitivity/c8ce_fc8hl_correlation.csv)"])


def main():
    OUT.mkdir(exist_ok=True)
    lines = ["## SENSITIVITY-1 实样未命中诊断（post hoc sensitivity）", "",
             "直接读取 SIMULATION-1 的分数与排名。SIMULATION-3 预设判定保持原值。"]
    saved_rankings(lines)
    focal_pair(lines)
    common.report_section("SENSITIVITY-1", "\n".join(lines))
    print("SENSITIVITY-1 complete.", flush=True)


if __name__ == "__main__":
    main()
