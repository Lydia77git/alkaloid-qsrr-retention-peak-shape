# Manuscript use: Figures 3, 4 and 6; Tables S5, S6 and S9–S16.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.
"""Supplement the existing v4 rankings and v1 SHAP direction checks."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)



import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import shap_dependence
import application_errors as application
from paths import report_section

COLUMNS = ("C18HCE", "FC8HL", "SILICA")
PAIRS = (("C18HCE", "FC8HL"), ("C18HCE", "SILICA"))
KEYS = ["Column_1", "Column_2"]
FIELDS = ["TOSS", "Mean_CSS", "Orthogonality_score", "Conflict_rescue_score",
          "Coverage_2D_score", "pair_peak_quality_score", "Integrated_2D_score"]


def markdown_rows(frame, include_rank=False, include_input=False):
    score_headers = "TOSS | 平均 CSS | 正交性 | 冲突挽救 | 二维覆盖 | Pair PQS | Integrated2D"
    headers = (["输入"] if include_input else []) + (["名次"] if include_rank else [])
    headers += ["组合", "n", *score_headers.split(" | ")]
    yield "| " + " | ".join(headers) + " |"
    yield "| " + " | ".join(["---"]*len(headers)) + " |"
    for row in frame.to_dict("records"):
        info = [row["input"]] if include_input else []
        if include_rank:
            info.append(str(row["rank"]))
        info.extend([f'{row["Column_1"]} × {row["Column_2"]}', str(row["n"])])
        info.extend(f"{row[f]:.4f}" for f in FIELDS)
        yield "| " + " | ".join(info) + " |"


def v4_diagnostics():
    out, rec, root = application.OUT, application.rec, application.ROOT
    previous = pd.read_csv(root / "results/detailed_outputs/matched_retention/two_dim_measured_vs_predicted.csv")
    assert len(previous) == 45
    top_tables = []
    for kind in ("predicted", "measured"):
        suffix = f"_{kind}"
        select = KEYS + ["n"] + [f+suffix for f in ["rank", *FIELDS]]
        top = previous.sort_values("rank"+suffix).head(10)[select]
        top = top.rename(columns={c:c.removesuffix(suffix) for c in select})
        top.insert(0, "input", kind)
        top_tables.append(top)
    rec.save_csv(pd.concat(top_tables, ignore_index=True), out / "two_dim_top10_components.csv")

    sample, id_col, pred, measured = application.read_inputs()
    area = rec.find_area_col(sample, "Area")
    weights = rec.compute_area_weights(sample, area, alpha=rec.AREA_WEIGHT_ALPHA)
    model_out = root / "results/detailed_outputs/retention_validation"
    metrics = rec.load_model_metrics(model_out / "all_columns_model_metrics.csv")
    shape = rec.load_shape_column_risk(root / "data/real_sample_column_structure_risk_ranking.csv")
    _, full = application.rankings(sample, id_col, pred, area, weights, metrics, shape, pair_match=False)
    pair_full = full.set_index(KEYS).loc[[PAIRS[1]]].reset_index()
    rec.save_csv(pair_full[KEYS + ["n", "rank", *FIELDS]], out / "c18hce_silica_full18.csv")

    correlation = spearmanr(previous["Integrated_2D_score_measured"], previous["n"])
    size_result = pd.DataFrame([dict(n_systems=len(previous), min_n=int(previous.n.min()),
        max_n=int(previous.n.max()), Spearman_rho=correlation.statistic)])
    rec.save_csv(size_result, out / "two_dim_measured_score_vs_n.csv")

    shared = measured[list(COLUMNS)].dropna().index
    subset = sample.loc[shared]
    ids = subset[id_col].astype(str).tolist()
    compare = []
    for kind, matrix in (("predicted", pred), ("measured", measured)):
        _, pair_values = application.rankings(subset, id_col, matrix.loc[shared, list(COLUMNS)], area,
                                              weights.loc[shared], metrics, shape, pair_match=False)
        selected = pair_values.set_index(KEYS).loc[list(PAIRS)].reset_index()
        selected = selected[KEYS + ["n", *FIELDS]]
        selected.insert(0, "input", kind)
        selected["compound_ids"] = " ".join(ids)
        compare.append(selected)
    triple = pd.concat(compare, ignore_index=True)
    rec.save_csv(triple, out / "two_dim_common_three_columns.csv")

    lines = ["## MATCHED_APPLICATION 补充二维诊断", "",
             "以下沿用制备模式的 v4 原函数、原 18 个化合物的峰面积权重及固定峰形输入。前 10 名按各套输入的综合指数选取，n 为该组合两柱均有实测值的化合物数。"]
    for name, frame in zip(("预测 RT", "实测 RT"), top_tables):
        lines += ["", f"### {name}综合排名前 10", "", *markdown_rows(frame, include_rank=True)]
    lines += ["", "### 全 18 个原预测值对照", "",
              *markdown_rows(pair_full, include_rank=True), "",
              f"45 个组合中，实测综合指数与样本数的 Spearman ρ 为 {correlation.statistic:.6f}。样本数范围为 {int(previous.n.min())}–{int(previous.n.max())}。组合之间共享色谱柱和化合物，ρ 用于描述这 45 个组合的关联。",
              "", "### 三柱统一实测集合", "",
              f"共同集合含 {len(ids)} 个化合物（{'、'.join(ids)}）。两组合、两套输入均使用该集合。列内 CSS 在共同集合上重算，再交给 v4 的原 TOSS 与综合评分函数。",
              "", *markdown_rows(triple, include_input=True), "",
              "[前十明细](results/detailed_outputs/real_sample_errors/two_dim_top10_components.csv) · [全 18 对照](results/detailed_outputs/real_sample_errors/c18hce_silica_full18.csv) · [样本数相关](results/detailed_outputs/real_sample_errors/two_dim_measured_score_vs_n.csv) · [三柱统一集合](results/detailed_outputs/real_sample_errors/two_dim_common_three_columns.csv)"]
    report_section("MATCHED_APPLICATION-extra", "\n".join(lines))
    print(size_result.to_string(index=False))
    print(triple.to_string(index=False))
    print(pair_full[KEYS+["n","rank",*FIELDS]].to_string(index=False))


def sign(value):
    if not np.isfinite(value):
        return "undefined"
    return {1:"positive", -1:"negative", 0:"zero"}[int(np.sign(value))]


def shap_directions():
    source, _ = shap_dependence.historical()
    out = shap_dependence.OUT
    assert shap_dependence.load_json(out / "reproduction_status.json")["passed"]
    former = pd.read_csv(out / "descriptor_direction.csv").set_index(["column","descriptor"])
    rows = []
    for column in shap_dependence.COLS:
        with np.load(out / "checkpoints" / f"{column}.npz") as d:
            for i, feature in enumerate(d["feature"].tolist()):
                original = source["shap_direction"][f"RT {column}"][feature]
                descriptor, contribution = d["standardized"][:,i], d["shap"][:,i]
                constant = np.ptp(descriptor) == 0 or np.ptp(contribution) == 0
                rho = np.nan if constant else spearmanr(descriptor, contribution).statistic
                pearson_sign, spearman_sign = sign(original), sign(rho)
                top5 = (column, feature) in former.index
                if top5:
                    np.testing.assert_allclose(rho, former.loc[(column,feature),"spearman_rho"])
                comparable = "undefined" not in {pearson_sign, spearman_sign}
                rows.append(dict(column=column, descriptor=feature, n=len(d["compound_id"]), top5=top5,
                                 Pearson_r_JSON=original, Spearman_rho=rho, Pearson_sign=pearson_sign,
                                 Spearman_sign=spearman_sign,
                                 sign_status=("same" if pearson_sign == spearman_sign else "different")
                                             if comparable else "undefined"))
    audit = pd.DataFrame(rows)
    differences = audit[audit.sign_status == "different"]
    audit.to_csv(out / "pearson_spearman_sign_audit.csv", index=False, encoding="utf-8-sig")
    differences.to_csv(out / "pearson_spearman_sign_differences.csv", index=False, encoding="utf-8-sig")
    lines = ["## INTERPRETATION Pearson 与 Spearman 方向核对", "",
             "逐柱对原 v1 入选的全部 15 个描述符核对符号，共 150 个柱–描述符记录。Pearson r 直接取自历史 JSON。Spearman ρ 由已通过复现的逐样本标准化描述符和 SHAP 值计算。系数为零时记录为零，未定义的相关系数单独标记。",
             "", "| 范围 | 同号 | 异号 | 未定义 |", "|---|---:|---:|---:|"]
    for label, frame in [("全部",audit),("原前五",audit[audit.top5])]:
        counts=frame.sign_status.value_counts()
        lines.append(f"| {label} | {counts.get('same',0)} | {counts.get('different',0)} | {counts.get('undefined',0)} |")
    lines.extend(["", "| 柱 | 描述符 | Pearson r | Spearman ρ | 前五 |", "|---|---|---:|---:|---|"])
    for r in differences.itertuples():
        lines.append(f"| {r.column} | {r.descriptor} | {r.Pearson_r_JSON:.6f} | {r.Spearman_rho:.6f} | {'是' if r.top5 else '否'} |")
    for r in audit[audit.sign_status == "undefined"].itertuples():
        lines.extend(["", f"{r.column} 的 {r.descriptor} 因相关系数未定义，单独保留在核对表中。"])
    lines.extend(["", "[全部符号核对](results/detailed_outputs/shap/pearson_spearman_sign_audit.csv) · [异号清单](results/detailed_outputs/shap/pearson_spearman_sign_differences.csv)"])
    report_section("INTERPRETATION-signs", "\n".join(lines))
    print(audit.groupby(["top5","sign_status"]).size().to_string())
    print(differences.to_string(index=False))


if __name__ == "__main__":
    v4_diagnostics()
    shap_directions()

