# Manuscript use: Figure 3; Tables S4, S5 and S10.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.
"""Audit the original Q70 severity and PQS inputs without reranking any system."""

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
import peak_shape_nested_cv as t6

OUT = common.RESULTS/"peak_shape_inputs"


def main():
    cfg,raw,archived,_,_=t6.inputs()
    shape=t6.shape
    report=shape.calculate_column_severity(raw,shape.get_tf_cols(raw),cfg)
    report=report.set_index("column_short",verify_integrity=True).reindex(common.COLS)
    fields=["median_tf","q75_tf","q90_tf","group_median_tf","group_q75_tf","group_q90_tf",
            "severity_factor_raw","severity_factor"]
    np.testing.assert_allclose(report[fields],archived.loc[list(common.COLS),fields],rtol=0,atol=1e-12)
    for stat in ("median","q75","q90"):
        report[f"{stat}_ratio"]=report[f"{stat}_tf"]/report[f"group_{stat}_tf"]
    report["median_weight"]=cfg.severity_w_median
    report["q75_weight"]=cfg.severity_w_q75
    report["q90_weight"]=cfg.severity_w_q90
    report["clip_min"]=cfg.severity_clip_min
    report["clip_max"]=cfg.severity_clip_max
    columns=["comparison_group","n_tf","median_tf","q75_tf","q90_tf","group_median_tf","group_q75_tf",
             "group_q90_tf","median_ratio","q75_ratio","q90_ratio","median_weight","q75_weight",
             "q90_weight","severity_factor_raw","severity_factor","clip_min","clip_max"]
    OUT.mkdir(parents=True,exist_ok=True)
    report[columns].to_csv(OUT/"severity_factors.csv",encoding="utf-8-sig")
    ranking=pd.read_csv(common.ROOT/"data/real_sample_column_structure_risk_ranking.csv").set_index("column_short")
    risk=ranking.loc[:,["weighted_mean_p_rel_selected_raw","severity_factor",
                                       "weighted_mean_structure_risk","selected_reliability_weight"]]
    np.testing.assert_allclose(risk.severity_factor,report.severity_factor.reindex(risk.index),rtol=0,atol=1e-12)
    np.testing.assert_allclose(risk.weighted_mean_structure_risk,
                               risk.severity_factor*risk.weighted_mean_p_rel_selected_raw,rtol=0,atol=1e-12)
    risk.to_csv(OUT/"pqs_upstream_inputs.csv",encoding="utf-8-sig")
    lines=["## CLASSIFIER_INPUTS 峰形分项核对（内部）","",
           "C_c 由原峰形代码计算。组参考值从同一注射体积组所有非缺失 Tf 合并求分位数。每柱相对组中位数、Q75、Q90 的比值分别加权 0.20、0.30、0.50，最后截断至 [0.50, 2.00]。",
           "", "| 柱 | 组 | 柱 median / Q75 / Q90 | 组 median / Q75 / Q90 | 对应三个比值 | 截断前 C_c | 截断后 C_c |",
           "|---|---|---|---|---|---:|---:|"]
    for col,row in report.iterrows():
        values=[" / ".join(f"{row[f'{prefix}{part}_tf']:.6f}" for part in ("median","q75","q90"))
                for prefix in ("","group_")]
        ratios=" / ".join(f"{row[f'{part}_ratio']:.6f}" for part in ("median","q75","q90"))
        lines.append(f"| {col} | {row.comparison_group} | {values[0]} | {values[1]} | {ratios} | "
                     f"{row.severity_factor_raw:.9f} | {row.severity_factor:.9f} |")
    lines.extend(["","C18HCE、FC8HL、HSCX 共用 non_HILIC 组的参考 Tf（1.201982、1.597182、2.077867）。三柱各自的分位数接近，各比值的加权和都约为 0.704，且均落在截断区间内。",
                  "", "加权高拖尾概率来自已拟合分类管道的 predict_proba 正类列，并限制在 [0,1] 后按峰面积加权。该流程未做额外概率校准。峰形预测先计算逐化合物风险 p_rel×C_c，再按峰面积汇总。已逐柱验证汇总风险等于 weighted_mean_p_rel_selected_raw×C_c。",
                  "", "v4 的 load_shape_column_risk 对加权风险在每个注射体积组内做 min–max 归一化，以 1−归一化风险得到 PQS。OOF 的 selected_reliability_weight 被读入，并以 shape_model_reliability_weight 字段随单柱输出保留。它在 v4 中用于结果注释。PQS、ICRS、Integrated2D、峰形 flag 和等级计算均没有可靠性权重项。",
                  "", "代码位置为 tf_shape_model_final_column_specific.py 的 calculate_column_severity、calculate_reliability_weight 和 predict_with_artifact，以及 qsrr_column_recommendation_v4.py 的 load_shape_column_risk、integrate_single_with_shape 和 integrate_2d_with_shape。",
                  "", "[C_c 明细](results/detailed_outputs/peak_shape_inputs/severity_factors.csv) · [PQS 上游数值](results/detailed_outputs/peak_shape_inputs/pqs_upstream_inputs.csv)"])
    common.report_section("CLASSIFIER_INPUTS-1-2","\n".join(lines))
    print(report.loc[["C18HCE","FC8HL","HSCX"],["median_ratio","q75_ratio","q90_ratio","severity_factor"]].to_string())


if __name__=="__main__":
    main()
