# Manuscript use: Figures 3, 4 and 6; Tables S5, S6 and S9–S16.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.
"""Compare matched measured/predicted RT and measured tailing using peak areas."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

import shutil
import stat

from peak_area_analysis import (
    COLS, RESULTS, ROOT, R2, COMPOUND_RISK, csv_atomic, common, application_peak_risk,
    alternative_peak_quality, rec, t4, t6, validate,
)
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

MATCHED,INTERCOLUMN=RESULTS/"matched_retention",RESULTS/"observed_tailing"
PAIRS=[("C18HCE","FC8HL"),("C18HCE","SILICA"),("SILICA","FC8HL"),("C18HCE","HSCX")]
COMPONENTS={
    "Mean_CSS":rec.TOSS_MEAN_CSS_WEIGHT,
    "Orthogonality_score":rec.TOSS_ORTHOGONALITY_WEIGHT,
    "Conflict_rescue_score":rec.TOSS_CONFLICT_RESCUE_WEIGHT,
    "Coverage_2D_score":rec.TOSS_COVERAGE_2D_WEIGHT,
}
DETAIL=[*COMPONENTS,"TOSS","pair_peak_quality_score","Integrated_2D_score"]


def matching_ranks(sample,id_col,area_col,pred,weights,metrics,shape,measured):
    return (
        t4.rankings(sample,id_col,pred.where(measured.notna()),area_col,weights,metrics,shape,pair_match=True),
        t4.rankings(sample,id_col,measured,area_col,weights,metrics,shape,pair_match=True)
    )


def paired_table(pred,measured,keys):
    table=pred.merge(measured,on=keys,suffixes=("_predicted","_measured"),validate="one_to_one")
    assert table.n_predicted.equals(table.n_measured)
    return table.rename(columns={"n_predicted":"n"}).drop(columns="n_measured")


def matched_rt_rankings(inputs,shape,primary,matrix):
    MATCHED.mkdir(exist_ok=True)
    sample,id_col,area_col,pred,weights,metrics=inputs
    ids=sample[id_col]
    measured=matrix.pivot(index="compound_id",columns="column",values="RT_measured").loc[ids,COLS]
    measured.index=sample.index
    a,b=matching_ranks(*inputs,shape,measured)
    tables=[]
    agrees=[]
    layers=[]
    for i,(keys,score,metric,filename) in enumerate(zip(t4.KEYS,t4.SCORES,("CSS","TOSS"),
        ("single_column_measured_vs_predicted.csv","two_dim_measured_vs_predicted.csv"))):
        current=paired_table(a[i],b[i],keys).sort_values("rank_predicted")
        csv_atomic(current,MATCHED/filename)
        tables.append(current)
        scope="single" if i==0 else "two_dim"
        for rank,label in [("rank",score),(f"rank_{metric}",metric)]:
            x,y=current[f"{rank}_predicted"],current[f"{rank}_measured"]
            agrees.append(dict(scope=scope,index=label,n_systems=len(current),
                               Spearman_rho=spearmanr(x,y).statistic,Kendall_tau_b=kendalltau(x,y).statistic,
                               top3_overlap=int(((x<=3)&(y<=3)).sum())))
        full=primary[i][keys+["n","rank",score]].rename(columns={"n":"n_A","rank":"rank_A",score:"score_A"})
        bb=a[i][keys+["n","rank",score]].rename(columns={"n":"n_B","rank":"rank_B",score:"score_B"})
        cc=b[i][keys+["n","rank",score]].rename(columns={"n":"n_C","rank":"rank_C",score:"score_C"})
        layer=full.merge(bb,on=keys,validate="one_to_one").merge(cc,on=keys,validate="one_to_one")
        layer.insert(0,"scope",scope)
        layers.append(layer)
    overlap=pd.DataFrame(agrees)
    csv_atomic(overlap,MATCHED/"rank_agreement.csv")
    csv_atomic(pd.concat(layers,ignore_index=True),MATCHED/"three_level_comparison.csv")
    summary=pd.concat(layers,ignore_index=True)
    top=[]
    for kind in ("predicted","measured"):
        suffix=f"_{kind}"
        columns=["Column_1","Column_2","n",*(f"{field}{suffix}" for field in ["rank",*DETAIL])]
        rows=tables[1].nsmallest(10,f"rank{suffix}")[columns].copy()
        rows.columns=[column.removesuffix(suffix) for column in columns]
        rows.insert(0,"input",kind)
        top.append(rows)
    csv_atomic(pd.concat(top,ignore_index=True),MATCHED/"two_dim_top10_components.csv")
    size_correlation=spearmanr(tables[1].Integrated_2D_score_measured,tables[1].n).statistic
    csv_atomic(pd.DataFrame([dict(n_systems=len(tables[1]),min_n=tables[1].n.min(),max_n=tables[1].n.max(),
                                  Spearman_rho=size_correlation)]),MATCHED/"two_dim_measured_score_vs_n.csv")
    full_focal=primary[1].set_index(["Column_1","Column_2"]).loc[[PAIRS[1]]].reset_index()
    csv_atomic(full_focal[["Column_1","Column_2","n","rank",*DETAIL]],MATCHED/"c18hce_silica_full18_manuscript_scope.csv")

    columns=["C18HCE","FC8HL","SILICA"]
    common_idx=measured[columns].dropna().index
    matched=[]
    for mode, frame in [("predicted",pred),("measured",measured)]:
        _,table=t4.rankings(sample.loc[common_idx],id_col,frame.loc[common_idx,columns],area_col,
                            weights.loc[common_idx],metrics,shape,pair_match=False)
        table=table.set_index(["Column_1","Column_2"]).loc[PAIRS[:2]].reset_index()
        table=table[["Column_1","Column_2","n",*DETAIL]]
        table.insert(0,"input",mode)
        table["compound_ids"]=" ".join(ids.loc[common_idx])
        matched.append(table)
    triple=pd.concat(matched,ignore_index=True)
    csv_atomic(triple,MATCHED/"two_dim_common_three_columns.csv")
    details=tables[1].set_index(["Column_1","Column_2"]).loc[PAIRS].reset_index()
    fields=["Column_1","Column_2","n",*[f"{field}_{kind}" for field in DETAIL for kind in ("predicted","measured")]]
    details=details[fields].copy()
    for m,weight in COMPONENTS.items():
        details[f"delta_TOSS_from_{m}"]=weight*(details[f"{m}_measured"]-details[f"{m}_predicted"])
    details["TOSS_measured_minus_predicted"]=details.TOSS_measured-details.TOSS_predicted
    np.testing.assert_allclose(details.filter(like="delta_TOSS_from_").sum(axis=1),details.TOSS_measured_minus_predicted,atol=1e-12)
    csv_atomic(details,MATCHED/"specified_pairs_components.csv")

    first=["C18HCE","FC8HL"]
    focal=pd.DataFrame({"compound_id":ids,"Area":sample[area_col]})
    for col in first:
        focal[f"{col}_RT_pred"]=pred[col]
        focal[f"{col}_RT_measured"]=measured[col]
        focal[f"{col}_status"]=np.where(measured[col].notna(),"measured","not_detected")
    keep=measured[first].notna().all(axis=1)
    focal["in_matched_pair"]=keep
    csv_atomic(focal,MATCHED/"c18hce_fc8hl_compound_rt.csv")
    stats=[dict(comparison=f"{col}: predicted vs measured",n=int(keep.sum()),area_sum=focal.loc[keep,"Area"].sum(),
                Spearman_rho=spearmanr(pred.loc[keep,col],measured.loc[keep,col]).statistic) for col in first]
    for name, frame in (("predicted",pred),("measured",measured)):
        stats.append(dict(comparison=f"C18HCE vs FC8HL: {name}",n=int(keep.sum()),area_sum=focal.loc[keep,"Area"].sum(),
                          Spearman_rho=spearmanr(frame.loc[keep,first[0]],frame.loc[keep,first[1]]).statistic))
    csv_atomic(pd.DataFrame(stats),MATCHED/"c18hce_fc8hl_rt_correlation.csv")

    lines=["## matched_retention 实测 RT 的匹配比较","",
           "采用 measured_matrix.csv 中 status=measured 的值。经逐单元格核对，127 个实测及 53 个未检出和保留时间参考表完全一致。"
           "共流出峰按共同峰 RT 记入实测。各柱范围为 7–17 个实测，逐组合比较使用两柱均有实测的同一集合。",
           "同一柱或组合的预测、实测评分使用相同的峰面积和同一套 application_peak_shape 峰形分。"
           "A 为全部 18 个原预测值的手稿口径，单独提供。B、C 分别为匹配集合预测与实测。",
           "","| 指定系统 | A 名次 | B 名次 | C 名次 | 匹配 n |","|---|---:|---:|---:|---:|"]
    for col in first:
        row=summary[(summary.scope=="single")&(summary.Column==col)].iloc[0]
        lines.append(f"| {col} | {row.rank_A:.0f} | {row.rank_B:.0f} | {row.rank_C:.0f} | {row.n_B:.0f} |")
    for x,y in PAIRS:
        row=summary[(summary.Column_1==x)&(summary.Column_2==y)].iloc[0]
        lines.append(f"| {x} × {y} | {row.rank_A:.0f} | {row.rank_B:.0f} | {row.rank_C:.0f} | {row.n_B:.0f} |")
    lines.extend(["","| 排名 | Spearman ρ | Kendall τ-b | 前三重合 |","|---|---:|---:|---:|"])
    for row in overlap.itertuples():
        lines.append(f"| {row.index} | {row.Spearman_rho:.4f} | {row.Kendall_tau_b:.4f} | {row.top3_overlap} |")
    lines.extend(["",f"C18HCE × FC8HL 两柱各有实测的共同化合物为 {stats[0]['n']} 个，面积合计 {stats[0]['area_sum']:.4f}。"
                  f"预测与实测的逐柱 Spearman ρ 分别为 {stats[0]['Spearman_rho']:.4f} 和 {stats[1]['Spearman_rho']:.4f}。"
                  f"两柱之间的 RT Spearman ρ 在预测和实测输入下分别为 {stats[2]['Spearman_rho']:.4f} 和 {stats[3]['Spearman_rho']:.4f}。",
                  "", f"45 个组合中，实测二维综合分与匹配化合物数的 Spearman ρ 为 {size_correlation:.4f}。",
                  "", "四组指定二维组合的分项贡献以实测减预测的差乘原 TOSS 权重计算，四项之和已逐组合核对。",
                  "", "[匹配二维前十](results/detailed_outputs/matched_retention/two_dim_top10_components.csv) · "
                  "[综合分与样本数](results/detailed_outputs/matched_retention/two_dim_measured_score_vs_n.csv) · "
                  "[C18HCE × SILICA 全 18 手稿口径](results/detailed_outputs/matched_retention/c18hce_silica_full18_manuscript_scope.csv)",
                  "[指定组合分项与贡献](results/detailed_outputs/matched_retention/specified_pairs_components.csv) · [逐化合物 RT](results/detailed_outputs/matched_retention/c18hce_fc8hl_compound_rt.csv)"])
    common.report_section("matched_retention","\n".join(lines))


def observed_tailing_diagnostics(shape,matrix):
    INTERCOLUMN.mkdir(exist_ok=True)
    usable=matrix.loc[matrix.Tf_usable.eq("yes"),["column","compound_id","Tf_measured"]].copy()
    frozen=t6.FROZEN
    labels=pd.read_csv(frozen/"column_label_and_severity_info.csv").set_index("column_short")
    original=pd.read_csv(frozen/"model_comparison_reliability.csv").set_index("column_short")
    probabilities=pd.read_csv(R2/COMPOUND_RISK).rename(columns={"column_short":"column_id"})
    usable=usable.merge(probabilities[["column_id","compound_id","p_rel_selected_raw"]],left_on=["column","compound_id"],
                        right_on=["column_id","compound_id"],validate="one_to_one").drop(columns="column_id")
    usable["Q70_Tf"]=usable.column.map(labels.label_threshold_tf)
    usable["frozen_decision_threshold"]=usable.column.map(original.decision_threshold)
    usable["observed_high"]=usable.Tf_measured>usable.Q70_Tf
    usable["predicted_high"]=usable.p_rel_selected_raw>=usable.frozen_decision_threshold
    assert len(usable)==27 and usable[["Q70_Tf","frozen_decision_threshold","p_rel_selected_raw"]].notna().all().all()
    csv_atomic(usable,INTERCOLUMN/"usable_Tf_compounds.csv")
    summaries=usable.groupby("column").Tf_measured.agg(n="size",median="median",min="min",max="max").reindex(COLS)
    summaries["n"]=summaries.n.fillna(0).astype(int)
    ranked=shape.set_index("Column").reindex(COLS)
    summaries=summaries.join(ranked[["Shape_comparison_group","shape_severity_factor","peak_quality_score"]])
    summaries["n_lt_2"]=summaries.n.lt(2)
    rho=[]
    for group, data in summaries[~summaries.n_lt_2].groupby("Shape_comparison_group"):
        for value,orient in [("median",True),("shape_severity_factor",True),("peak_quality_score",False)]:
            summaries.loc[data.index,f"rank_{value}"]=data[value].rank(ascending=orient)
    for group,data in summaries.groupby("Shape_comparison_group"):
        eligible=data[~data.n_lt_2]
        rho.append(dict(group=group,n_eligible_columns=len(eligible),eligible_columns=" ".join(eligible.index),
                        excluded_n_lt_2=" ".join(data[data.n_lt_2].index),
                        rho_Tf_vs_C_c=eligible.rank_median.corr(eligible.rank_shape_severity_factor,method="spearman") if len(eligible)>=2 else np.nan,
                        rho_Tf_vs_PQS=eligible.rank_median.corr(eligible.rank_peak_quality_score,method="spearman") if len(eligible)>=2 else np.nan))
    rho=pd.DataFrame(rho)
    csv_atomic(summaries.rename_axis("column").reset_index(),INTERCOLUMN/"usable_Tf_by_column.csv")
    csv_atomic(rho,INTERCOLUMN/"Tf_rank_agreement_by_group.csv")
    confusion=[]
    for label in [*COLS,"all"]:
        x=usable if label=="all" else usable[usable.column==label]
        y,p=x.observed_high,x.predicted_high
        confusion.append(dict(column=label,n=len(x),TN=int((~y&~p).sum()),FP=int((~y&p).sum()),
                              FN=int((y&~p).sum()),TP=int((y&p).sum())))
    matrix=pd.DataFrame(confusion)
    csv_atomic(matrix,INTERCOLUMN/"Tf_confusion_matrix.csv")
    all_=matrix.iloc[-1]
    lines=["## observed_tailing 实样拖尾因子对照","",
           "仅用 Tf_usable=yes 的 27 条记录。逐柱统计如下。组内按 Tf 中位数和 C_c 从低到高、PQS 从高到低排名。"
           "相关仅比较 n≥2 的柱。",
           "","| 柱 | 可用 Tf n | 中位数 | 范围 | 组内排名纳入 |","|---|---:|---:|---:|---|"]
    for c,row in summaries.iterrows():
        values=f"{row['median']:.4f} | {row['min']:.4f}–{row['max']:.4f}" if row.n else "— | —"
        lines.append(f"| {c} | {row.n} | {values} | {'否，n<2' if row.n_lt_2 else '是'} |")
    for r in rho.itertuples():
        result=(f"Tf 名次与 C_c、PQS 名次的 Spearman ρ 分别为 {r.rho_Tf_vs_C_c:.4f} 和 {r.rho_Tf_vs_PQS:.4f}。"
                if r.n_eligible_columns>=2 else "合格柱不足两根，Spearman ρ 留空。")
        lines.extend(["",f"{r.group} 有 {r.n_eligible_columns} 根合格柱。{result}"])
    lines.extend(["",f"实测 Tf 严格高于冻结 Q70 记作高拖尾。原始预测概率达到该柱冻结决策阈值记作预测高拖尾。"
                  f"27 条合计 TN={all_.TN}、FP={all_.FP}、FN={all_.FN}、TP={all_.TP}。"
                  "结果作描述性比较。",
                  "", "[逐柱 Tf](results/detailed_outputs/observed_tailing/usable_Tf_by_column.csv) · [组内排名](results/detailed_outputs/observed_tailing/Tf_rank_agreement_by_group.csv) · "
                  "[逐化合物](results/detailed_outputs/observed_tailing/usable_Tf_compounds.csv) · [混淆矩阵](results/detailed_outputs/observed_tailing/Tf_confusion_matrix.csv)"])
    common.report_section("observed_tailing","\n".join(lines))


def main():
    identities,matrix,rt=validate()
    risk=application_peak_risk(identities)
    inputs,shape,primary=alternative_peak_quality(ROOT / "data/RT_descriptors_final.csv",rt,risk)
    matched_rt_rankings(inputs,shape,primary,matrix)
    observed_tailing_diagnostics(shape,matrix)


if __name__ == "__main__":
    main()
