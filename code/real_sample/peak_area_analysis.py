# Manuscript use: Figures 3, 4 and 6; Tables S5, S6 and S9–S16.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.
"""Verify peak areas and recompute alternative peak-quality rules."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

import csv
from hashlib import sha256
from pathlib import Path
import re
import shutil
import stat
import sys
from unittest.mock import patch

import paths as common

common.single_thread_env()
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
import application_errors as t4
import peak_shape_nested_cv as t6
from validation_summaries import check_original_ranks, csv_atomic

ROOT, PIPE, RESULTS = common.ROOT, common.PIPE, common.RESULTS
rec = t4.rec
R2, ALTERNATIVE = (RESULTS / x for x in ("application_peak_shape","alternative_peak_quality"))
NEW = ALTERNATIVE / "recommendation_v4"
IDS = [f"X{i}" for i in range(1,19)]
COLS = rec.CANONICAL_COLUMNS
SINGLE = "single_column_integrated_recommendation.csv"
TWO = "two_dimensional_integrated_recommendation.csv"
COMPOUND_RISK = "real_sample_compound_structure_risk.csv"
COLUMN_RISK = "real_sample_column_structure_risk_ranking.csv"
CLASSIFIER_INPUTS = RESULTS/"peak_shape_inputs"
RAW_INPUTS = [ROOT / "data" / f for f in ("RT_descriptors_final.csv","real_sample_enhanced.csv")]
METRICS = RESULTS / "retention_validation/all_columns_model_metrics.csv"


def text_csv(path):
    return pd.read_csv(path,dtype=str,keep_default_na=False,encoding="utf-8-sig")


def validate():
    identities=text_csv(ROOT / "data/real_sample_area.csv").set_index("compound_id",verify_integrity=True)
    assert set(identities.index)==set(IDS) and len(identities)==18
    for path in RAW_INPUTS:
        table=text_csv(path).set_index("NO.QSRR",verify_integrity=True)
        assert set(table.index)==set(IDS),path
        unequal=table.SMILES.str.strip()!=identities.SMILES.reindex(table.index).str.strip()
        assert not unequal.any(), (str(path),table.index[unequal].tolist())
        if "Name" in table:
            names=table.Name.str.strip()!=identities.name.reindex(table.index).str.strip()
            assert not names.any(), (str(path),table.index[names].tolist())
    area=identities.Area.astype(float)
    assert np.isfinite(area).all() and area.gt(0).all() and abs(area.sum()-1)<.001
    assert identities.CAS.str.strip().equals(identities.CAS) and identities.at["X5","CAS"]=="2141-09-5"
    measured=pd.read_csv(ROOT / "data/measured_matrix.csv")
    assert not measured.duplicated(["column","compound_id"]).any()
    assert set(zip(measured.column,measured.compound_id))=={(c,x) for c in COLS for x in IDS}
    assert measured.status.value_counts().to_dict()=={"measured":127,"not_detected":53}
    assert measured.RT_measured.notna().equals(measured.status.eq("measured"))
    assert measured.Tf_measured.notna().sum()==42 and measured.Tf_usable.eq("yes").sum()==27
    assert measured.loc[measured.Tf_usable.eq("yes"),"Tf_measured"].notna().all()
    rt=pd.read_csv(ROOT / "data/real_pred_vs_meas.csv").set_index("compound_id",verify_integrity=True)
    for col in COLS:
        ref=measured[measured.column==col].set_index("compound_id").reindex(rt.index)
        np.testing.assert_array_equal(ref.RT_measured,rt[f"RT {col}_actual"])
    return identities.reindex(IDS), measured, rt


def application_peak_risk(identities):
    """Reaggregate frozen per-compound risks using the deposited peak areas."""
    compound=pd.read_csv(ROOT/"data"/COMPOUND_RISK)
    prior=pd.read_csv(ROOT/"data"/COLUMN_RISK)
    p_ref=pd.read_csv(CLASSIFIER_INPUTS/"application_raw_probabilities_and_area.csv").set_index("compound_id")
    R2.mkdir(parents=True,exist_ok=True)
    assert len(compound)==180 and not compound.duplicated(["column_short","compound_id"]).any()
    for col in COLS:
        table=compound[compound.column_short==col].set_index("compound_id").reindex(IDS)
        np.testing.assert_array_equal(table.p_rel_selected_raw,p_ref.loc[IDS,f"p_rel_raw_{col}"])
    compound["compound_weight"]=compound.compound_id.map(identities.Area.astype(float))
    np.testing.assert_allclose(compound.structure_risk,compound.p_rel_selected_raw*compound.severity_factor)
    compound["weighted_structure_risk_contribution"]=compound.compound_weight*compound.structure_risk
    grouped=compound.assign(weighted_prob=compound.compound_weight*compound.p_rel_selected_raw).groupby("column_short")
    weights=grouped.compound_weight.sum()
    current=prior.copy()
    for field, vals in dict(compound_weight_sum=weights,weighted_mean_p_rel_selected_raw=grouped.weighted_prob.sum()/weights,
                            weighted_mean_structure_risk=grouped.weighted_structure_risk_contribution.sum()/weights).items():
        current[field]=current.column_short.map(vals)
    current=t6.shape.add_within_group_rank(current,"weighted_mean_structure_risk")
    csv_atomic(compound,R2/COMPOUND_RISK)
    csv_atomic(current,R2/COLUMN_RISK)
    return current


def ranking_inputs(stage, rt):
    sample=rec.read_csv_auto(stage)
    id_col=rec.find_id_col(sample)
    area_col=rec.find_area_col(sample,"Area")
    pred,missing=rec.build_prediction_matrix(rt.rename_axis(id_col).reset_index(),sample)
    assert pred.shape==(18,10) and not missing and np.isfinite(pred.to_numpy()).all()
    weights=rec.compute_area_weights(sample,area_col,alpha=rec.AREA_WEIGHT_ALPHA)
    metrics=rec.load_model_metrics(METRICS)
    return sample,id_col,area_col,pred,weights,metrics


def official(stage,rt):
    # Align IDs explicitly with the v4 loader's accepted header.
    p=ALTERNATIVE/"prediction_input.csv"
    csv_atomic(rt.rename_axis("NO.QSRR").reset_index(),p)
    args=["qsrr_column_recommendation_v4.py","--sample-file",str(stage),"--prediction-file",str(p),
          "--model-metrics",str(METRICS),
          "--shape-column-risk",str(R2/COLUMN_RISK),"--shape-compound-risk",str(R2/COMPOUND_RISK),
          "--mode","preparative","--out-dir",str(NEW)]
    savefig=Figure.savefig
    def png_only(self, filename, *a, **kw):
        if Path(filename).suffix.lower()==".png":
            return savefig(self,filename,*a,**kw)
    with patch.object(sys,"argv",args),patch.object(Figure,"savefig",png_only):
        rec.main()


def alternative_peak_quality(stage,rt,risk):
    inputs=ranking_inputs(stage,rt)
    sample,id_col,area_col,pred,weights,metrics=inputs
    official(stage,rt)
    shape=rec.load_shape_column_risk(R2/COLUMN_RISK)
    primary=t4.rankings(sample,id_col,pred,area_col,weights,metrics,shape,pair_match=False)
    for table,name,keys,fields in zip(primary,(SINGLE,TWO),t4.KEYS,
                                    [("CSS","peak_quality_score","ICRS"),
                                     ("TOSS","pair_peak_quality_score","Integrated_2D_score")]):
        check_original_ranks(table,NEW/name,keys,fields)
    baseline=pd.read_csv(CLASSIFIER_INPUTS/"frozen_classifiers_oof_probability_summary.csv").set_index("column")
    labels={"a":"原始 p_rel × C_c","b":"仅 C_c","c":"共同基线换算"}
    factors={"a":risk.weighted_mean_structure_risk,"b":risk.severity_factor,
              "c":risk.weighted_mean_p_rel_selected_raw*risk.severity_factor*
                risk.column_short.map(baseline.base_rate_total)/risk.column_short.map(baseline.original_oof_probability_mean)}
    values={}
    for key, factor in factors.items():
        with patch.object(rec,"read_csv_auto",return_value=risk.assign(weighted_mean_structure_risk=factor)):
            model_shape=rec.load_shape_column_risk(R2/COLUMN_RISK)
        values[key]=t4.rankings(sample,id_col,pred,area_col,weights,metrics,model_shape,pair_match=False)
    for a,b in zip(primary,values["a"]):
        pd.testing.assert_frame_equal(a,b)
    lines=["## alternative_peak_quality 新面积的全 18 化合物预测推荐","",
           "采用 v4 正式实现与制备模式。"
           "替代峰形结构风险时保持同一份新面积、原始预测 RT 和 v4 其它设置。",
           "", "新图沿用原 v4 评分图和逐柱模拟色谱图的绘制方法，以 PNG 输出。",
           "[二维综合热图](results/detailed_outputs/alternative_peak_quality/recommendation_v4/integrated_2D_system_heatmap.png) · " 
           "[十柱模拟色谱](results/detailed_outputs/alternative_peak_quality/recommendation_v4/simulated_chromatograms/simulated_chromatograms_all_columns_stacked.png)"]
    for i,filename in enumerate(["variants_single.csv","variants_2d.csv"]):
        recorded=[]
        for key, (single,pair) in values.items():
            table=(single if i==0 else pair).copy()
            table.insert(0,"variant",key)
            recorded.append(table)
        csv_atomic(pd.concat(recorded,ignore_index=True).sort_values(["variant","rank"]),ALTERNATIVE/filename)
    for key,(single,pair) in values.items():
        lines.extend(["",f"### {key} · {labels[key]}","","| 单柱名次 | 柱 | CSS | PQS | ICRS |","|---:|---|---:|---:|---:|"])
        lines.extend(f"| {x.rank} | {x.Column} | {x.CSS:.4f} | {x.peak_quality_score:.4f} | {x.ICRS:.4f} |"
                     for x in single.sort_values("rank").head(5).itertuples())
        lines.extend(["","| 二维名次 | 组合 | TOSS | pair PQS | Integrated2D |","|---:|---|---:|---:|---:|"])
        lines.extend(f"| {x.rank} | {x.Column_1} × {x.Column_2} | {x.TOSS:.4f} | {x.pair_peak_quality_score:.4f} | {x.Integrated_2D_score:.4f} |"
                     for x in pair.sort_values("rank").head(10).itertuples())
    return inputs,shape,primary
