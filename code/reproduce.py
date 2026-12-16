# Manuscript use: Tables S11, S12 and S16.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.
"""Reproduce frozen application predictions and the seven- and eight-column rankings."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS = ROOT / "data", ROOT / "results"
sys.path.insert(0, str(ROOT / "code/retention_models"))
from paths import load_model, load_pipeline
import qsrr_column_recommendation_v4 as rec

COLUMN_ID = "NO.QSRR"
PAIR_KEYS = ["Column_1", "Column_2"]
SINGLE = ["CSS", "Weighted_pairwise_resolution_score", "Retention_coverage_score",
          "Weighted_RT_span_score", "RT_entropy_score", "Early_retention_score"]
PAIRS = ["TOSS", "Mean_CSS", "Orthogonality_score", "Conflict_rescue_score", "Coverage_2D_score", "Spearman_r"]
TOLERANCE = 1e-9


def read(path):
    return pd.read_csv(path)


def compare(actual, expected):
    x, y = np.asarray(actual,dtype=float), np.asarray(expected,dtype=float)
    assert x.shape == y.shape
    np.testing.assert_allclose(x,y,rtol=0,atol=TOLERANCE)
    return float(np.max(np.abs(x-y), initial=0.0))


def predictions(sample, reference):
    pipe=load_pipeline()
    values={}
    for col in rec.CANONICAL_COLUMNS:
        values[col]=load_model(pipe,col).predict(sample)
    frame=pd.DataFrame(values,index=sample.index)
    expected=reference[[f"RT {col}_pred" for col in values]].set_axis(values,axis=1)
    per_column={col:compare(frame[col],expected[col]) for col in values}
    return frame, per_column


def rule_s_quality(beta, areas):
    labels=read(ROOT/"models/peak_shape/column_label_and_severity_info.csv").set_index("column_short")
    validation=read(RESULTS/"detailed_outputs/peak_shape_nested_cv/shape_nested_cv.csv").set_index("column")
    original=read(RESULTS/"detailed_outputs/peak_shape_inputs/frozen_classifiers_oof_probability_summary.csv").set_index("column")
    probability=read(DATA/"real_sample_compound_structure_risk.csv").pivot(
        index="compound_id",columns="column_short",values="p_rel_selected_raw").loc[areas.index]
    weighted=probability.mul(areas,axis=0).sum()/areas.sum()
    auc=validation.pooled_all_ROC_AUC_mean
    risk=(weighted/original.original_oof_probability_mean).where(auc.ge(.75),1.)
    adjusted=(labels.severity_factor*(1.+beta*(risk-1.))).clip(.5,2.)
    pqs=1.-(adjusted-.5)/1.5
    expected=read(RESULTS/"detailed_outputs/shortlist_rules/S_application_column_shape_scores.csv").set_index("Column")
    compare(pqs.loc[expected.index],expected.PQS_S)
    return pqs


def scores(sample, rt, weights, pqs, matched):
    single,_=rec.compute_single_column_scores(sample,rt,weights,{},COLUMN_ID,"Area")
    single=single.set_index("Column")
    single["PQS_S"]=pqs.reindex(single.index)
    single["ICRS_S"]=.5*(single.CSS+single.PQS_S)
    single["rank_scheme_S"]=single.ICRS_S.rank(ascending=False,method="min")
    single["n"]=rt.notna().sum()
    if matched:
        result=[]
        for ca,cb in combinations(rt.columns,2):
            subset=rt[[ca,cb]].dropna()
            aligned=sample.loc[subset.index]
            w=weights.loc[subset.index]
            pieces,_=rec.compute_single_column_scores(aligned,subset,w,{},COLUMN_ID,"Area")
            pair,_,_=rec.compute_2d_recommendations(aligned,subset,w,pieces,COLUMN_ID)
            result.append(pair.assign(n=len(subset)))
        pair=pd.concat(result,ignore_index=True)
    else:
        pair,_,_=rec.compute_2d_recommendations(sample,rt,weights,single.reset_index(),COLUMN_ID)
        pair["n"]=len(sample)
    p,q=pair.Column_1.map(pqs),pair.Column_2.map(pqs)
    pair["PairPQS_S"]=.5*(p+q)/2+.5*np.minimum(p,q)
    pair["Integrated2D_S"]=.5*(pair.TOSS+pair.PairPQS_S)
    pair["rank_scheme_S"]=pair.Integrated2D_S.rank(ascending=False,method="min")
    return single,pair.set_index(PAIR_KEYS)


def ranking_check(paths, sample, predicted, measured, pqs):
    ref_single=read(paths[0]).set_index("Column",verify_integrity=True)
    ref_pairs=read(paths[1]).set_index(PAIR_KEYS,verify_integrity=True)
    columns=[c for c in rec.CANONICAL_COLUMNS if c in ref_single.index]
    predicted=predicted.loc[:,columns]
    measured=measured.loc[:,columns]
    weights=rec.compute_area_weights(sample,"Area",alpha=rec.AREA_WEIGHT_ALPHA)
    differences={}
    for layer,rt in [("A",predicted),("B",predicted.where(measured.notna())),("C",measured)]:
        one,two=scores(sample,rt,weights,pqs,layer!="A")
        errors={}
        for current, reference, base, quality, score in [
            (one,ref_single,SINGLE,"PQS_S","ICRS_S"),
            (two,ref_pairs,PAIRS,"PairPQS_S","Integrated2D_S"),
        ]:
            assert set(current.index)==set(reference.index)
            current=current.loc[reference.index]
            for field in [*base,quality,score,"rank_scheme_S","n"]:
                expected = quality if field==quality else ("matched_n" if field=="n" and layer!="A" else f"{field}_{layer}")
                errors[f"{score}:{field}"]=compare(current[field],reference[expected])
        differences[layer]=errors
    return differences


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,help="Optional path for the JSON verification report.")
    options=parser.parse_args()
    sample=read(DATA/"RT_descriptors_final.csv").set_index(COLUMN_ID,drop=False,verify_integrity=True)
    identity=read(DATA/"real_sample_area.csv").set_index("compound_id",verify_integrity=True)
    compare(sample.Area,identity.Area.loc[sample.index])
    reference=read(DATA/"real_pred_vs_meas.csv").set_index("compound_id",verify_integrity=True).loc[sample.index]
    predicted,differences=predictions(sample,reference)
    actual=read(DATA/"measured_matrix.csv")
    assert actual.RT_measured.notna().equals(actual.status.eq("measured"))
    measured=actual.pivot(index="compound_id",columns="column",values="RT_measured").loc[sample.index]
    for col in measured:
        compare(measured[col],reference[f"RT {col}_actual"])
    r9=RESULTS/"detailed_outputs/article_data"
    beta=json.loads((r9/"scope.json").read_text(encoding="utf-8"))["beta"]
    quality=rule_s_quality(beta,sample.Area)
    # ARTICLE and SILICA_CHECK used the saved full-precision predictions; test the serialized-model outputs separately above.
    rt=reference[[f"RT {col}_pred" for col in predicted]].set_axis(predicted.columns,axis=1)
    record={"tolerance":TOLERANCE,"10_models_18_compounds":differences}
    record["seven_column_rankings"]=ranking_check(
        (r9/"application_single_three_layers.csv",r9/"application_pairs_three_layers.csv"),sample,rt,measured,quality)
    r11=RESULTS/"detailed_outputs/silica_sensitivity"
    record["eight_column_rankings"]=ranking_check(
        (r11/"single_8col_three_layers.csv",r11/"pairs_8col_three_layers.csv"),sample,rt,measured,quality)
    if options.output:
        options.output.write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    for case, result in record.items():
        if isinstance(result,dict):
            print(case, json.dumps(result))


if __name__=="__main__":
    main()
