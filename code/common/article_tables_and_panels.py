# Manuscript use: Shared publication and analysis support.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.
"""Freeze publication numerical inputs and one CSV per figure panel."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

from hashlib import sha256
from pathlib import Path
import shutil

import paths as common

common.single_thread_env()
import numpy as np
import pandas as pd

from rule_b_and_three_layers import COLUMNS, csv_atomic, rec

ROOT, RESULTS = common.ROOT, common.RESULTS
OUT = RESULTS / "article_data"
VALUES, PANELS, FIGURES, SI = (OUT / part for part in (".", "panels", "figures", "generated_supporting_tables"))
SIMULATION, SENSITIVITY, SHORTLIST = (RESULTS / part for part in ("simulated_mixtures", "mixture_sensitivity", "shortlist_rules"))
ORIGINAL = ROOT / "code/common"
INTERPRETATION = RESULTS / "shap"
MAIN = ("C18HCE", "C18HD", "C8CE", "NBA", "PHPCE", "SILICA", "XAmide", "CYS", "HSCX", "FC8HL")


def read(path):
    return pd.read_csv(path)


def write(frame, folder, name):
    csv_atomic(frame, folder / f"{name}.csv")


def panels(name, frame):
    write(frame, PANELS, name)


def application_tables():
    single = read(SHORTLIST / "S_vs_B_application_single_three_layers.csv").sort_values("rank_scheme_S_A")
    pair = read(SHORTLIST / "S_vs_B_application_pairs_three_layers.csv").sort_values("rank_scheme_S_A")
    pair["U5_shortlist"] = pair.rank_scheme_S_A.le(5)
    pair["Pair"] = pair.Column_1 + " × " + pair.Column_2
    assert set(single.Column) == set(COLUMNS) and len(pair) == 21 and pair.U5_shortlist.sum() == 5
    for data, key, outcome, score, quality in [
        (single, ["Column"], "ICRS", "CSS", "PQS_S"),
        (pair, ["Column_1","Column_2"], "Integrated2D", "TOSS", "PairPQS_S"),
    ]:
        assert not data.duplicated(key).any()
        for layer in "ABC":
            np.testing.assert_allclose(data[f"{outcome}_S_{layer}"], .5*(data[f"{score}_{layer}"]+data[quality]), atol=1e-12)
    write(single, VALUES, "application_single_three_layers")
    write(pair, VALUES, "application_pairs_three_layers")
    return single, pair


def ratios():
    t4 = read(RESULTS / "real_sample_errors/rt_errors_all.csv").set_index("Column")
    train = read(SIMULATION / "training_prediction_sources.csv").set_index("column")
    rt = read(ROOT / "data/measured_matrix.csv")
    canonical = read(ROOT / "data/real_pred_vs_meas.csv").set_index("compound_id",verify_integrity=True)
    cal = read(SENSITIVITY / "sampling_calibration.csv").query("sampling == 'random' and n == 18").set_index("metric")
    rows = []
    for col in COLUMNS:
        grouped = rt[rt.column.eq(col)].set_index("compound_id").copy()
        grouped["RT_pred"] = canonical[f"RT {col}_pred"]
        np.testing.assert_array_equal(grouped.RT_measured, canonical[f"RT {col}_actual"].reindex(grouped.index))
        actual = grouped[grouped.status.eq("measured")]
        pred_sd = grouped.RT_pred.std(ddof=1)
        measured_sd = actual.RT_measured.std(ddof=1)
        loo_mae = train.loc[col,"LOO_MAE_min"]
        sd_pseudo = cal.at[f"RT_SD_{col}", "median"]
        app_mae = t4.at[col, "MAE_min"]
        np.testing.assert_allclose(app_mae, (actual.RT_pred-actual.RT_measured).abs().mean(), atol=1e-12)
        assert len(grouped)==18 and len(actual)==t4.at[col,"n"]
        rows.append(dict(Column=col, application_measured_n=len(actual), application_predicted_n=len(grouped),
                         application_MAE_min=app_mae, LOO_MAE_min=loo_mae, application_measured_RT_SD_min=measured_sd,
                         application_predicted_RT_SD_min=pred_sd, random_n18_measured_RT_SD_median_min=sd_pseudo,
                         ratio_i_application_MAE_over_measured_SD=app_mae/measured_sd,
                         ratio_ii_LOO_MAE_over_application_predicted_SD=loo_mae/pred_sd,
                         ratio_iii_LOO_MAE_over_random_measured_SD_median=loo_mae/sd_pseudo))
    frame = pd.DataFrame(rows)
    write(frame, VALUES, "error_to_dispersion_ratios")
    return frame


def weight_scan(single, pair):
    cols = single.set_index("Column").loc[list(COLUMNS)].reset_index()
    pair_index = pd.MultiIndex.from_tuples([(a,b) for i,a in enumerate(COLUMNS) for b in COLUMNS[i+1:]])
    pairs = pair.set_index(["Column_1","Column_2"]).loc[pair_index].reset_index()
    rows = []
    for w in np.linspace(0, 1, 21):
        x = w*cols.CSS_A+(1-w)*cols.PQS_S
        y = w*pairs.TOSS_A+(1-w)*pairs.PairPQS_S
        shortlist = pairs.iloc[np.argsort(-y.to_numpy(), kind="stable")[:5]]
        row = dict(retention_weight=round(w,2), single_first=cols.loc[x.idxmax(),"Column"],
                   C18HCE_single_rank=int(x.rank(ascending=False,method="min")[cols.Column.eq("C18HCE")].item()))
        row.update({f"U5_position_{i}": label for i, label in enumerate(shortlist.Pair,1)})
        rows.append(row)
    frame = pd.DataFrame(rows)
    middle = frame.loc[frame.retention_weight.eq(.5)].iloc[0]
    assert middle.single_first == single.iloc[0].Column
    assert middle[[f"U5_position_{i}" for i in range(1,6)]].tolist() == pair.loc[pair.U5_shortlist,"Pair"].tolist()
    write(frame, VALUES, "retention_weight_scan")
    return frame


def model_table():
    table = read(RESULTS / "retention_bootstrap_repeated_cv/retention_performance_summary.csv")
    nested = read(RESULTS / "retention_nested_cv/nested_cv_summary.csv")
    assert nested.column.is_unique and table.column.is_unique
    table = table.merge(nested[["column","nested_cv_mae","fold_R2_min","fold_R2_max","source"]], on="column")
    sens = read(RESULTS / "retention_nested_cv/extreme_error_sensitivity.csv")
    table = table.merge(sens[["column","excluded_compounds","sensitivity_n","sensitivity_r2","sensitivity_rmse","sensitivity_mae"]],
                        on="column", how="left", validate="one_to_one")
    table["nested_R2_shown"] = table.sensitivity_r2.fillna(table.nested_cv_r2)
    table["nested_sensitivity_shown"] = table.sensitivity_r2.notna()
    hold = read(RESULTS / "retention_bootstrap_repeated_cv/internal_holdout_SI.csv").drop(columns="n")
    info = pd.DataFrame([
        dict(column=col, n_modeling=m["n_modeling"], n_internal_test=m["n_internal_test"],
             model=m["best_model"], n_features_fit=m["n_features"])
        for col in table.column for m in [common.metadata(col)]
    ])
    table = table.merge(hold, on="column",validate="one_to_one").merge(info,on="column",validate="one_to_one")
    perf = common.ORIGINAL
    table["original_LOO_MAE_min"] = [common.load_json(perf/c/"tables/final_model_metadata.json")["loo_mae"] for c in table.column]
    table["original_holdout_MAE_min"] = [common.load_json(perf/c/"tables/final_model_metadata.json")["test_mae"] for c in table.column]
    repeat = read(RESULTS / "retention_bootstrap_repeated_cv/summary.csv").query("evaluation == 'main' and method == 'repeated_cv'")
    table = table.merge(repeat[["column","n_attempted","n_estimates","mae_mean","mae_sd"]].rename(columns={
        "n_attempted":"repeated_cv_attempted", "n_estimates":"repeated_cv_estimates",
        "mae_mean":"repeated_cv_mae_mean","mae_sd":"repeated_cv_mae_sd"}), on="column", validate="one_to_one")
    table = table.set_index("column").loc[list(MAIN)].reset_index()
    write(table, VALUES, "RT_model_performance")
    return table


def figure2(table):
    original = ROOT/"results/main_text/Figure_2"
    ordered = table.sort_values("original_LOO_R2", ascending=False)
    panels("Figure_2A", ordered)
    for letter in "BD":
        source = original/f"Figure_2{letter}.csv"
        assert len(read(source)) == (804 if letter=="B" else 151) or letter=="D"
        shutil.copyfile(source, PANELS/source.name)
    subsets = []
    for subset in ["new","overlap"]:
        t4 = read(RESULTS/f"real_sample_errors/rt_errors_{subset}.csv").assign(Group=subset)
        subsets.append(t4[["Column","Group","n","MAE_min"]])
    panels("Figure_2C", pd.concat(subsets, ignore_index=True))


def figure3():
    cv = read(RESULTS/"peak_shape_nested_cv/shape_nested_cv.csv")
    panels("Figure_3A",cv[["column","original_ROC_AUC","pooled_all_ROC_AUC_mean","pooled_all_ROC_AUC_sd"]].assign(AUC_gate=.75))
    panels("Figure_3B",read(SHORTLIST/"Tf_dispersion_and_AUC.csv"))
    shape = read(SHORTLIST/"S_application_column_shape_scores.csv")
    tf = read(RESULTS/"observed_tailing/usable_Tf_by_column.csv")[["column","n","median"]].rename(
        columns={"column":"Column","n":"application_usable_Tf_n","median":"application_Tf_median"})
    shape=shape.merge(tf,on="Column",validate="one_to_one")
    shape["show_application_Tf_median"]=shape.injection_volume_uL.eq(3)&shape.application_usable_Tf_n.ge(2)
    panels("Figure_3C",shape)
    fit=read(SHORTLIST/"S_training_calibration.csv").query("n == 18")
    draws=read(SHORTLIST/"S_training_draws.csv").query("n == 18").sort_values("draw")
    draws=draws[draws.draw.le(300)].merge(fit[["column","rho_C","beta_c","intercept"]],on="column",validate="many_to_one")
    draws=draws.merge(shape[["Column","C_c"]],left_on="column",right_on="Column",validate="many_to_one")
    draws["C_draw_over_C_c"]=draws.C_draw/draws.C_c
    draws["fitted_C_draw_over_C_c"]=draws.intercept+draws.beta_c*draws.R_draw
    assert len(draws)==900
    panels("Figure_3D",draws.drop(columns="Column"))


def figure4(single,pair):
    cols=["Column","CSS_A","PQS_S","ICRS_S_A","rank_scheme_S_A"]
    panels("Figure_4A",single[cols].assign(weighted_CSS=single.CSS_A*.5,weighted_PQS_S=single.PQS_S*.5))
    panels("Figure_4B",single[cols])
    panels("Figure_4C",pair[["Column_1","Column_2","Pair","Integrated2D_S_A","U5_shortlist","rank_scheme_S_A"]])
    fields={"Mean_CSS_A":rec.TOSS_MEAN_CSS_WEIGHT,"Orthogonality_score_A":rec.TOSS_ORTHOGONALITY_WEIGHT,
            "Conflict_rescue_score_A":rec.TOSS_CONFLICT_RESCUE_WEIGHT,"Coverage_2D_score_A":rec.TOSS_COVERAGE_2D_WEIGHT}
    data=pair.loc[pair.U5_shortlist,["Pair","rank_scheme_S_A","TOSS_A","PairPQS_S","Integrated2D_S_A",*fields]].copy()
    for key,weight in fields.items():
        data["weighted_"+key]=data[key]*weight
    assert np.allclose(data.filter(like="weighted_").sum(axis=1),data.TOSS_A)
    panels("Figure_4D",data)


def figure6(pair, frame):
    hits = read(SENSITIVITY / "post_hoc_sensitivity_summary.csv")[["sampling","method","n","source","draws","TOSS_top5_hit"]].copy()
    hits["source"]=hits.source.replace({"未运行":"Not evaluated"})
    hits["analysis"]=np.where(hits.sampling.eq("random") & hits.method.isin(["main","amplified"])
                              & hits.n.eq(18),"Prespecified","Post hoc")
    descriptive = hits.sampling.eq("random") & hits.method.isin(["main","amplified"]) & hits.n.eq(10)
    hits.loc[descriptive,"analysis"]="Descriptive"
    hits.loc[hits.TOSS_top5_hit.isna(),"analysis"]="Not evaluated"
    hits["chance_reference"]=5/21
    panels("Figure_6A",hits)
    ranks=[f"rank_scheme_S_{a}" for a in "ABC"]
    shown=pair[pair.U5_shortlist | pair.rank_scheme_S_C.le(5)]
    panels("Figure_6B",shown[["Pair","U5_shortlist",*ranks]].assign(C_top5=shown.rank_scheme_S_C.le(5)))
    panels("Figure_6C",frame)


def supplemental_panels():
    path=RESULTS / "alternative_peak_quality/recommendation_v4/compound_area_weights.csv"
    data=read(path)
    area=read(ROOT / "data/real_sample_area.csv").set_index("compound_id")
    np.testing.assert_allclose(data.Area,data.compound_id.map(area.Area),atol=1e-12)
    assert np.isclose(data.Smoothed_area_weight.sum(),1)
    panels("Figure_S4_compound_weights", data)
    panels("Figure_S8_intercolumn_retention", read(RESULTS/"intercolumn_retention/pairwise_RT_spearman.csv"))
    checkpoint = INTERPRETATION/"checkpoints/HSCX.npz"
    if not checkpoint.is_file():
        from figure_paths import panel_csv
        for letter in "ABCDE":
            frozen=panel_csv(f"Figure_S7_HSCX_SHAP_{letter}")
            shutil.copyfile(frozen,PANELS/frozen.name)
        return
    assert common.load_json(INTERPRETATION/"reproduction_status.json")["passed"]
    with np.load(checkpoint,allow_pickle=False) as saved:
        d={key:saved[key] for key in ("feature","importance","standardized","shap")}
    direction=read(INTERPRETATION/"descriptor_direction.csv")
    for order,i in enumerate(np.argsort(-d["importance"], kind="stable")[:5],1):
        desc=str(d["feature"][i])
        rho=direction.loc[direction.column.eq("HSCX")&direction.descriptor.eq(desc),"spearman_rho"].item()
        panels(f"Figure_S7_HSCX_SHAP_{'ABCDE'[order-1]}",pd.DataFrame(dict(
            panel_order=order, descriptor=desc, row_number=np.arange(1,len(d["shap"])+1),
            standardized_descriptor=d["standardized"][:,i], SHAP_log1p_RT=d["shap"][:,i], spearman_rho=rho)))


def main():
    for path in (VALUES,PANELS,FIGURES,SI):
        path.mkdir(parents=True,exist_ok=True)
    first, pairs=application_tables()
    frame=ratios()
    weight_scan(first,pairs)
    table=model_table()
    figure2(table)
    figure3()
    figure4(first,pairs)
    figure6(pairs,frame)
    supplemental_panels()
    print(f"ARTICLE-0: {len(first)} columns, {len(pairs)} pairs, 21 weights, {len(list(PANELS.glob('*.csv')))} panel sources.",flush=True)


if __name__=="__main__":
    main()
