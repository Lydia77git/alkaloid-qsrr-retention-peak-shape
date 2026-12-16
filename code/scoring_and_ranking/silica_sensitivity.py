# Manuscript use: Figures 3, 4 and 6; Tables S5, S6 and S9–S16. Post hoc.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.
"""Post hoc expansion of the preparative candidate set to include SILICA."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from time import perf_counter
from unittest.mock import patch

import paths as common
common.single_thread_env()

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import peak_area_analysis as area_inputs
import simulated_mixtures as r6
from rule_b_and_three_layers import LABELS, SINGLE_FIELDS, PAIR_FIELDS
from shortlist_application_diagnostics import md_table

OUT = common.RESULTS / "silica_sensitivity"
ARTICLE = common.RESULTS / "article_data/final_values"
SIMULATION = common.RESULTS / "simulated_mixtures"
REC = r6.rec
COLS = tuple(c for c in REC.CANONICAL_COLUMNS if c in {*r6.COLUMNS, "SILICA"})
KEYS = ["Column_1", "Column_2"]
PAIRS = pd.MultiIndex.from_tuples(list(combinations(COLS, 2)), names=KEYS)
N_DRAWS = 1000
LAYER = ("A", "B", "C")
SEED = r6.SEED
METHODS = ("LOO / holdout", "All-compound error amplification")


def read(path):
    return pd.read_csv(path)


def prepare_training():
    pipeline = common.load_pipeline()
    train = pipeline.load_csv(common.TRAIN)
    measured = train.set_index(r6.ID_COL, verify_integrity=True)[[f"RT {c}" for c in COLS]]
    measured.columns = COLS
    observed = measured.dropna()
    assert len(observed) >= max(r6.SAMPLE_SIZES)
    mae = read(common.RESULTS / "real_sample_errors/rt_errors_all.csv").set_index("Column", verify_integrity=True)
    prior = read(SIMULATION / "training_prediction_sources.csv").set_index("column", verify_integrity=True)
    factors, provenance, predictions = {}, [], []
    for col in COLS:
        label = f"RT {col}"
        table = train.dropna(subset=[label]).reset_index(drop=True)
        i,j = pipeline.make_stratified_internal_split(table[label].to_numpy())
        path = common.ORIGINAL / col / "tables"
        loo = r6.read_predictions(path/"loo_cv_predictions.csv",table.iloc[i],label,"y_pred")
        holdout = r6.read_predictions(path/"internal_test_predictions.csv",table.iloc[j],label,"y_pred")
        prediction = pd.concat([loo,holdout],verify_integrity=True)
        assert set(prediction.index) == set(table[r6.ID_COL])
        loo_mae = float(common.metadata(col)["loo_mae"])
        np.testing.assert_allclose(abs(loo-measured.loc[loo.index,col]).mean(),loo_mae,rtol=1e-10,atol=1e-12)
        application_mae = float(mae.at[col,"MAE_min"])
        factors[col] = max(1.0,application_mae/loo_mae)
        if col in r6.COLUMNS:
            np.testing.assert_allclose([loo_mae,application_mae,factors[col]],
                prior.loc[col,["LOO_MAE_min","T4_MAE_min","error_multiplier"]].to_numpy(dtype=float),atol=1e-12)
        provenance.append(dict(Column=col,LOO_n=len(loo),Holdout_n=len(holdout),LOO_MAE=loo_mae,
                               Application_MAE=application_mae,Scale=factors[col]))
        predictions.append(prediction.rename(col))
    predicted = pd.concat(predictions,axis=1).reindex(index=observed.index,columns=COLS)
    assert np.isfinite(predicted.to_numpy()).all() and np.isfinite(observed.to_numpy()).all()
    amplified = observed + pd.Series(factors) * (predicted-observed)
    print(f"Eight-column complete-case training pool: {len(observed)}. SILICA error multiplier: {factors['SILICA']:.6f}.",flush=True)
    return (observed,predicted,amplified),pd.DataFrame(provenance)


def prepare_application():
    scope = common.load_json(ARTICLE/"scope.json")
    assert set(COLS) == {*scope["columns"],"SILICA"} and len(COLS)==8 and len(PAIRS)==28
    known = common.load_json(common.RESULTS/"shortlist_rules/S_decision.json")["beta"]
    assert known == scope["beta"] and round(known,4)==.1672 and scope["shortlist"]=="U5"
    frozen = read(LABELS).set_index("column_short",verify_integrity=True)
    quality = read(common.RESULTS/"shortlist_rules/S_application_column_shape_scores.csv").set_index("Column",verify_integrity=True)
    silica = quality.loc["SILICA"]
    assert silica.injection_volume_uL==1 and not silica.gate and silica.R_c==1
    assert silica.pooled_ROC_AUC<.75 and silica.C_S==silica.C_c==frozen.at["SILICA","severity_factor"]
    np.testing.assert_allclose(quality.PQS_S,1-(quality.C_S-.5)/1.5,atol=1e-12)
    q_single = quality.loc[list(COLS),"PQS_S"]
    left,right = [q_single.loc[PAIRS.get_level_values(i)].to_numpy() for i in (0,1)]
    q_pair = pd.Series(.5*(left+right)/2+.5*np.minimum(left,right), index=PAIRS, name="PairPQS_S")

    identities,matrix,rt = area_inputs.validate()
    sample,id_col,area_col,predicted,weights,metrics = area_inputs.ranking_inputs(
        common.APP,rt)
    ids = sample[id_col]
    area = ids.map(identities.Area.astype(float))
    np.testing.assert_array_equal(sample[area_col], area)
    measured = matrix.pivot(index="compound_id",columns="column",values="RT_measured").loc[ids,list(COLS)]
    measured.index = sample.index
    predicted = predicted.loc[:,list(COLS)]
    shape = REC.load_shape_column_risk(area_inputs.R2/area_inputs.COLUMN_RISK)
    tables = []
    with patch.object(area_inputs.t4,"COLS",COLS):
        for frame,match in [(predicted,False),(predicted.where(measured.notna()),True),(measured,True)]:
            tables.append(area_inputs.t4.rankings(sample,id_col,frame,area_col,weights,metrics,shape,pair_match=match))
    outputs = []
    base_settings = [
        (["Column"], q_single, "CSS", "ICRS_S", SINGLE_FIELDS, "application_single_three_layers.csv"),
        (KEYS, q_pair, "TOSS", "Integrated2D_S", PAIR_FIELDS, "application_pairs_three_layers.csv"),
    ]
    for index,(keys,pqs,retention,integrated,fields,main_file) in enumerate(base_settings):
        result = pqs.to_frame()
        for layer,layer_tables in zip(LAYER,tables):
            source=layer_tables[index].set_index(keys,verify_integrity=True).reindex(result.index)
            for field in fields:
                result[f"{field}_{layer}"]=source[field]
            result[f"{integrated}_{layer}"]=.5*result[f"{retention}_{layer}"]+.5*pqs
            result[f"rank_scheme_S_{layer}"]=result[f"{integrated}_{layer}"].rank(
                ascending=False,method="min").astype(int)
            result[f"n_{layer}"]=source["n"]
        columns = [(c,) for c in COLS] if index==0 else list(PAIRS)
        masks = [measured[list(cols)].notna().all(axis=1) for cols in columns]
        np.testing.assert_array_equal(result.n_B,[mask.sum() for mask in masks])
        np.testing.assert_array_equal(result.n_B,result.n_C)
        result["matched_n"]=result.n_C
        result["matched_area_sum"]=[float(area[mask].sum()) for mask in masks]
        if index:
            for layer, frame in [("B",predicted),("C",measured)]:
                expected = [spearmanr(frame.loc[mask,a],frame.loc[mask,b]).statistic for (a,b),mask in zip(PAIRS,masks)]
                np.testing.assert_allclose(result[f"Spearman_r_{layer}"],expected,atol=1e-12)
            result["U5_shortlist"]=result.rank_scheme_S_A.le(5)
            assert result.U5_shortlist.sum()==5
        result = result.sort_values("rank_scheme_S_A",kind="stable").reset_index()
        main=read(ARTICLE/main_file).set_index(keys,verify_integrity=True)
        common_scores = [pqs.name,"matched_n","matched_area_sum",
                         *(f"{field}_{layer}" for field in [*fields,integrated] for layer in LAYER)]
        shared = result.set_index(keys,verify_integrity=True).loc[main.index]
        np.testing.assert_allclose(shared[common_scores],main[common_scores],atol=1e-12,rtol=0)
        outputs.append(result)
    return outputs[0],outputs[1],silica


def application_summary(single,pairs):
    baseline_single=read(ARTICLE/"application_single_three_layers.csv")
    baseline_pairs=read(ARTICLE/"application_pairs_three_layers.csv")
    records=[]
    for n,one,two in [(7,baseline_single,baseline_pairs),(8,single,pairs)]:
        shortlist=two[two.U5_shortlist].sort_values("rank_scheme_S_A")
        ordered=two.nsmallest(5,"rank_scheme_S_C")
        for label,layer,rows,metric in [
            *(("Single top 3",layer,one.nsmallest(3,f"rank_scheme_S_{layer}"),"ICRS_S") for layer in LAYER),
            ("Predicted U5","A",shortlist,"Integrated2D_S"),
            ("Measured top 5","C",ordered,"Integrated2D_S"),
        ]:
            for _,x in rows.iterrows():
                name=x["Column"] if metric=="ICRS_S" else f"{x.Column_1} × {x.Column_2}"
                records.append(dict(Feasible_columns=n, Comparison=label, Sort_layer=layer, System=name,
                                    **{f"Rank_{k}":int(x[f"rank_scheme_S_{k}"]) for k in LAYER},
                                    **{f"Score_{k}":float(x[f"{metric}_{k}"]) for k in LAYER},
                                    Matched_n=int(x.matched_n), Matched_area=float(x.matched_area_sum)))
        best=ordered.iloc[0]
        best_in=shortlist.nlargest(1,"Integrated2D_S_C").iloc[0]
        records.append(dict(Feasible_columns=n,Comparison="Measured best and shortlist regret",
            Sort_layer="C", System=f"{best.Column_1} × {best.Column_2}",
            Measured_best_in_U5=bool(best.U5_shortlist), Score_C=float(best.Integrated2D_S_C),
            Best_measured_in_U5=f"{best_in.Column_1} × {best_in.Column_2}",
            Best_U5_score_C=float(best_in.Integrated2D_S_C),
            U5_regret=float(best.Integrated2D_S_C-best_in.Integrated2D_S_C)))
    return pd.DataFrame(records)


def init_worker(frames):
    global FRAMES
    FRAMES=frames


def batch(n, first, positions):
    rows=[]
    for draw, subset in enumerate(positions,first):
        observed,main,amplified = (r6.evaluate(frame,subset) for frame in FRAMES)
        css,toss = observed[0],observed[1][:,0]
        for name,(other_css,pair) in zip(METHODS,[main,amplified]):
            rho_t,hit_t=r6.ranking_agreement(pair[:,0],toss,5)
            rho_c,hit_c=r6.ranking_agreement(other_css,css,2)
            rows.append((name,n,draw,hit_t,rho_t,hit_c,rho_c))
    return rows


def init_pool(frames):
    # Reuse the official SIMULATION evaluator with the eight-column indexes in each isolated worker.
    init_worker(frames)
    r6.COL_INDEX=pd.Index(COLS,name="Column")
    r6.PAIR_INDEX=PAIRS


def simulation(frames):
    observed=frames[0]
    assert SEED==20261130 and tuple(r6.SAMPLE_SIZES)==(18,10)
    rng=np.random.default_rng(SEED)
    jobs=[]
    for n in r6.SAMPLE_SIZES:
        position=np.stack([np.sort(rng.choice(len(observed),n,replace=False)) for _ in range(N_DRAWS)])
        assert len(position)==N_DRAWS and (np.diff(position,axis=1)>0).all()
        for offset in range(0,N_DRAWS,50):
            jobs.append((n,offset+1,position[offset:offset+50]))
    rows=[]
    started=perf_counter()
    with ProcessPoolExecutor(max_workers=r6.WORKERS,initializer=init_pool,initargs=(frames,)) as pool:
        tasks=[pool.submit(batch,*job) for job in jobs]
        for completed,task in enumerate(as_completed(tasks),1):
            rows.extend(task.result())
            if completed%8==0 or completed==len(tasks):
                print(f"SILICA_CHECK-2 scored {completed}/{len(tasks)} blocks after {perf_counter()-started:.0f}s.",flush=True)
    data=pd.DataFrame(rows,columns=["Error_basis","Sample_size","Draw","TOSS_hit","TOSS_rho","CSS_hit","CSS_rho"])
    assert len(data)==4*N_DRAWS and not data.duplicated(["Error_basis","Sample_size","Draw"]).any()
    assert data[["TOSS_rho","CSS_rho"]].abs().le(1).all().all()
    result=data.groupby(["Error_basis","Sample_size"],as_index=False,sort=True).agg(
        Draws=("Draw","size"), TOSS_top5_hits=("TOSS_hit","sum"),TOSS_top5_hit_rate=("TOSS_hit","mean"),
        TOSS_rank_Spearman_median=("TOSS_rho","median"), CSS_top2_hits=("CSS_hit","sum"),
        CSS_top2_hit_rate=("CSS_hit","mean"),CSS_rank_Spearman_median=("CSS_rho","median"))
    assert result.Draws.eq(N_DRAWS).all()
    return result.assign(Pool_n=len(observed),Seed=SEED,TOSS_chance=5/28,CSS_chance=2/8)


def report(comparison,pseudo,coverage,silica):
    table=comparison.query("Comparison != 'Measured best and shortlist regret'").copy()
    for k in LAYER:
        table[f"Rank_{k}"]=table[f"Rank_{k}"].astype(int)
    overview=comparison.query("Comparison == 'Measured best and shortlist regret'").copy()
    rank_cols=["System","Rank_A","Rank_B","Rank_C","Score_A","Score_B","Score_C"]
    overview_cols=["Feasible_columns","System","Measured_best_in_U5","Score_C","Best_measured_in_U5","Best_U5_score_C","U5_regret"]
    metrics=["Error_basis","Sample_size","Draws","TOSS_top5_hits","TOSS_top5_hit_rate",
             "TOSS_rank_Spearman_median","CSS_top2_hits","CSS_top2_hit_rate","CSS_rank_Spearman_median"]
    provenance=["Column","LOO_n","Holdout_n","LOO_MAE","Application_MAE","Scale"]
    lines=["## SILICA_CHECK SILICA 可行集敏感性（post hoc）","",
           f"实样沿用峰面积、ARTICLE 的全精度预测 RT、规则 S（β = 0.1672）、0.5/0.5 外层权重和 U5。"
           f"SILICA 保留 1 µL 组冻结的 C_c = {silica.C_c:.6f}，拼合 AUC = {silica.pooled_ROC_AUC:.4f}，"
           f"R_c = 1、C_S = C_c、PQS_S = {silica.PQS_S:.6f}。原 v4 参数为 W_c = {REC.PEAK_BASE_WIDTH['SILICA']:.4f} min、"
           f"t0 = {REC.DEAD_TIME:.2f} min、有效窗口 {REC.EFFECTIVE_RT_MIN:.2f}–{REC.EFFECTIVE_RT_MAX:.2f} min。"
           "八柱表中原七柱的 CSS、TOSS、峰形分、综合分和匹配样本逐项复现 ARTICLE。","",
           "### SILICA_CHECK-1 实样三层对照","",*md_table(overview,overview_cols,
           ["柱数","C 层第一","第一在 U5","C 层第一分","U5 内实测最佳","U5 内最高 C 分","候选集遗憾"]),""]
    for label in ("Single top 3","Predicted U5","Measured top 5"):
        for layer in (LAYER if label=="Single top 3" else ["A" if label=="Predicted U5" else "C"]):
            lines.extend([f"#### {label} · {layer}",""])
            rows=table[(table.Comparison==label)&(table.Sort_layer==layer)]
            lines.extend(md_table(rows,["Feasible_columns",*rank_cols],["柱数","柱或组合","A 名次","B 名次","C 名次","A 分","B 分","C 分"]))
            lines.append("")
    lines.extend(["[八柱单柱表](results/detailed_outputs/silica_sensitivity/single_8col_three_layers.csv) · "
                  "[28 组二维表](results/detailed_outputs/silica_sensitivity/pairs_8col_three_layers.csv) · [七柱和八柱对照](results/detailed_outputs/silica_sensitivity/summary_8col.csv)","",
                  "### SILICA_CHECK-2 伪样本检验（描述性）","",
                  f"八柱完整训练交集为 {pseudo.Pool_n.iat[0]} 个化合物。从池内无放回随机抽样，n=18 和 n=10 各 {N_DRAWS} 次，"
                  f"两种误差口径复用每次抽样，种子 {SEED}，各化合物等面积。以已保存的 LOO/留出预测构成基础口径，"
                  "误差放大倍数为 max(1, APPLICATION 实样 MAE / LOO MAE)。随机参考为 5/28 和 2/8。","",
                  *md_table(coverage,provenance),"",*md_table(pseudo,metrics),"",
                  "[伪样本汇总](results/detailed_outputs/silica_sensitivity/pseudo_8col.csv) · [SI 事后敏感性稿](results/detailed_outputs/silica_sensitivity/silica_notes.md)"])
    common.report_section("silica_sensitivity", "\n".join(lines))
    si=["# Post hoc sensitivity analysis with SILICA","",
        "The eight-column analysis added SILICA to the seven prespecified preparative columns and retained the original scoring parameters. "
        f"SILICA retained the 1 µL group severity factor ({silica.C_c:.4f}). Its pooled ROC AUC was {silica.pooled_ROC_AUC:.4f}, "
        f"which set the relative risk multiplier to 1 and the peak quality score to {silica.PQS_S:.4f}.","",
        "The experimental comparison used full predictions (A), matched predictions (B) and matched measurements (C). "
        "Shortlist regret was the difference between the highest measured score across eligible pairs and the highest measured score in the predicted shortlist.","",
        *md_table(overview,overview_cols,["Columns","Best measured pair","Best measured pair shortlisted","Best measured score",
            "Best measured pair within shortlist","Best measured score within shortlist","Shortlist regret"]),"",
        f"Pseudo-samples were drawn from the {pseudo.Pool_n.iat[0]} training compounds with measured RT on all eight columns. "
        f"Each sample size was drawn {N_DRAWS} times using seed {SEED} and equal compound weights. "
        "The random hit-rate references were 5/28 for TOSS top five and 2/8 for CSS top two. "
        "The pseudo-sample results are descriptive.","",*md_table(pseudo,metrics),"",
        "[Single-column rankings](single_8col_three_layers.csv) · [Pair rankings](pairs_8col_three_layers.csv) · "
        "[Seven- and eight-column comparison](summary_8col.csv) · [Pseudo-sample results](pseudo_8col.csv)"]
    (OUT/"silica_notes.md").write_text("\n".join(si)+"\n",encoding="utf-8")


def main():
    frames,coverage=prepare_training()
    single,pairs,silica=prepare_application()
    compare=application_summary(single,pairs)
    OUT.mkdir(exist_ok=True)
    for frame,name in [(single,"single_8col_three_layers.csv"),(pairs,"pairs_8col_three_layers.csv"),(compare,"summary_8col.csv")]:
        r6.csv_atomic(frame,OUT/name)
    print("SILICA_CHECK-1 complete. Seven-column baseline scores reproduced.",flush=True)
    results=simulation(frames)
    r6.csv_atomic(results,OUT/"pseudo_8col.csv")
    report(compare,results,coverage,silica)
    print(results.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
