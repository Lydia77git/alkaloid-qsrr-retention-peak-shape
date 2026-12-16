# Manuscript use: Table 1; Table S3; Figure 2; Table S4 for peak-shape validation.
# Inputs: training RT, descriptors and saved model settings. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: 42. Typical runtime: up to 12.7 hours for full nested CV, or about 29 seconds per bootstrap draw.
"""Summarize the resumed C8CE fits and the ten-column RETENTION_RESAMPLING diagnostic supplement."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

from collections import Counter
import json

import paths as common

common.single_thread_env()
import numpy as np
import pandas as pd
import retention_resampling as t2
from c8ce_resampling_recovery import COLUMN, outside_range

OUT = t2.OUT
METRICS = t2.METRICS
BOOT, CV = "bootstrap", "repeated_cv"


def read_column(pipe, raw, col):
    rt = f"RT {col}"
    table = raw.dropna(subset=[rt]).reset_index(drop=True)
    y = table[rt].to_numpy(dtype=float)
    draws = {}
    for method,repeat,fold,train,test in t2.resamples(y,pipe.RANDOM_STATE):
        record = common.load_json(OUT/col/"checkpoints"/f"{method}_{repeat:03d}_{fold}.json")
        assert record["method"] == method and record["repeat"] == repeat and record["fold"] == fold
        assert record["test_index"] == test.tolist() and record["seed"] == pipe.RANDOM_STATE
        prediction = np.asarray(record["prediction"],dtype=float)
        assert (not np.isfinite(prediction).all()) == (record.get("status","ok")=="failed")
        assert len(prediction) == len(test)
        draws[(method,repeat,fold)] = (record,train,test,prediction)
    return table,y,draws


def evaluation(pipe,y,pred,mask):
    retained = pred[mask]
    status = len(retained)>=2 and np.isfinite(retained).all()
    if status:
        score=pipe.metrics_dict(y[mask],retained)
        return dict(n_test=len(retained),status="ok",**{m:score[m] for m in METRICS})
    return dict(n_test=len(retained),status="failed",**{m:np.nan for m in METRICS})


def performance(pipe,col,y,ids,draws,exclude_n29=False):
    rows=[]
    eligible = ids!="N29" if exclude_n29 else np.ones(len(y),dtype=bool)
    for (method,repeat,fold),(_,_,test,pred) in draws.items():
        if method != BOOT:
            continue
        rows.append(dict(column=col,method=BOOT,repeat=repeat,seed=pipe.RANDOM_STATE,
                         **evaluation(pipe,y[test],pred,eligible[test])))
    for repeat in range(1,t2.REPEATS+1):
        pooled = np.full(len(y), np.nan)
        validation_idx = []
        for fold in range(1,t2.FOLDS+1):
            _,_,test,pred=draws[(CV,repeat,fold)]
            pooled[test]=pred
            validation_idx.extend(test.tolist())
        assert sorted(validation_idx)==list(range(len(y)))
        rows.append(dict(column=col,method=CV,repeat=repeat,seed=pipe.RANDOM_STATE,
                         **evaluation(pipe,y,pooled,eligible)))
    return pd.DataFrame(rows)


def selection_frequencies(pipe, col, features, draws):
    counts={method:Counter() for method in (BOOT,CV)}
    denom=Counter()
    for (method,_,_), (record,_,_,_) in draws.items():
        counts[method].update(set(record["descriptors"]))
        denom[method]+=1
    selected=set(common.metadata(col)["selected_features"])
    total=len(draws)
    rows=[]
    for f in features:
        num=sum(bucket[f] for bucket in counts.values())
        rows.append(dict(descriptor=f,count=num,n_fits=total,frequency=num/total,
            frequency_bootstrap=counts[BOOT][f]/denom[BOOT],
            frequency_repeated_cv=counts[CV][f]/denom[CV],
            original_final_selection=f in selected))
    return pd.DataFrame(rows).sort_values(["frequency","descriptor"],ascending=[False,True])


def negative_case(col, method, repeat, scope, r2, fold, draw, table, y, ids, features):
    record,train,test,pred=draw
    i=int(np.argmax(np.abs(pred-y[test])))
    test_row=test[i]
    selected=set(record["descriptors"])
    bounds=outside_range(table.iloc[test_row],table.iloc[train],features,selected)
    return dict(column=col,method=method,repeat=repeat,scope=scope,fold=fold,R2=float(r2),
                compound_id=ids[test_row],observed_min=y[test_row],predicted_min=pred[i],
                abs_error_min=abs(pred[i]-y[test_row]),selected_descriptors="; ".join(sorted(selected)),
                descriptors_outside_training_range=json.dumps(bounds,allow_nan=False),
                n_outside_range=len(bounds),n_selected_outside_range=sum(item["selected"] for item in bounds))


def cv_fold_scores(pipe, col, y, ids, draws, exclude_n29=False):
    eligible = ids != "N29" if exclude_n29 else np.ones(len(y),dtype=bool)
    return pd.DataFrame([
        dict(column=col, method="repeated_cv_fold", repeat=repeat, fold=fold,
             seed=pipe.RANDOM_STATE, **evaluation(pipe,y[test],pred,eligible[test]))
        for (method,repeat,fold),(_,_,test,pred) in draws.items() if method==CV
    ])


def read_diagnostics(col,table,y,ids,draws,features,scores):
    negative, failures = [], []
    counts = Counter()
    for (method,repeat,fold),draw in draws.items():
        record,_,test,pred=draw
        if record.get("status","ok")=="failed":
            counts[(method,"failed")]+=1
            for item in record["nonfinite_details"]:
                failures.append(dict(column=col,method=method,repeat=repeat,fold=fold,seed=record["seed"],
                                     **item))
            continue
        r2=record["r2"]
        if r2<0:
            counts[(method,"negative")]+=1
            scope="bootstrap_draw" if method==BOOT else "outer_fold"
            negative.append(negative_case(col,method,repeat,scope,r2,fold,draw,table,y,ids,features))
    for item in scores[(scores.method==CV)&(scores.r2<0)].itertuples(index=False):
        repeat=item.repeat
        def fold_error(k):
            _,_,test,pred=draws[(CV,repeat,k)]
            return np.abs(pred-y[test]).max()
        worst=max(range(1,t2.FOLDS+1),key=fold_error)
        negative.append(negative_case(col,CV,repeat,"pooled_repeat",item.r2,worst,
                        draws[(CV,repeat,worst)],table,y,ids,features))
    return negative,failures,counts


def statistics(scores, label):
    values=[]
    for method,group in scores.groupby("method",sort=False):
        ok=group[group.status=="ok"]
        row=dict(column=group.column.iloc[0],evaluation=label,method=method,seed=int(group.seed.iloc[0]),
                 n_attempted=len(group),n_estimates=len(ok),n_failed_estimates=len(group)-len(ok),
                 n_negative_R2=int((ok.r2<0).sum()))
        for metric in METRICS:
            items=ok[metric]
            row.update({f"{metric}_mean":items.mean(),f"{metric}_sd":items.std(),
                        f"{metric}_median":items.median(),f"{metric}_p2_5":items.quantile(.025),
                        f"{metric}_p97_5":items.quantile(.975)})
        values.append(row)
    return values


def report_c8(rows, failure_details, failures_by_attempt, sensitivity, fold_stats):
    successes=[row for row in rows if row["column"]==COLUMN]
    reason=Counter(item["reason"] for item in failure_details)
    reason_text="、".join(f"{name}（{count} 个化合物–成员记录）" for name,count in reason.items())
    lines=["## R2-1 C8CE 续跑与十柱 RETENTION_RESAMPLING 补充","",
           f"C8CE 保留前八次 Bootstrap 检查点，完成 100 次 Bootstrap 和 50 个重复 CV 折的尝试。"
           f"发生 {len(failures_by_attempt)} 次非有限预测，原因记录为 {reason_text or '无'}。",
           "主评估中，有任一非有限预测的 Bootstrap 整次不计指标。重复 CV 必须五折全部给出有限预测才计入该次完整 OOF。"
           "N29 敏感性仅在评估时剔除 N29。剔除后其余预测全部有限的尝试参与该版汇总。模型、重采样训练集及权重沿用原设置。",
           "", "| C8CE 评价 | 方法 | 成功/尝试 | R² 均值 ± SD / 中位数 [2.5%, 97.5%] | RMSE | MAE |",
           "|---|---|---:|---|---|---|"]
    for row in successes+sensitivity+fold_stats:
        cells=[]
        for m in METRICS:
            if not row["n_estimates"]:
                cells.append("—")
                continue
            cells.append(f"{row[m+'_mean']:.4g} ± {row[m+'_sd']:.4g} / {row[m+'_median']:.4g} "
                         f"[{row[m+'_p2_5']:.4g}, {row[m+'_p97_5']:.4g}]")
        lines.append(f"| {row['evaluation']} | {row['method']} | {row['n_estimates']}/{row['n_attempted']} | "
                     + " | ".join(cells) + " |")
    lines.extend(["", "描述符频率以所有完成拟合的重采样为分母，集成按每次拟合各成员入选的并集计数。"
                   "R² 小于零的 Bootstrap、单折、整次拼合重复分别标注，诊断追溯到最差化合物所在折的训练范围。",
                   "", "| 柱 | Bootstrap R² < 0 | CV 单折 R² < 0 | CV 整次 R² < 0 | 原入选平均频率 | ≥0.8 个数 | 原入选 <0.5 个数 |",
                   "|---|---:|---:|---:|---:|---:|---:|"])
    for b,cv in zip(rows[::2],rows[1::2]):
        lines.append(f"| {b['column']} | {b['n_negative_R2']} | {cv['n_negative_fits']} | {cv['n_negative_R2']} | "
                     f"{b['original_descriptors_mean_frequency']:.3f} | {b['n_descriptors_frequency_ge_0_8']} | "
                     f"{b['n_original_descriptors_frequency_lt_0_5']} |")
    lines.extend(["", "[十柱汇总](results/detailed_outputs/retention_bootstrap_repeated_cv/summary.csv) · [C8CE 独立失败清单](results/detailed_outputs/retention_bootstrap_repeated_cv/c8ce_failed_resamples.csv) · "
                   "[失败成员和描述符范围](results/detailed_outputs/retention_bootstrap_repeated_cv/c8ce_nonfinite_details.csv) · "
                   "[C8CE 去 N29 敏感性](results/detailed_outputs/retention_bootstrap_repeated_cv/c8ce_without_N29_summary.csv) · "
                   "[负 R² 诊断](results/detailed_outputs/retention_bootstrap_repeated_cv/negative_r2_diagnostics.csv) · [C8CE CV 单折分布](results/detailed_outputs/retention_bootstrap_repeated_cv/c8ce_cv_fold_summary.csv)"])
    common.report_section("RETENTION_RESAMPLING-R2-1","\n".join(lines))


def main():
    run_marker=OUT/COLUMN/"c8ce_checkpoint_run_complete.json"
    assert run_marker.is_file(), "Wait for C8CE checkpoint runner to finish"
    pipe=common.load_pipeline()
    raw=pipe.load_csv(common.TRAIN)
    features=pipe.get_feature_cols(raw,pipe.get_rt_cols(raw))
    rows, all_scores, all_negative, failed = [], [], [], []
    c8_sensitivity=[]
    for col in common.COLS:
        table,y,draws=read_column(pipe,raw,col)
        ids=pipe.get_compound_ids(table)
        scores=performance(pipe,col,y,ids,draws)
        neg,fail,counts=read_diagnostics(col,table,y,ids,draws,features,scores)
        all_scores.append(scores)
        all_negative.extend(neg)
        failed.extend(fail)
        freq=selection_frequencies(pipe,col,features,draws)
        if col==COLUMN:
            pipe._atomic_write_csv(freq,OUT/f"selection_frequency_{col}.csv")
            pipe._atomic_write_csv(scores[scores.status=="ok"].drop(columns="status"),OUT/col/"performance.csv")
            alternative=performance(pipe,col,y,ids,draws,exclude_n29=True)
            pipe._atomic_write_csv(alternative,OUT/"c8ce_without_N29_scores.csv")
            c8_sensitivity=statistics(alternative,"without_N29")
            fold_primary=cv_fold_scores(pipe,col,y,ids,draws)
            fold_sensitivity=cv_fold_scores(pipe,col,y,ids,draws,exclude_n29=True)
            fold_stats=statistics(fold_primary,"main")+statistics(fold_sensitivity,"without_N29")
            pipe._atomic_write_csv(pd.DataFrame(fold_stats),OUT/"c8ce_cv_fold_summary.csv")
            pipe._atomic_write_csv(pd.DataFrame(c8_sensitivity),OUT/"c8ce_without_N29_summary.csv")
        else:
            prior=pd.read_csv(OUT/f"selection_frequency_{col}.csv")
            pd.testing.assert_frame_equal(freq.reset_index(drop=True),prior)
        original=freq[freq.original_final_selection]
        for row in statistics(scores,"main"):
            method=row["method"]
            row.update(n_failed_fits=counts[(method,"failed")],n_negative_fits=counts[(method,"negative")],
                       original_descriptors_mean_frequency=original.frequency.mean(),
                       n_descriptors_frequency_ge_0_8=int((freq.frequency>=.8).sum()),
                       n_original_descriptors_frequency_lt_0_5=int((original.frequency<.5).sum()),
                       descriptors_frequency_ge_0_8=" ".join(freq.loc[freq.frequency>=.8,"descriptor"]))
            rows.append(row)

    failure_table=pd.DataFrame(failed)
    attempts=failure_table.groupby(["column","method","repeat","fold","seed"],as_index=False).agg(
        compound_ids=("compound_id",lambda xs:"; ".join(sorted(set(xs)))),
        reasons=("reason",lambda xs:"; ".join(sorted(set(xs)))),
        n_member_records=("compound_id","size"))
    for field in ["selected_descriptors","descriptors_outside_training_range"]:
        if field in failure_table:
            failure_table[field]=failure_table[field].map(lambda x:json.dumps(x,allow_nan=False) if isinstance(x,list) else "")
    summary=pd.DataFrame(rows)
    joined=pd.concat(all_scores,ignore_index=True)
    for name,df in [("c8ce_nonfinite_details",failure_table),("c8ce_failed_resamples",attempts),
                    ("negative_r2_diagnostics",pd.DataFrame(all_negative)),("summary",summary),
                    ("resampling_evaluation_status",joined)]:
        pipe._atomic_write_csv(df,OUT/f"{name}.csv")
    t2.plot_distributions(joined[joined.status=="ok"])
    report_c8(rows, failed, attempts, c8_sensitivity, fold_stats)
    common.report_section("RETENTION_RESAMPLING-addendum-state", """## RETENTION_RESAMPLING 补充状态

原 C8CE 运行在第 9 次 Bootstrap 退出。R2-1 已从原检查点续跑并记录所有非有限预测。十柱完成后的统计口径及结果见 R2-1 汇总。

[原退出日志](logs/RETENTION_RESAMPLING/C8CE/worker.log) · [续跑日志](logs/RETENTION_RESAMPLING/C8CE/c8ce_resume.log)""")
    marker=dict(common.load_json(run_marker), failed_attempts=len(attempts))
    common.atomic_json(OUT/COLUMN/"complete.json",marker)
    from retention_performance_tables import write_tables
    write_tables()
    common.atomic_json(OUT/"resampling_completion.json",dict(columns=list(common.COLS),failed_attempts=len(attempts)))
    print(summary.loc[summary.column==COLUMN].to_string(index=False))
    print(pd.DataFrame(c8_sensitivity).to_string(index=False))


if __name__=="__main__":
    main()
