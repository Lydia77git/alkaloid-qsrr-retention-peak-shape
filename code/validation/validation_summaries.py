# Manuscript use: Figures 3, 4 and 6; Tables S5, S6 and S9–S16.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.
"""Summarize peak-shape and retention validation from saved results."""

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

VARIANTS = {"a": "原始 p_rel × C_c", "b": "仅 C_c", "c": "共同基线换算"}
POOLED_METRICS = dict(AP="auc_pr", macro_F1="f1_macro", ROC_AUC="auc_roc",
                      balanced_accuracy="balanced_accuracy")
SETS = ("all", "non_gray")


def csv_atomic(df, path):
    temp=path.with_suffix(".csv.tmp")
    df.to_csv(temp, index=False, encoding="utf-8-sig")
    temp.replace(path)


def check_original_ranks(table, path, keys, fields):
    saved = pd.read_csv(path).set_index(keys)
    current = table.set_index(keys).reindex(saved.index)
    np.testing.assert_allclose(current[list(fields)],saved[list(fields)],rtol=0,atol=1e-12)
    rank_col = "rank_global_" + fields[-1]
    np.testing.assert_array_equal(current["rank"],saved[rank_col])


def pooled_rows():
    archive=pd.read_csv(t6.OUT/"shape_original_oof.csv").set_index("column",verify_integrity=True)
    assert set(common.load_json(t6.OUT/"full_complete.json")["columns"])==set(common.COLS)
    source_hash=t6.fingerprint()
    outcomes=[]
    for col in common.COLS:
        out=t6.OUT/"checkpoints"/col
        rows=[common.load_json(p) for p in sorted(out.glob("fold_*.json"))]
        pairs={(x["repeat"],x["fold"]):x for x in rows}
        assert len(rows)==len(pairs)==25
        sample_sets={}
        for repeat in range(1,6):
            folds=[pairs[(repeat,k)] for k in range(1,6)]
            assert all(x["column"]==col and x["input_sha256"]==source_hash for x in folds)
            row_index=np.concatenate([x["test_rows"] for x in folds])
            y=np.concatenate([x["targets"] for x in folds])
            prob=np.concatenate([x["probs"] for x in folds])
            predicted=np.concatenate([np.asarray(x["probs"])>=x["threshold"] for x in folds])
            clean=np.concatenate([x["test_keep_frozen_gray"] for x in folds]).astype(bool)
            assert len(np.unique(row_index))==len(y) and np.isfinite(prob).all()
            original=archive.loc[col]
            for flag,mask,n_expected in (("all",np.ones(len(y),dtype=bool),original.n_all),
                                         ("non_gray",clean,original.n_original_OOF)):
                assert mask.sum()==n_expected
                subset=set(zip(row_index[mask],y[mask]))
                assert sample_sets.setdefault(flag,subset)==subset
                probs=t6.shape.calculate_metrics(y[mask],prob[mask])
                decision=t6.shape.calculate_metrics(y[mask],predicted[mask].astype(float),threshold=.5)
                outcomes.append(dict(column=col,repeat=repeat,evaluation=flag,n=len(y[mask]),
                                     n_high=int(y[mask].sum()),base_rate=float(y[mask].mean()),
                                     AP=probs["auc_pr"],macro_F1=decision["f1_macro"],ROC_AUC=probs["auc_roc"],
                                     balanced_accuracy=decision["balanced_accuracy"]))
    return pd.DataFrame(outcomes),archive


def pool_peak_shape_repeats():
    scores,archive=pooled_rows()
    path=t6.OUT/"shape_nested_cv.csv"
    old=pd.read_csv(path,dtype={"k_original":str}).set_index("column",verify_integrity=True)
    assert set(old.index)==set(common.COLS) and old.n_folds.eq(25).all()
    additions={}
    for col,group in scores.groupby("column",sort=False):
        row={}
        for flag in SETS:
            score=group[group.evaluation==flag]
            assert len(score)==5 and score.base_rate.nunique()==1
            prior=archive.loc[col]
            n_high=int(score.n_high.iloc[0])
            if flag=="all":
                assert n_high==prior.n_high
            row["base_rate_total" if flag=="all" else "base_rate_non_gray"]=score.base_rate.iloc[0]
            row[f"pooled_{flag}_n_high"]=n_high
            row[f"pooled_{flag}_n"]=int(score.n.iloc[0])
            for metric in POOLED_METRICS:
                key=f"pooled_{flag}_{metric}"
                row[f"{key}_mean"]=score[metric].mean()
                row[f"{key}_sd"]=score[metric].std()
                row[f"{key}_defined_repeats"]=int(score[metric].count())
                np.testing.assert_allclose(old.at[col,f"original_{metric}"],prior[metric],rtol=0,atol=1e-13)
        additions[col]=row
    new=pd.DataFrame.from_dict(additions,orient="index").reindex(old.index)
    updated=old.drop(columns=old.columns.intersection(new.columns)).join(new,validate="one_to_one")
    csv_atomic(updated.reset_index(),path)
    csv_atomic(scores,t6.OUT/"shape_nested_cv_pooled_repeats.csv")
    lines=["## ALTERNATIVE-2 PEAK_NESTED 每次重复拼合的 OOF 指标","",
           "同一次重复的五个外层测试折各提供一次预测。AP 与 ROC AUC 直接使用拼合后的原始概率。"
           "宏 F1 与平衡准确率使用各样本所在折的已选阈值给出的分类结果。"
           "两套评价分别为全测试集和原灰区定义下的子集。下表为五次重复平均值 ± 样本 SD。",
           "", "原 OOF 对照来自models/peak_shape/model_comparison_reliability.csv。"
           "该对照覆盖原去灰区样本。表中的高拖尾比例为所列评估集合的 AP 随机基线。逐柱 CSV 保留全部原有折均值与范围。"]
    labels=("全测试集","去灰区")
    metrics=list(POOLED_METRICS)
    for flag,title in zip(SETS,labels):
        lines.extend(["",f"### {title}","",
                      "| 柱 | n | 高拖尾比例 | 原 OOF AP / 宏 F1 / AUC / 平衡准确率 | 拼合 AP | 拼合宏 F1 | 拼合 ROC AUC | 拼合平衡准确率 |",
                      "|---|---:|---:|---|---:|---:|---:|---:|"])
        for col,r in updated.iterrows():
            orig=" / ".join(f"{r['original_'+m]:.3f}" for m in metrics)
            pooled=" | ".join(f"{r[f'pooled_{flag}_{m}_mean']:.3f} ± {r[f'pooled_{flag}_{m}_sd']:.3f}" for m in metrics)
            base=r["base_rate_total" if flag=="all" else "base_rate_non_gray"]
            lines.append(f"| {col} | {int(r[f'pooled_{flag}_n'])} | {base:.3f} | {orig} | {pooled} |")
    lines.extend(["","[逐柱指标](results/detailed_outputs/peak_shape_nested_cv/shape_nested_cv.csv) · [逐重复指标](results/detailed_outputs/peak_shape_nested_cv/shape_nested_cv_pooled_repeats.csv)"])
    common.report_section("ALTERNATIVE-2","\n".join(lines))
    print(f"ALTERNATIVE-2 pooled {len(scores)} estimates across {len(updated)} columns.",flush=True)


def resampling_overview():
    out=common.RESULTS/"retention_bootstrap_repeated_cv"
    primary=pd.read_csv(out/"summary.csv")
    alternative=pd.read_csv(out/"c8ce_without_N29_summary.csv")
    summary=pd.concat([primary,alternative],ignore_index=True).set_index(
        ["column","evaluation","method"],verify_integrity=True)
    assert len(primary)==20 and len(alternative)==2
    lines=["## ALTERNATIVE-3 RETENTION_RESAMPLING 十柱汇总","",
           "Bootstrap 区间为有效袋外重采样的经验 2.5–97.5 百分位。重复五折统计以五折全部有效的拼合 OOF 重复为单位。"
           "C8CE 的 N29 敏感性只在评估时排除 N29。",
           "", "| 柱 | 口径 | Bootstrap 有效次数 | Bootstrap R² 中位数 [2.5%, 97.5%] | Bootstrap RMSE 中位数（min） | 重复五折有效次数 | 重复五折 R² 均值 ± SD |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for col in common.COLS:
        for variant in ("main","without_N29") if col=="C8CE" else ("main",):
            b=summary.loc[(col,variant,"bootstrap")]
            cv=summary.loc[(col,variant,"repeated_cv")]
            cv_text = f"{cv.r2_mean:.4f} ± {cv.r2_sd:.4f}" if cv.n_estimates else "—"
            tag="主分析" if variant=="main" else "评估排除 N29"
            lines.append(f"| {col} | {tag} | {int(b.n_estimates)}/{int(b.n_attempted)} | "
                         f"{b.r2_median:.4f} [{b.r2_p2_5:.4f}, {b.r2_p97_5:.4f}] | {b.rmse_median:.4f} | "
                         f"{int(cv.n_estimates)}/{int(cv.n_attempted)} | {cv_text} |")
    lines.extend(["","[主分析数据](results/detailed_outputs/retention_bootstrap_repeated_cv/summary.csv) · [C8CE 去 N29 数据](results/detailed_outputs/retention_bootstrap_repeated_cv/c8ce_without_N29_summary.csv)"])
    common.report_section("ALTERNATIVE-3","\n".join(lines))
    print("ALTERNATIVE-3 wrote ten main rows and C8CE's N29 sensitivity row.",flush=True)


if __name__=="__main__":
    checkpoint_dirs = (t6.OUT / "checkpoints" / col for col in common.COLS)
    if all(len(list(directory.glob("fold_*.json"))) == 25 for directory in checkpoint_dirs):
        pool_peak_shape_repeats()
    else:
        print("Using deposited pooled peak-shape summaries. Rerun nested CV to recreate its fold-level predictions.")
    resampling_overview()
