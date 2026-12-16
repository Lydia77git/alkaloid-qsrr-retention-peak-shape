# Manuscript use: Figures 3, 4 and 6; Tables S5, S6 and S9–S16. Post hoc.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.
"""Post hoc peak-shape diagnostics and the prespecified structure adjustment."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

import paths as common

common.single_thread_env()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress, spearmanr

import peak_shape_nested_cv as t6
from shortlist_application_diagnostics import md_table
from shortlist_rules import OUT, PROTOCOL, application, saved_application
from rule_b_and_three_layers import COLUMNS, PAIRS, csv_atomic
from peak_area_analysis import COLUMN_RISK, R2, CLASSIFIER_INPUTS

SEED = 20261201
GATED = ("C18HD", "C8CE", "NBA")
AUC_GATE = 0.75
RHO_GATE = 0.30
DRAW_COUNT = 1000
SIZES = (10, 18)
WEIGHT_COLS = ["severity_weight_median", "severity_weight_q75", "severity_weight_q90"]
REF_COLS = ["group_median_tf", "group_q75_tf", "group_q90_tf"]
ORIGINAL = t6.FROZEN / "column_label_and_severity_info.csv"
LABELS = ["IQR", "Q70_minus_median", "Q90_minus_median"]


def inputs():
    cfg, training, _, _, _ = t6.inputs()
    frozen = pd.read_csv(ORIGINAL).set_index("column_short", verify_integrity=True).loc[list(common.COLS)]
    pooled = pd.read_csv(t6.OUT / "shape_nested_cv.csv").set_index("column", verify_integrity=True)
    auc = pooled.pooled_all_ROC_AUC_mean.reindex(frozen.index)
    assert tuple(auc.index[auc.ge(AUC_GATE)]) == GATED
    assert (pooled.loc[frozen.index, "pooled_all_ROC_AUC_defined_repeats"] == 5).all()
    return cfg, training, frozen, pooled


def dispersion(training, frozen, pooled):
    rows = []
    for col, archived in frozen.iterrows():
        tf = pd.to_numeric(training[archived.column], errors="raise").dropna()
        q25, med, q70, q75, q90 = tf.quantile([.25, .5, .70, .75, .90])
        np.testing.assert_allclose([q25, med, q70, q75, q90], archived[
            ["q25_tf", "median_tf", "label_threshold_tf", "q75_tf", "q90_tf"]].to_numpy(dtype=float),
            rtol=0, atol=1e-12)
        cv = pooled.loc[col]
        assert len(tf) == archived.n_tf == cv.pooled_all_n
        rows.append(dict(column=col, injection_volume_uL=archived.injection_volume_uL, n=len(tf),
                         median=med, Q70=q70, Q90=q90, IQR=q75-q25, Q70_minus_median=q70-med,
                         Q90_minus_median=q90-med, pooled_ROC_AUC=cv.pooled_all_ROC_AUC_mean,
                         pooled_AP=cv.pooled_all_AP_mean, base_rate=cv.base_rate_total,
                         AP_minus_base_rate=cv.pooled_all_AP_mean-cv.base_rate_total))
    frame = pd.DataFrame(rows)
    csv_atomic(frame, OUT / "Tf_dispersion_and_AUC.csv")
    correlations = []
    for scope, data in [("all", frame), ("non_HILIC", frame[frame.injection_volume_uL.eq(3)])]:
        for metric in LABELS:
            correlations.append(dict(scope=scope, n_columns=len(data), metric=metric,
                                     rho=spearmanr(data.pooled_ROC_AUC, data[metric]).statistic))
    correlations = pd.DataFrame(correlations)
    csv_atomic(correlations, OUT / "AUC_dispersion_spearman.csv")
    return frame, correlations


def plot_auc(frame):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": .75}):
        fig, ax = plt.subplots(figsize=(5.2, 4.15), layout="constrained")
        for volume, color, marker in [(1, "#3b687c", "o"), (3, "#a35039", "^")]:
            data = frame[frame.injection_volume_uL.eq(volume)]
            ax.scatter(data.Q90_minus_median, data.pooled_ROC_AUC, c=color, marker=marker,
                       s=38, label=f"{volume} µL", edgecolors="white", linewidth=.45, zorder=3)
        offsets = {"C18HD": (-6, -14), "C18HCE": (4, -10), "HSCX": (5, -3),
                   "CYS": (3, -11), "XAmide": (4, 4), "SILICA": (-6, -13),
                   "C8CE": (6, -9), "NBA": (4, 4), "PHPCE": (4, -4), "FC8HL": (-8, 7)}
        for item in frame.itertuples():
            offset = offsets[item.column]
            ax.annotate(item.column, (item.Q90_minus_median, item.pooled_ROC_AUC), xytext=offset,
                        textcoords="offset points", fontsize=8, ha="right" if offset[0] < 0 else "left")
        ax.axhline(.5, color="#888888", linewidth=.7, linestyle="--", zorder=1)
        ax.set(xlabel="Training tailing factor, Q90 − median", ylabel="Pooled outer-test ROC AUC")
        ax.margins(x=.12, y=.14)
        ax.legend(frameon=False)
        fig.savefig(OUT / "AUC_vs_Tf_Q90_minus_median.png", dpi=300)
        plt.close(fig)


def pooled_confusion(frozen):
    sample = pd.read_csv(common.RESULTS / "observed_tailing/usable_Tf_compounds.csv")
    status = pd.read_csv(common.ROOT / "data/measured_matrix.csv").query("Tf_usable == 'yes'")
    assert set(zip(sample.column, sample.compound_id)) == set(zip(status.column, status.compound_id))
    np.testing.assert_allclose(sample.Q70_Tf, sample.column.map(frozen.label_threshold_tf), atol=1e-12)
    assert sample.observed_high.equals(sample.Tf_measured.gt(sample.Q70_Tf))
    assert sample.predicted_high.equals(sample.p_rel_selected_raw.ge(sample.frozen_decision_threshold))
    sample["group"] = np.where(sample.column.isin(GATED), "AUC ≥ 0.75", "Other columns")
    sample = sample.sort_values(["column", "compound_id"])
    csv_atomic(sample, OUT / "application_Tf_records.csv")
    rows = []
    for group, data in sample.groupby("group"):
        y, p = data.observed_high, data.predicted_high
        rows.append(dict(group=group, n=len(data), TN=int((~y & ~p).sum()), FP=int((~y & p).sum()),
                         FN=int((y & ~p).sum()), TP=int((y & p).sum())))
    confusion = pd.DataFrame(rows)
    assert len(sample) == confusion.n.sum() == 27
    csv_atomic(confusion, OUT / "application_Tf_group_confusion.csv")
    return sample, confusion


def repeatability(disp):
    paths = sorted(common.ROOT.rglob("Tf_repeatability.csv"))
    if not paths:
        return "工作区未提供 Tf_repeatability.csv，按任务约定跳过重复进样对照。"
    path, = paths
    frame = pd.read_csv(path)
    assert not frame.duplicated(["column", "compound_id", "replicate"]).any()
    stats = frame.groupby(["column", "compound_id"]).Tf.agg(n="count", sd="std").reset_index().query("n >= 2")
    stats["sq"] = (stats.n-1)*stats.sd**2
    pooled = stats.assign(df=stats.n-1).groupby("column").agg(compounds=("n", "size"), df=("df", "sum"), sq=("sq", "sum"))
    pooled["repeatability_SD"] = np.sqrt(pooled.sq/pooled.df)
    result = disp[["column", "Q70_minus_median"]].join(pooled.drop(columns="sq"), on="column")
    csv_atomic(result, OUT / "Tf_repeatability_by_column.csv")
    return "重复性 SD 由同一化合物内重复进样方差按自由度合并。[重复性对照](results/detailed_outputs/shortlist_rules/Tf_repeatability_by_column.csv)"


def peak_shape_validation_diagnostics(training, frozen, pooled):
    frame, correlations = dispersion(training, frozen, pooled)
    sample, confusion = pooled_confusion(frozen)
    plot_auc(frame)
    fields = ["column", "compound_id", "p_rel_selected_raw", "frozen_decision_threshold", "Tf_measured",
              "Q70_Tf", "observed_high", "predicted_high"]
    lines = ["## SHORTLIST-2 峰形分类器可预测性与拖尾离散度（post hoc）", "",
             "ROC AUC 与 AP 取 ALTERNATIVE-2 每次拼合五折的全测试集指标，再取五次重复的均值。AP 增量减去同一"
             "全测试集的高拖尾比例。相关为描述性 Spearman ρ。", "", *md_table(frame, list(frame.columns)),
             "", *md_table(correlations, list(correlations.columns)),
             "", "### 实样可用 Tf", "",
             "实测高拖尾定义为 Tf 严格高于冻结 Q70，预测高拖尾定义为原始概率达到冻结决策阈值。",
             "", *md_table(sample, fields), "", *md_table(confusion, list(confusion.columns)),
             "", repeatability(frame), "",
             "[散点图](results/detailed_outputs/shortlist_rules/AUC_vs_Tf_Q90_minus_median.png) · "
             "[训练集离散度](results/detailed_outputs/shortlist_rules/Tf_dispersion_and_AUC.csv) · [相关](results/detailed_outputs/shortlist_rules/AUC_dispersion_spearman.csv) · "
             "[实样明细](results/detailed_outputs/shortlist_rules/application_Tf_records.csv) · [分组混淆](results/detailed_outputs/shortlist_rules/application_Tf_group_confusion.csv)"]
    common.report_section("SHORTLIST-2", "\n".join(lines))


def probability_rows(col, training, archived):
    id_col = t6.shape.find_id_col(training)
    tf = training[archived.column].dropna()
    directory = t6.OUT / "checkpoints" / col
    records = [common.load_json(path) for path in sorted(directory.glob("fold_*.json"))]
    assert len(records) == 25 and {(row["repeat"], row["fold"]) for row in records} == {
        (i, j) for i in range(1, 6) for j in range(1, 6)}
    hash_ = t6.fingerprint()
    frames = []
    for row in records:
        assert row["column"] == col and row["input_sha256"] == hash_
        ids = row["test_rows"]
        np.testing.assert_array_equal(training.loc[ids, id_col].astype(str), row["test_ids"])
        np.testing.assert_array_equal(tf.loc[ids].gt(archived.label_threshold_tf), row["targets"])
        frames.append(pd.Series(row["probs"], index=ids, name=row["repeat"]))
    long = pd.concat(frames, keys=[series.name for series in frames], names=["repeat", "row"])
    assert not long.index.has_duplicates and len(long) == 5*len(tf) and long.between(0,1).all()
    probs = long.unstack("repeat").loc[tf.index]
    assert probs.notna().all().all()
    return pd.DataFrame(dict(compound_id=training.loc[tf.index, id_col], column=col, Tf=tf,
                             mean_T6_outer_probability=probs.mean(axis=1)))


def calibrate(cfg, training, frozen):
    probabilities = OUT / "rule_s_outer_probabilities.csv"
    if all(len(list((t6.OUT / "checkpoints" / col).glob("fold_*.json"))) == 25 for col in GATED):
        data = pd.concat([probability_rows(col, training, frozen.loc[col]) for col in GATED], ignore_index=True)
        csv_atomic(data, probabilities)
    else:
        data = pd.read_csv(probabilities)
    rng = np.random.default_rng(SEED)
    outcomes, draws = [], []
    for col in GATED:
        f = frozen.loc[col]
        group = data[data.column.eq(col)]
        probability = group.mean_T6_outer_probability.to_numpy()
        tf = group.Tf.to_numpy()
        assert len(tf) == f.n_tf
        coefficients = f[WEIGHT_COLS].to_numpy(dtype=float) / f[REF_COLS].to_numpy(dtype=float)
        raw_c = np.quantile(tf, [.5, .75, .9]) @ coefficients
        np.testing.assert_allclose(raw_c, f.severity_factor_raw, atol=1e-12)
        bounds = cfg.severity_clip_min, cfg.severity_clip_max
        np.testing.assert_allclose(np.clip(raw_c, *bounds), f.severity_factor, atol=1e-12)
        for n in SIZES:
            selection = np.stack([rng.choice(len(tf), n, replace=False) for _ in range(DRAW_COUNT)])
            r = probability[selection].mean(axis=1)/probability.mean()
            sampled = tf[selection]
            c = np.clip(np.quantile(sampled, [.5, .75, .9], axis=1).T @ coefficients, *bounds)
            alt = sampled.mean(axis=1)/tf.mean()
            fit = linregress(r, c/f.severity_factor)
            alt_fit = linregress(r, alt/f.severity_factor)
            outcomes.append(dict(column=col, n=n, draws=DRAW_COUNT, rho_C=spearmanr(r,c).statistic,
                beta_c=fit.slope, intercept=fit.intercept, rho_mean_Tf=spearmanr(r,alt).statistic,
                beta_mean_Tf_div_C_c=alt_fit.slope, intercept_mean_Tf_div_C_c=alt_fit.intercept,
                beta_mean_Tf_unscaled=linregress(r,alt).slope))
            for i, ids in enumerate(selection):
                draws.append(dict(column=col, n=n, draw=i+1, R_draw=r[i], C_draw=c[i], Tf_mean_ratio=alt[i],
                                  compound_ids=" ".join(group.compound_id.iloc[ids])))
    frame = pd.DataFrame(outcomes)
    csv_atomic(frame, OUT / "S_training_calibration.csv")
    csv_atomic(pd.DataFrame(draws), OUT / "S_training_draws.csv")
    medians = frame.groupby("n").rho_C.median()
    beta = float(frame.loc[frame.n.eq(18), "beta_c"].mean())
    verdict = "S" if medians.ge(RHO_GATE).all() and beta > 0 else "B"
    common.atomic_json(OUT / "S_decision.json", dict(adopted=verdict, beta=beta, rho_threshold=RHO_GATE,
                       rho_medians={str(k): float(v) for k,v in medians.items()}))
    return frame, medians, beta, verdict


def application_scores(frozen, beta, pooled):
    risk = pd.read_csv(R2 / COLUMN_RISK).set_index("column_short", verify_integrity=True)
    oof = pd.read_csv(CLASSIFIER_INPUTS / "frozen_classifiers_oof_probability_summary.csv").set_index("column")
    result = frozen[["severity_factor", "injection_volume_uL"]].rename(columns={"severity_factor":"C_c"}).copy()
    result["pooled_ROC_AUC"] = pooled.pooled_all_ROC_AUC_mean
    result["weighted_frozen_raw_probability"] = risk.weighted_mean_p_rel_selected_raw
    result["original_OOF_probability_mean"] = oof.original_oof_probability_mean
    result["gate"] = result.pooled_ROC_AUC.ge(AUC_GATE)
    result["R_c"] = (result.weighted_frozen_raw_probability / result.original_OOF_probability_mean).where(result.gate, 1.)
    assert result.R_c.notna().all()
    result["C_S"] = (result.C_c * (1 + beta*(result.R_c - 1))).clip(.5, 2.)
    result["PQS_S"] = 1-(result.C_S-.5)/1.5
    result["PQS_B"] = 1-(result.C_c-.5)/1.5
    result = result.rename_axis("Column").reset_index()
    csv_atomic(result, OUT / "S_application_column_shape_scores.csv")
    q = result.set_index("Column").PQS_S
    single, pair = saved_application()
    single["PQS_S"] = single.Column.map(q)
    p, z = pair.Column_1.map(q), pair.Column_2.map(q)
    pair["PairPQS_S"] = .5*(p+z)/2 + .5*np.minimum(p,z)
    for layer in "ABC":
        a, b = f"ICRS_S_{layer}", f"Integrated2D_S_{layer}"
        single[a] = .5*(single[f"CSS_{layer}"]+single.PQS_S)
        pair[b] = .5*(pair[f"TOSS_{layer}"]+pair.PairPQS_S)
        single[f"rank_scheme_S_{layer}"] = single[a].rank(ascending=False, method="min").astype(int)
        pair[f"rank_scheme_S_{layer}"] = pair[b].rank(ascending=False, method="min").astype(int)
    csv_atomic(single, OUT / "S_vs_B_application_single_three_layers.csv")
    csv_atomic(pair, OUT / "S_vs_B_application_pairs_three_layers.csv")
    app = application(single, pair, "S", ("U5", "H3", "H4", "H5"))
    csv_atomic(app, OUT / "S_application_shortlists.csv")
    return result, single, pair, app


def rule_s_calibration(cfg, training, frozen, pooled):
    protocol = OUT / "decision_protocol.txt"
    if protocol.is_file():
        assert protocol.read_text(encoding="utf-8") == PROTOCOL
    frame, med, beta, verdict = calibrate(cfg, training, frozen)
    shape, single, pair, app = application_scores(frozen, beta, pooled)
    lines = ["## SHORTLIST-3 结构校正峰形规则 S（post hoc）", "",
             "C18HD、C8CE、NBA 通过全测试集 ROC AUC 闸门。训练概率为五次 PEAK_NESTED 重复的逐化合物外层概率平均，"
             "保留全测试集。按种子 20261201 在各柱有 Tf 的化合物中无放回抽样，n=10、18 各 1,000 次。"
             "C_draw 采用原组合并分位数、0.2/0.3/0.5 权重和原 0.5–2.0 截断。每柱每个 n 的 ρ 由 1,000 对抽样值求得。"
             "均值替代项同时提供按字面替换后除以 C_c 的斜率和直接以均值比作响应的斜率。", "",
             *md_table(frame, list(frame.columns)), "",
             f"三柱 ρ 中位数为 n=10 **{med.loc[10]:.4f}**、n=18 **{med.loc[18]:.4f}**。"
             f"n=18 平均斜率 β = **{beta:.4f}**。正文打分采用 **{verdict}**。", "",
             "实样分母为 CLASSIFIER_INPUTS 已保存的原 OOF 概率均值，分子为更正面积下的冻结原始概率加权均值。", "",
             *md_table(shape, ["Column", "gate", "C_c", "R_c", "C_S", "PQS_S", "PQS_B"]), "",
             "### S 下的实样 A 层短名单与 C 层核对", "", *md_table(app,list(app.columns)), "",
             "[单柱并列表](results/detailed_outputs/shortlist_rules/S_vs_B_application_single_three_layers.csv) · "
             "[二维并列表](results/detailed_outputs/shortlist_rules/S_vs_B_application_pairs_three_layers.csv) · "
             "[逐柱峰形分](results/detailed_outputs/shortlist_rules/S_application_column_shape_scores.csv) · "
             "[训练校准](results/detailed_outputs/shortlist_rules/S_training_calibration.csv) · [实样候选集](results/detailed_outputs/shortlist_rules/S_application_shortlists.csv)"]
    common.report_section("SHORTLIST-3", "\n".join(lines))
    print(f"SHORTLIST-3 beta={beta:.6f}; median rhos={med.to_dict()}; adopt {verdict}", flush=True)


def main():
    cfg, training, frozen, pooled = inputs()
    peak_shape_validation_diagnostics(training, frozen, pooled)
    rule_s_calibration(cfg, training, frozen, pooled)


if __name__ == "__main__":
    main()
