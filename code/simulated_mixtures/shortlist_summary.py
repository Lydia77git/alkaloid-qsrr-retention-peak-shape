# Manuscript use: Figure 6; Tables S7 and S8.
# Inputs: saved RT predictions, observed RT and scoring parameters. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: 20261130 (random mixtures) or 20261201 (sensitivity). Typical runtime: about 19–20 minutes per full analysis.
"""Verify round 8 and put the post hoc decisions at the start of the report."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

from pathlib import Path

from PIL import Image
import numpy as np
import pandas as pd
from scipy.stats import linregress, spearmanr

import paths as common
from shortlist_application_diagnostics import md_table
from shortlist_rules import OUT, KEYS, SIZES


def read(name):
    return pd.read_csv(OUT / name)


def verify_hierarchy():
    raw = read("hierarchy_pseudo_draw_results.csv")
    assert len(raw) == 70000 and not raw.duplicated(KEYS+["rule"]).any()
    assert raw.groupby(KEYS+["rule"]).size().eq(1).all()
    for k, n in SIZES.items():
        assert raw.loc[raw.rule.eq(f"H{k}"), "candidate_n"].eq(n).all()
    assert raw.first_choice_regret.ge(0).all() and raw.candidate_set_regret.le(raw.first_choice_regret).all()
    assert raw.loc[raw.hit, "candidate_set_regret"].eq(0).all()
    actual = raw.query("rule == 'U5'").set_index(KEYS, verify_integrity=True).hit
    for folder in ("simulated_mixtures", "mixture_sensitivity"):
        source = pd.read_csv(common.RESULTS / folder / "pseudo_draw_metrics.csv")
        if folder == "simulated_mixtures":
            source = source[source.method.isin(["main","amplified"])].assign(sampling="random")
        expected = source.set_index(KEYS, verify_integrity=True).Integrated2D_B_top5_hit.astype(bool)
        pd.testing.assert_series_equal(actual.loc[expected.index], expected, check_names=False)
    summary = read("hierarchy_pseudo_summary.csv")
    assert len(summary)==70 and summary.draws.eq(1000).all()
    checks = read("hierarchy_adoption_checks.csv")
    assert len(checks)==15
    assert checks.both.equals(checks.H_hit.gt(checks.U_hit) & checks.H_first_regret.lt(checks.U_first_regret))
    decision = common.load_json(OUT / "hierarchy_decision.json")
    passes = checks.groupby("k").both.sum().to_dict()
    assert {str(k): v for k,v in passes.items()} == decision["n10_conditions_improving_both"]
    assert decision["adopted"] == next((f"H{k}" for k,v in passes.items() if v>=4), "U5")
    return decision


def verify_shape():
    dispersion = read("Tf_dispersion_and_AUC.csv")
    test = read("AUC_dispersion_spearman.csv")
    assert len(dispersion)==10 and len(test)==6
    for row in test.itertuples():
        data = dispersion if row.scope=="all" else dispersion[dispersion.injection_volume_uL.eq(3)]
        assert len(data)==row.n_columns
        np.testing.assert_allclose(row.rho, spearmanr(data.pooled_ROC_AUC, data[row.metric]).statistic, atol=1e-12)
    confusion = read("application_Tf_group_confusion.csv")
    np.testing.assert_array_equal(confusion[["TN","FP","FN","TP"]].sum(), [13,6,3,5])
    with Image.open(OUT/"AUC_vs_Tf_Q90_minus_median.png") as im:
        assert im.format=="PNG" and np.isclose(im.info["dpi"][0], 300, atol=.1)
        im.verify()
    calib = read("S_training_calibration.csv").set_index(["column","n"], verify_integrity=True)
    draws = read("S_training_draws.csv")
    scores = read("S_application_column_shape_scores.csv")
    cc = scores.set_index("Column").C_c
    for (col,n), group in draws.groupby(["column","n"]):
        y = calib.loc[(col,n)]
        assert len(group)==1000 and group.compound_ids.str.split().map(lambda x: len(set(x))).eq(n).all()
        np.testing.assert_allclose([y.rho_C,y.beta_c,y.intercept], [
            spearmanr(group.R_draw,group.C_draw).statistic,
            linregress(group.R_draw,group.C_draw/cc[col]).slope,
            linregress(group.R_draw,group.C_draw/cc[col]).intercept], atol=1e-12)
    verdict = common.load_json(OUT/"S_decision.json")
    medians = calib.groupby("n").rho_C.median()
    np.testing.assert_allclose([verdict["rho_medians"][str(i)] for i in (10,18)],medians,atol=1e-12)
    beta = calib.xs(18,level="n").beta_c.mean()
    np.testing.assert_allclose(beta,verdict["beta"],atol=1e-12)
    assert verdict["adopted"]==("S" if medians.ge(.30).all() and beta>0 else "B")
    assert scores.loc[~scores.gate,"R_c"].eq(1).all()
    np.testing.assert_allclose(scores.C_S, (scores.C_c*(1+beta*(scores.R_c-1))).clip(.5,2))
    for kind, n, result, q, base in (("single",7,"ICRS","PQS_S","CSS"),("pairs",21,"Integrated2D","PairPQS_S","TOSS")):
        table = read(f"S_vs_B_application_{kind}_three_layers.csv")
        prior = pd.read_csv(common.RESULTS / "simulated_mixtures" / f"application_{kind}_three_layers.csv")
        pd.testing.assert_frame_equal(table[prior.columns], prior)
        assert len(table)==n
        for layer in "ABC":
            np.testing.assert_allclose(table[f"{result}_S_{layer}"], .5*(table[f"{base}_{layer}"]+table[q]), atol=1e-12)
    return verdict


def report_decisions(hierarchy, shape):
    outcome = hierarchy["adopted"]
    passes = hierarchy["n10_conditions_improving_both"]
    lines = ["## 第八轮正文规则判定（post hoc）", "",
             f"- **候选生成保留 {outcome}。**" if outcome=="U5" else f"- **候选生成采用 {outcome}。**"]
    lines[-1] += (f" n=10 五种条件中，H3、H4、H5 同时改善命中率和首选平均遗憾的次数"
                  f"分别为 {passes['3']}、{passes['4']}、{passes['5']}，采用门槛为至少 4 次。")
    lines.extend([f"- **峰形打分采用 {shape['adopted']}。** "
                  f"闸门三柱训练校准的 ρ 中位数在 n=10、n=18 下分别为 {shape['rho_medians']['10']:.4f}、"
                  f"{shape['rho_medians']['18']:.4f}，主口径 β 为 {shape['beta']:.4f}。"
                  "采用门槛为两个 ρ 中位数均 ≥0.30 且 β>0。", "",
                  "SIMULATION-3 的预设论点判定沿用原结果。本轮规则及实样对照属于事后分析，"
                  "并附有独立的 [SI 草稿](results/detailed_outputs/shortlist_rules/shortlist_notes.md)。"])
    common.report_section("SHORTLIST-decisions", "\n".join(lines))
    path = common.ROOT / "analysis_output/analysis_notes.md"
    report = path.read_text(encoding="utf-8-sig")
    key, end = "<!-- SHORTLIST-decisions:start -->", "<!-- SHORTLIST-decisions:end -->"
    start, tail = report.split(key,1)
    body, remainder = tail.split(end,1)
    cleaned = start.rstrip() + "\n\n" + remainder.lstrip("\n")
    insert_after = "<!-- SIMULATION-3:end -->"
    head, rest = cleaned.split(insert_after,1)
    updated = head + insert_after + "\n\n" + key + body + end + "\n\n" + rest.lstrip("\n")
    temp = path.with_suffix(".md.tmp")
    temp.write_text(updated.rstrip()+"\n",encoding="utf-8")
    temp.replace(path)


def supporting_information(hierarchy, shape):
    passes = hierarchy["n10_conditions_improving_both"]
    assoc = read("AUC_dispersion_spearman.csv")
    tf = read("application_Tf_group_confusion.csv")
    b = read("B_application_shortlists.csv")[["rule", "candidate_n", "preferred", "preferred_C_rank", "hit",
                                             "first_choice_regret", "candidate_set_regret"]]
    s = read("S_application_shortlists.csv")[b.columns]
    calib = read("S_training_calibration.csv")[["column", "n", "rho_C", "beta_c", "rho_mean_Tf"]]
    lines = ["# Round 8 post hoc analyses", "",
             "The prespecified SIMULATION decisions are retained. The analyses below were added after that evaluation.",
             "", "## Hierarchical shortlist (post hoc)", "",
             "The hierarchical rules restricted pairing to the k columns with the highest predicted ICRS_B. "
             "The unrestricted comparators had the same number of pairs. "
             f"H3, H4, and H5 simultaneously improved hit rate and mean first-choice regret in "
             f"{passes['3']}, {passes['4']}, and {passes['5']} of five conditions at n=10, respectively. "
             f"The adoption criterion required at least four improvements. The resulting shortlist rule was {hierarchy['adopted']}.",
             "", *md_table(b,list(b.columns)), "",
             "[Pseudo-sample summary](hierarchy_pseudo_summary.csv) · [Adoption comparisons](hierarchy_adoption_checks.csv) · "
             "[Application candidate lists under B](B_application_shortlists.csv)",
             "", "## Predictability and tailing-factor dispersion (post hoc)", "",
             "ROC AUC was computed over the pooled outer-test predictions within each repeat and averaged over five repeats. "
             "The associations below use Spearman rank correlations across columns.",
             "", *md_table(assoc,list(assoc.columns)), "",
             "The application confusion counts use the frozen probability threshold and the recorded usable Tf values. "
             "Measured high tailing was defined as Tf above the column Q70.", "", *md_table(tf,list(tf.columns)), "",
             "[Dispersion and classifier results](Tf_dispersion_and_AUC.csv) · "
             "[AUC scatter plot](AUC_vs_Tf_Q90_minus_median.png) · [Application records](application_Tf_records.csv)",
             "", "## Structure-adjusted peak-shape score S (post hoc)", "",
             "C18HD, C8CE, and NBA passed the pooled AUC gate. Their training probabilities were averaged per compound across "
             "the five outer-validation repeats. The adjustment strength was calibrated on training-only subsamples.",
             "", *md_table(calib,list(calib.columns)), "",
             f"Median Spearman correlations across the three columns were {shape['rho_medians']['10']:.4f} and "
             f"{shape['rho_medians']['18']:.4f} at n=10 and n=18, respectively. The mean n=18 slope was "
             f"{shape['beta']:.4f}. The adoption rule selected {shape['adopted']}.",
             "", *md_table(s,list(s.columns)), "",
             "[Peak-shape scores](S_application_column_shape_scores.csv) · "
             "[Single-column three-layer comparison](S_vs_B_application_single_three_layers.csv) · "
             "[Pair three-layer comparison](S_vs_B_application_pairs_three_layers.csv) · "
             "[Application candidate lists under S](S_application_shortlists.csv)"]
    (OUT/"shortlist_notes.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    hierarchy = verify_hierarchy()
    shape = verify_shape()
    report_decisions(hierarchy,shape)
    supporting_information(hierarchy,shape)
    print("Verified 70,000 rows, exact saved U5 hit agreement, SHORTLIST-2 diagnostics, S weights and report decisions.",flush=True)


if __name__ == "__main__":
    main()
