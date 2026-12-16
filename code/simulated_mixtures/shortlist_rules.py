# Manuscript use: Figure 6; Tables S7 and S8. Post hoc.
# Inputs: saved RT predictions, observed RT and scoring parameters. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: 20261130 (random mixtures) or 20261201 (sensitivity). Typical runtime: about 19–20 minutes per full analysis.
"""Compare hierarchical and unrestricted shortlists on the saved SIMULATION/SENSITIVITY draws."""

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

import simulated_mixtures as r6
import mixture_sensitivity as r7
from shortlist_application_diagnostics import md_table

OUT = common.RESULTS / "shortlist_rules"
SIMULATION, SENSITIVITY = r6.OUT, r7.OUT
PAIRS = list(r6.PAIR_INDEX)
PAIR_NAMES = [" × ".join(pair) for pair in PAIRS]
COLUMNS = list(r6.COLUMNS)
GROUPS = ["sampling", "method", "n"]
CONDITIONS = [("random", "main"), ("random", "amplified"), ("random", "new_amplified"),
              ("clustered", "main"), ("clustered", "new_amplified")]
SIZES = {3: 3, 4: 6, 5: 10}
RULES = ("U5", "H3", "H4", "H5", "U3", "U6", "U10")
KEYS = [*GROUPS, "draw"]
PROTOCOL = (
    "Post hoc SHORTLIST-1 adoption gate fixed before scoring. For n=10, Hk must have strictly greater candidate "
    "hit rate and strictly smaller mean first-choice regret than the equal-sized Uk in the same condition, "
    "in at least four of five conditions. Select the smallest qualifying k; otherwise retain U5 in the main text. "
    "Use the canonical v4 column and pair order for exact ties.\n"
    "Post hoc SHORTLIST-3 adoption gate fixed before scoring. Compute one Spearman rho across the 1,000 draw pairs "
    "per gated column and sample size. For each sample size take the median of the three column-specific rhos. "
    "Both medians must be at least 0.30, and beta (mean of the three n=18 slopes) must be positive. "
    "Otherwise retain B in the main text and report S in the SI.\n"
)


def lists(single, pair, rules=RULES):
    column_order = np.argsort(-single, kind="stable")
    pair_order = np.argsort(-pair, kind="stable")
    for rule in rules:
        k = int(rule[1:])
        if rule.startswith("H"):
            allowed = {COLUMNS[index] for index in column_order[:k]}
            yield rule, [index for index in pair_order if set(PAIRS[index]) <= allowed]
        else:
            yield rule, pair_order[:k]


def evaluate_rules(single, pred, measured, rules=RULES):
    target = int(np.argmax(measured))
    maximum = measured[target]
    for rule, candidates in lists(single, pred, rules):
        first = candidates[0]
        yield (rule, target in candidates, maximum - measured[first], maximum - max(measured[candidates]),
               first == target, target, first, candidates)


def application(single, pair, scheme, rules=RULES):
    first = single.set_index("Column").loc[COLUMNS, f"ICRS_{scheme}_A"].to_numpy()
    table = pair.set_index(["Column_1", "Column_2"]).loc[r6.PAIR_INDEX]
    pred = table[f"Integrated2D_{scheme}_A"].to_numpy()
    measured = table[f"Integrated2D_{scheme}_C"].to_numpy()
    c_ranks = pd.Series(measured).rank(ascending=False, method="min").astype(int)
    rows = []
    for rule, hit, first_regret, set_regret, _, target, selected, candidates in evaluate_rules(first, pred, measured, rules):
        rows.append(dict(rule=rule, candidate_n=len(candidates), candidates="; ".join(PAIR_NAMES[i] for i in candidates),
                         preferred=PAIR_NAMES[selected], preferred_C_rank=int(c_ranks[selected]), C_best=PAIR_NAMES[target],
                         hit=hit, first_choice_regret=first_regret, candidate_set_regret=set_regret))
    return pd.DataFrame(rows)


def saved_application():
    single = pd.read_csv(SIMULATION / "application_single_three_layers.csv")
    pair = pd.read_csv(SIMULATION / "application_pairs_three_layers.csv")
    return single, pair


def init(datasets):
    global DATASETS
    DATASETS = datasets


def css_only(series, positions):
    rt = series.iloc[positions].copy()
    sample = rt.index.to_frame(index=False, name=r6.ID_COL)
    rt.index = sample.index
    weights = r6.rec.compute_area_weights(sample, None)
    frame, _ = r6.rec.compute_single_column_scores(sample, rt, weights, {}, r6.ID_COL, None)
    return frame.set_index("Column").loc[COLUMNS, "CSS"].to_numpy()


def score_batch(source, sampling, draws):
    observed, predictions = DATASETS[source, sampling]
    rows = []
    for n, draw, positions in draws:
        measured = r6.evaluate(observed, positions)[1][:, 0] if source == "mixture_sensitivity" else None
        for method, frame in predictions.items():
            if source == "mixture_sensitivity":
                css, scores = r6.evaluate(frame, positions)
                pred = scores[:, 0]
            else:
                css, pred = css_only(frame, positions), None
            rows.append((sampling, method, n, draw, css, pred, measured))
    return rows


def saved_draw_jobs():
    with patch.object(r6, "csv_atomic"), patch.object(common, "report_section"):
        baseline, _ = r6.prepare()
    with patch.object(r6, "csv_atomic"):
        newer, _, _ = r7.prepare_inputs()
    observed = baseline["main"]["measured"]
    datasets = {
        ("simulated_mixtures", "random"): (observed, {k: baseline["main"][k] for k in ("main", "amplified")}),
        **{("mixture_sensitivity", tag): (d["measured"], {k: v for k, v in d.items() if k != "measured"})
           for tag, d in newer.items()},
    }
    r6_draws = pd.read_csv(SIMULATION / "pseudo_draw_compounds.csv").query("cohort == 'main'").assign(sampling="random")
    r7_draws = pd.read_csv(SENSITIVITY / "pseudo_draw_compounds.csv")
    jobs = []
    for source, frame in [("simulated_mixtures", r6_draws), ("mixture_sensitivity", r7_draws)]:
        for (sampling, n), block in frame.groupby(["sampling", "n"], sort=False):
            assert len(block) == 1000 and block.draw.is_unique
            rows = []
            for row in block.itertuples():
                selected = observed.index.get_indexer(row.compound_ids.split())
                assert (selected >= 0).all() and len(np.unique(selected)) == row.n
                rows.append((n, int(row.draw), selected))
            for offset in range(0, len(rows), 40):
                jobs.append((source, sampling, rows[offset:offset+40]))
    return datasets, jobs


def historical_scores():
    path = SIMULATION / "pseudo_pair_components.csv.gz"
    names = list(r6.PAIR_INDEX.names)
    saved = pd.read_csv(path, usecols=["method", "n", "draw", *names, "TOSS_predicted", "TOSS_measured"])
    saved = saved[saved.method.isin(["main", "amplified"])]
    pair_no = {pair: index for index, pair in enumerate(PAIRS)}
    saved["pair_no"] = [pair_no[pair] for pair in saved[names].itertuples(index=False, name=None)]
    # Every source draw has exactly one row for each canonical pair.
    assert saved.groupby(["method", "n", "draw"]).size().eq(21).all()
    saved = saved.sort_values(["method", "n", "draw", "pair_no"])
    return {key: x[["TOSS_predicted", "TOSS_measured"]].to_numpy().T
            for key, x in saved.groupby(["method", "n", "draw"], sort=False)}


def pseudo():
    datasets, jobs = saved_draw_jobs()
    history = historical_scores()
    _, pqs, pair_pqs = r6.quality_inputs()
    pqs = pqs.loc[COLUMNS].to_numpy()
    pair_pqs = pair_pqs.loc[r6.PAIR_INDEX].to_numpy()
    rows = []
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=r6.WORKERS, initializer=init, initargs=(datasets,)) as pool:
        futures = [pool.submit(score_batch, *job) for job in jobs]
        for i, task in enumerate(as_completed(futures), 1):
            for sampling, method, n, draw, css, pred, measured in task.result():
                if pred is None:
                    pred, measured = history[method, n, draw]
                for rule, hit, a, b, exact, target, first, candidates in evaluate_rules(
                        (css+pqs)*.5, (pred+pair_pqs)*.5, (measured+pair_pqs)*.5):
                    rows.append((sampling, method, n, draw, rule, hit, a, b, exact,
                                 PAIR_NAMES[target], PAIR_NAMES[first], len(candidates)))
            if i % 10 == 0 or i == len(jobs):
                print(f"SHORTLIST-1 blocks {i}/{len(jobs)}, elapsed {perf_counter()-start:.0f}s.", flush=True)
    frame = pd.DataFrame(rows, columns=KEYS + ["rule", "hit", "first_choice_regret", "candidate_set_regret",
                                              "preferred_is_C_best", "C_best", "preferred", "candidate_n"])
    assert len(frame) == 70000 and not frame.duplicated(KEYS+["rule"]).any()
    frame = frame.sort_values(KEYS+["rule"])
    r6.csv_atomic(frame, OUT / "hierarchy_pseudo_draw_results.csv")
    return frame


def decision(frame):
    summary = frame.groupby(GROUPS+["rule"], as_index=False).agg(
        draws=("hit", "size"), hit_rate=("hit", "mean"), first_regret_mean=("first_choice_regret", "mean"),
        first_regret_median=("first_choice_regret", "median"), set_regret_mean=("candidate_set_regret", "mean"),
        set_regret_median=("candidate_set_regret", "median"), preferred_is_best_rate=("preferred_is_C_best", "mean"))
    r6.csv_atomic(summary, OUT / "hierarchy_pseudo_summary.csv")
    compare = []
    s = summary.query("n == 10").set_index(["sampling", "method", "rule"])
    for k, size in SIZES.items():
        for sampling, method in CONDITIONS:
            h = s.loc[(sampling, method, f"H{k}")]
            u = s.loc[(sampling, method, f"U{size}")]
            compare.append(dict(k=k, sampling=sampling, method=method, size=size, H_hit=h.hit_rate,
                U_hit=u.hit_rate, H_first_regret=h.first_regret_mean, U_first_regret=u.first_regret_mean,
                both=h.hit_rate > u.hit_rate and h.first_regret_mean < u.first_regret_mean))
    comp = pd.DataFrame(compare)
    r6.csv_atomic(comp, OUT / "hierarchy_adoption_checks.csv")
    passes = comp.groupby("k").both.sum()
    eligible = passes[passes.ge(4)]
    choice = "U5" if eligible.empty else f"H{eligible.index.min()}"
    common.atomic_json(OUT / "hierarchy_decision.json",
        dict(adopted=choice, n10_conditions_improving_both={str(k): int(v) for k, v in passes.items()}))
    return summary, comp, choice


def main():
    OUT.mkdir(exist_ok=True)
    path = OUT / "decision_protocol.txt"
    if path.exists():
        assert path.read_text(encoding="utf-8") == PROTOCOL
    else:
        path.write_text(PROTOCOL, encoding="utf-8")
    app = application(*saved_application(), "B")
    r6.csv_atomic(app, OUT / "B_application_shortlists.csv")
    summary, comp, choice = decision(pseudo())
    lines = ["## SHORTLIST-1 层级选择规则（post hoc）", "",
             "复用 SIMULATION 与 SENSITIVITY 的原抽样 ID。SIMULATION TOSS 读已存全表，缺失的单柱 CSS 及 SENSITIVITY TOSS 用正式 v4 函数补算。"
             "对照为同规模 U 规则，两边使用同一固定 PairPQS_B。首选和候选集遗憾均以 21 组的实测最高分为参照。",
             "", f"预先写定的正文规则选择为 **{choice}**。", "",
             *md_table(comp, ["k", "sampling", "method", "H_hit", "U_hit", "H_first_regret", "U_first_regret", "both"]),
             "", "### 实样 A 层筛选与 C 层核对", "", *md_table(app, list(app.columns)),
             "", "伪样本完整汇总含五种条件、两种样本量与七条规则的命中率、两种遗憾的均值及中位数、"
             "首选恰为实测最佳的比例。", "",
             "[伪样本汇总](results/detailed_outputs/shortlist_rules/hierarchy_pseudo_summary.csv) · "
             "[逐次结果](results/detailed_outputs/shortlist_rules/hierarchy_pseudo_draw_results.csv) · "
             "[实样候选集](results/detailed_outputs/shortlist_rules/B_application_shortlists.csv)"]
    common.report_section("SHORTLIST-1", "\n".join(lines))
    print(f"SHORTLIST-1 complete. Presentation rule: {choice}.", flush=True)


if __name__ == "__main__":
    main()
