# Manuscript use: Table 1; Table S3; Figure 2; Table S4 for peak-shape validation.
# Inputs: training RT, descriptors and saved model settings. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: 42. Typical runtime: up to 12.7 hours for full nested CV, or about 29 seconds per bootstrap draw.
"""Refit fixed final candidate configurations on bootstrap and repeated-CV splits."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

from collections import Counter
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from paths import (
    COLS, RESULTS, REVISION, TRAIN, atomic_json, limit_spec, load_json,
    load_model, load_pipeline, metadata, report_section,
)

OUT = RESULTS / "retention_bootstrap_repeated_cv"
BOOTSTRAPS = 100
REPEATS = 10
FOLDS = 5
METRICS = ("r2", "rmse", "mae")


def resamples(target, seed):
    n = len(target)
    rng = np.random.RandomState(seed)
    rows = np.arange(n)
    for i in range(1, BOOTSTRAPS+1):
        train = rng.choice(n, n, replace=True)
        test = np.setdiff1d(rows, train)
        yield "bootstrap", i, 0, train, test
    bins = pd.qcut(pd.Series(target).rank(method="first"), q=5, labels=False)
    splitter = RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=seed)
    for i, (train, test) in enumerate(splitter.split(rows, bins)):
        repeat, fold = divmod(i, FOLDS)
        yield "repeated_cv", repeat+1, fold+1, train, test


def run_column(col, *, first_of_each=False):
    pipeline = load_pipeline()
    raw = pipeline.load_csv(TRAIN)
    rt_col = f"RT {col}"
    table = raw.dropna(subset=[rt_col]).reset_index(drop=True)
    y = table[rt_col].to_numpy(dtype=float)
    original = load_model(pipeline, col)
    has_members = hasattr(original, "members")
    templates = original.members if has_members else [original]
    specs = [limit_spec(member.spec) for member in templates]
    seed = pipeline.RANDOM_STATE
    logger = pipeline.setup_logger(REVISION / "logs" / "retention_bootstrap_repeated_cv" / col)
    output = OUT / col
    saved = []
    for method, repeat, fold, train, test in resamples(y, seed):
        if first_of_each and (repeat != 1 or fold > 1):
            continue
        path = output / "checkpoints" / f"{method}_{repeat:03d}_{fold}.json"
        if path.is_file():
            saved.append(load_json(path))
            continue
        started = perf_counter()
        train_data = table.iloc[train].reset_index(drop=True)
        members = [pipeline.FittedQSRRModel(spec, template.feature_cols, logger=logger).fit(train_data, y[train])
                   for spec, template in zip(specs, templates)]
        fit = pipeline.PredictionLevelEnsembleModel(members, original.weights, original.member_names) if has_members else members[0]
        pred = fit.predict(table.iloc[test])
        if not np.isfinite(pred).all():
            raise RuntimeError(f"{col} {method} {repeat}/{fold} produced nonfinite predictions")
        measures = pipeline.metrics_dict(y[test], pred)
        checkpoint = dict(column=col, method=method, repeat=repeat, fold=fold, seed=seed,
                          n_train=len(train), n_test=len(test), test_index=test.tolist(),
                          prediction=pred.tolist(), descriptors=fit.selected_features,
                          elapsed_sec=perf_counter()-started, **{key:measures[key] for key in METRICS})
        atomic_json(path, checkpoint)
        saved.append(checkpoint)
        print(f"{col} {method} {repeat}/{fold} complete", flush=True)
    if not first_of_each:
        summarize_column(pipeline, col, y, saved)
    return saved


def summarize_column(pipeline, col, y, checkpoints):
    counts = Counter(feature for row in checkpoints for feature in set(row["descriptors"]))
    boot, cv = ("bootstrap", "repeated_cv")
    expected = {boot: BOOTSTRAPS, cv: REPEATS*FOLDS}
    assert Counter(row["method"] for row in checkpoints) == expected
    family_counts = {method: Counter(f for row in checkpoints if row["method"] == method
                                    for f in set(row["descriptors"])) for method in expected}
    original = set(metadata(col)["selected_features"])
    raw = pipeline.load_csv(TRAIN)
    candidates = pipeline.get_feature_cols(raw, pipeline.get_rt_cols(raw))
    frequencies = [dict(descriptor=f, count=counts[f], n_fits=len(checkpoints),
                        frequency=counts[f]/len(checkpoints),
                        frequency_bootstrap=family_counts[boot][f]/expected[boot],
                        frequency_repeated_cv=family_counts[cv][f]/expected[cv],
                        original_final_selection=f in original) for f in candidates]
    freq = pd.DataFrame(frequencies).sort_values(["frequency", "descriptor"], ascending=[False, True])
    pipeline._atomic_write_csv(freq, OUT / f"selection_frequency_{col}.csv")
    scores = []
    for row in checkpoints:
        if row["method"] == boot:
            scores.append({k:row[k] for k in ("column","method","repeat","seed","n_test",*METRICS)})
    for repeat in range(1, REPEATS+1):
        prediction = np.full(len(y), np.nan)
        for row in checkpoints:
            if row["method"] == cv and row["repeat"] == repeat:
                prediction[row["test_index"]] = row["prediction"]
        assert np.isfinite(prediction).all()
        pooled = pipeline.metrics_dict(y, prediction)
        scores.append(dict(column=col, method=cv, repeat=repeat, seed=checkpoints[0]["seed"],
                           n_test=len(y), **{m:pooled[m] for m in METRICS}))
    pipeline._atomic_write_csv(pd.DataFrame(scores), OUT / col / "performance.csv")
    atomic_json(OUT / col / "complete.json", dict(bootstrap=BOOTSTRAPS, repeats=REPEATS, folds=FOLDS,
                                                seed=checkpoints[0]["seed"],
                                                elapsed_sec=sum(item["elapsed_sec"] for item in checkpoints)))


def is_complete(col):
    return (OUT / col / "complete.json").is_file()


def report_results():
    pipeline = load_pipeline()
    data = pd.concat([pd.read_csv(OUT / col / "performance.csv") for col in COLS], ignore_index=True)
    rows = []
    for col in COLS:
        freq = pd.read_csv(OUT / f"selection_frequency_{col}.csv")
        selected = freq.loc[freq.frequency >= .8, "descriptor"]
        for method in ("bootstrap", "repeated_cv"):
            subset = data[(data.column == col) & (data.method == method)]
            row = dict(column=col, method=method, seed=int(subset.seed.iloc[0]), n_estimates=len(subset),
                       original_descriptors_mean_frequency=freq.loc[freq.original_final_selection,"frequency"].mean(),
                       n_descriptors_frequency_ge_0_8=len(selected), descriptors_frequency_ge_0_8=" ".join(selected))
            for metric in METRICS:
                x = subset[metric]
                row.update({f"{metric}_mean":x.mean(), f"{metric}_sd":x.std(),
                            f"{metric}_p2_5":x.quantile(.025), f"{metric}_p97_5":x.quantile(.975)})
            rows.append(row)
    pipeline._atomic_write_csv(pd.DataFrame(rows), OUT / "summary.csv")
    plot_distributions(data)
    lines = ["## RETENTION_RESAMPLING 固定配置重采样", "",
             "每柱 100 次袋外 Bootstrap 和 10 次重复分层五折。五折指标先汇总每次重复的外层预测。",
             "集成描述符按每次拟合各成员的入选并集计数，每柱共 150 次拟合。",
             "", "| 柱 | Bootstrap R²（2.5–97.5 百分位） | 重复五折 R² | 重复五折 RMSE（min） | 频率 ≥ 0.8 的描述符数 |",
             "|---|---:|---:|---:|---:|"]
    for b, c in zip(rows[::2], rows[1::2]):
        lines.append(f"| {b['column']} | {b['r2_p2_5']:.3f} 至 {b['r2_p97_5']:.3f} | "
                     f"{c['r2_mean']:.3f} ± {c['r2_sd']:.3f} | {c['rmse_mean']:.3f} ± {c['rmse_sd']:.3f} | "
                     f"{b['n_descriptors_frequency_ge_0_8']} |")
    lines.extend(["", "[逐柱汇总](results/detailed_outputs/retention_bootstrap_repeated_cv/summary.csv)"])
    report_section("retention_bootstrap_repeated_cv", "\n".join(lines))


def plot_distributions(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(9.4, 7.4), sharex=True, layout="constrained")
    positions = np.arange(len(COLS))
    for ax, metric, label in zip(axes, METRICS, ("R²", "RMSE (min)", "MAE (min)")):
        for method, offset, color, legend in (
            ("bootstrap", -.18, "#3C7196", "Bootstrap OOB"),
            ("repeated_cv", .18, "#C27E4A", "Repeated 5-fold")
        ):
            series = [data.loc[(data.column==col)&(data.method==method),metric] for col in COLS]
            artists = ax.boxplot(series, positions=positions+offset, widths=.27,
                                 patch_artist=True, manage_ticks=False, showfliers=True,
                                 flierprops={"markersize":2,"markeredgecolor":color,"alpha":.55})
            for box in artists["boxes"]:
                box.set(facecolor=color, alpha=.55)
            ax.plot([], [], color=color, linewidth=5, alpha=.55, label=legend)
        ax.set_ylabel(label)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].legend(frameon=False, ncol=2)
    axes[-1].set_xticks(positions, COLS, rotation=25, ha="right")
    directory = REVISION / "figures"
    directory.mkdir(exist_ok=True)
    fig.savefig(directory / "T2_metric_distribution.png", dpi=300)
    plt.close(fig)
