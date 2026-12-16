# Manuscript use: Figure 5; Figures S7 and S8.
# Inputs: frozen descriptor, SHAP or cross-column RT data. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: 42 where fitting is used. Typical runtime: seconds to minutes by column.
"""Reproduce the v1 interpretation model and gate downstream SHAP analysis."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

import ast
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from paths import COLS, RESULTS, REVISION, ROOT, atomic_json, limit_estimator, load_json, report_section

MECHANISM = ROOT / "code/interpretation"
OUT = RESULTS / "shap"
THRESHOLD = 1e-6


def historical():
    archive = load_json(RESULTS / "shap/reference_importance.json")
    features = archive["features_used"]
    assert set(features) == {f"RT {col}" for col in COLS}
    counts = {len(row) for row in features.values()}
    assert len(counts) == 1 and archive["model_name"] == "GradientBoosting"
    return archive, counts.pop()


def inventory():
    archive, n_features = historical()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [dict(column=col, N_FEATURES=n_features, order=i, descriptor=feature)
            for col in COLS for i, feature in enumerate(archive["features_used"][f"RT {col}"], 1)]
    pd.DataFrame(rows).to_csv(OUT / "reference_descriptor_sets.csv", index=False, encoding="utf-8-sig")
    print(f"INTERPRETATION previous v1 SHAP descriptor count: {n_features} across {len(COLS)} columns", flush=True)


def import_original(n_features):
    source = MECHANISM / "cross_column_analysis.py"
    tree = ast.parse(source.read_text(encoding="utf-8-sig"), filename=str(source))
    # Suppress creation of the historical output folder when loading the functions.
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "makedirs"
    )]
    original = {"__name__": "original_shap_v1", "__file__": str(source), "N_FEATURES": n_features}
    exec(compile(tree, str(source), "exec"), original)
    cross_val_predict = original["cross_val_predict"]

    def serial_cv(*args, **kwargs):
        return cross_val_predict(*args, **{**kwargs,"n_jobs":1})

    original["cross_val_predict"] = serial_cv
    for model in original["CANDIDATE_MODELS"].values():
        limit_estimator(model)
    return original


def run_column(col):
    archive, n_features = historical()
    output = OUT / "checkpoints" / f"{col}.npz"
    if output.is_file():
        return
    original = import_original(n_features)
    label = f"RT {col}"
    original["RT_COLS"] = [label]
    data, descriptors = original["load_and_prepare"](ROOT / "data/mechanism_RT_data.csv")
    result, shap, used, metrics = original["run_unified_shap"](data, descriptors, archive["model_name"])
    result_df = data.dropna(subset=[label])
    ids = result_df["NO.QSRR"].astype(str).to_numpy(dtype=str)
    assert len(result_df) == metrics[label]["n_samples"] == archive["metrics"][label]["n_samples"]
    original_summary = original["cross_column_analysis"](data, result, shap, used, metrics)
    features = used[label]
    assert len(features) == n_features and len(ids) == len(shap[label])
    normalized = original_summary["shap_importance_norm"][label].reindex(features).to_numpy()
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp.npz")
    np.savez_compressed(temp, feature=np.array(features), standardized=result[label]["X"],
                        shap=shap[label], compound_id=ids, importance=normalized, seed=42)
    temp.replace(output)


def compare_and_report():
    archive, n_features = historical()
    rows, columns = [], {}
    reference = pd.DataFrame(archive["shap_importance_norm"])
    for col in COLS:
        label = f"RT {col}"
        path = OUT / "checkpoints" / f"{col}.npz"
        with np.load(path) as data:
            fitted = data["feature"].tolist()
            fitted_scores = pd.Series(data["importance"], index=fitted)
            columns[col] = {name: data[name].copy() for name in data.files}
        historic = archive["features_used"][label]
        index = reference.index.union(fitted_scores.index)
        old, new = reference[label].reindex(index, fill_value=0), fitted_scores.reindex(index, fill_value=0)
        diff = (new-old).abs()
        for f in index:
            rows.append(dict(column=col, descriptor=f, historical_selected=f in historic,
                             recalculated_selected=f in fitted, historical_importance=old[f],
                             recalculated_importance=new[f], absolute_difference=diff[f]))
    differences = pd.DataFrame(rows)
    differences.to_csv(OUT / "shap_importance_comparison.csv", index=False, encoding="utf-8-sig")
    summary = differences.groupby("column").agg(max_abs_diff=("absolute_difference","max"),
                n_at_or_above_1e_6=("absolute_difference",lambda d: (d>=THRESHOLD).sum())).reindex(COLS)
    summary["same_descriptor_set"] = [
        set(columns[col]["feature"]) == set(archive["features_used"][f"RT {col}"]) for col in COLS]
    summary.to_csv(OUT / "shap_reproduction_summary.csv", encoding="utf-8-sig")
    passed = bool(np.isfinite(differences.absolute_difference).all()
                  and (differences.absolute_difference < THRESHOLD).all())
    lines = ["## INTERPRETATION 原 v1 SHAP 复现", "",
             f"历史 JSON 的十柱均有 {n_features} 个描述符，据此补入 N_FEATURES。原 v1 使用逐柱 GradientBoosting，响应为 log1p(RT)。",
             "JSON 中的方向为逐柱、逐描述符的 Pearson r，在该柱建模样本中比较该描述符预处理后的标准化数值与其逐样本 SHAP 贡献。SHAP 的响应尺度为 log1p(RT)。",
             "", "| 柱 | 归一化 SHAP 最大绝对差 | 达到或超过 10⁻⁶ 的描述符数 | 描述符集合一致 |",
             "|---|---:|---:|---|"]
    for col, row in summary.iterrows():
        lines.append(f"| {col} | {row.max_abs_diff:.8g} | {row.n_at_or_above_1e_6} | "
                     f"{'是' if row.same_descriptor_set else '否'} |")
    lines.extend(["", "[逐描述符复现对照](results/detailed_outputs/shap/shap_importance_comparison.csv)"])
    if passed:
        plot_and_correlate(columns)
        lines.extend(["", "十柱全部通过 10⁻⁶ 门槛。依赖图和 Spearman ρ 已导出。"])
    else:
        lines.extend(["", "归一化 SHAP 复现差异超过门槛，按作者要求停在核对阶段。"])
    report_section("shap", "\n".join(lines))
    atomic_json(OUT / "reproduction_status.json", dict(passed=passed, threshold=THRESHOLD, N_FEATURES=n_features))
    print(summary.to_string(), flush=True)
    return passed


def plot_and_correlate(columns):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = REVISION / "figures"
    figure_dir.mkdir(exist_ok=True)
    rows = []
    for col, data in columns.items():
        indices = np.argsort(-data["importance"], kind="stable")[:5]
        frequency_path = RESULTS / "retention_bootstrap_repeated_cv" / f"selection_frequency_{col}.csv"
        frequencies = (pd.read_csv(frequency_path).set_index("descriptor").frequency
                       if frequency_path.is_file() else pd.Series(dtype=float))
        fig, axes = plt.subplots(2, 3, figsize=(9.1, 5.1), layout="constrained")
        for ax, i in zip(axes.flat, indices):
            descriptor = str(data["feature"][i])
            x, shap = data["standardized"][:,i], data["shap"][:,i]
            rho = spearmanr(x, shap).statistic
            ax.scatter(x, shap, s=11, color="#36708B", alpha=.75, edgecolors="none")
            ax.axhline(0, color="#999999", linewidth=.7)
            ax.set(title=f"{descriptor}   ρ = {rho:.2f}", xlabel="Standardized descriptor",
                   ylabel="SHAP contribution to log1p(RT)")
            ax.spines[["top","right"]].set_visible(False)
            rows.append(dict(column=col, descriptor=descriptor, mean_abs_shap=np.abs(shap).mean(),
                             normalized_importance=data["importance"][i], spearman_rho=rho,
                             T2_selection_frequency=frequencies.get(descriptor, np.nan), n=len(x)))
        axes.flat[5].set_visible(False)
        fig.suptitle(col)
        fig.savefig(figure_dir / f"shap_dependence_{col}.png", dpi=300)
        plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT / "descriptor_direction.csv", index=False, encoding="utf-8-sig")

