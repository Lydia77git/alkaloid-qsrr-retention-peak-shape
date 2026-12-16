# Manuscript use: Figures 3, 4 and 6; Tables S5, S6 and S9–S16.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.
"""Recalculate external-sample errors and compare matched-set v4 rankings."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

import itertools
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import r2_score
from paths import TRAIN, load_pipeline

ROOT = Path(__file__).resolve().parents[2]
PIPE = ROOT / "code/retention_models"
OUT = ROOT / "results/APPLICATION"
sys.path.insert(0, str(PIPE))
import qsrr_column_recommendation_v4 as rec

OVERLAP = dict(X5="N1", X7="N21", X10="D5", X13="D8", X14="N60", X16="D7")
MODE = "preparative"
COLS = rec.CANONICAL_COLUMNS
KEYS = [["Column"], ["Column_1", "Column_2"]]
SCORES = ["ICRS", "Integrated_2D_score"]
PAPER = [("C18HCE",), ("C18HCE", "FC8HL")]


def read_inputs():
    sample = rec.read_csv_auto(ROOT / "data/RT_descriptors_final.csv")
    source = rec.read_csv_auto(ROOT / "data/real_pred_vs_meas.csv")
    id_col = rec.find_id_col(sample)
    assert sample[id_col].is_unique and source.compound_id.is_unique
    assert set(sample[id_col]) == set(source.compound_id) == {f"X{i}" for i in range(1, 19)}
    ref = source.set_index("compound_id").reindex(sample[id_col])
    pred, pred_missing = rec.build_prediction_matrix(
        source.rename(columns={"compound_id": id_col}), sample
    )
    measured, measured_missing = rec.build_prediction_matrix(
        sample[[id_col]], sample, allow_actual_rt_fallback=True
    )
    assert not pred_missing and not measured_missing
    check = []
    for col in COLS:
        x, y = measured[col].to_numpy(), ref[f"RT {col}_actual"].to_numpy()
        matches = (x == y) | (np.isnan(x) & np.isnan(y))
        check.append(dict(Column=col, cells=len(x), matched=int(matches.sum()),
                          measured=int(np.isfinite(x).sum())))
        np.testing.assert_array_equal(pred[col], ref[f"RT {col}_pred"])
    pd.DataFrame(check).to_csv(OUT / "measured_input_agreement.csv", index=False)
    if not all(row["cells"] == row["matched"] for row in check):
        raise ValueError("The measured input files differ. See measured_input_agreement.csv.")
    assert np.isfinite(pred.to_numpy()).all()
    return sample, id_col, pred, measured


def errors(sample, id_col, pred, measured):
    pipeline = load_pipeline()
    training = pipeline.load_csv(TRAIN)
    ids = sample[id_col]
    overlaps = ids.isin(OVERLAP)
    masks = {"all": ids.notna(), "new": ~overlaps, "overlap": overlaps}
    training_status = []
    for col in COLS:
        rt=f"RT {col}"
        observed=training.dropna(subset=[rt]).reset_index(drop=True)
        _,holdout=pipeline.make_stratified_internal_split(observed[rt].to_numpy())
        held=set(observed.iloc[holdout][id_col])
        absent=set(OVERLAP.values())-set(observed[id_col])
        for idx in ids[overlaps].index:
            item = ids[idx]
            training_id = OVERLAP[item]
            status = ("no_retention_data" if training_id in absent else
                      "internal_holdout" if training_id in held else "modeling_set")
            training_status.append(dict(Column=col, compound_id=item, training_id=training_id,
                                        status=status, used_for_final_fit=status == "modeling_set",
                                        has_measured_RT=bool(pd.notna(measured.loc[idx, col]))))
    rec.save_csv(pd.DataFrame(training_status), OUT / "overlap_training_status.csv")
    for group, mask in masks.items():
        rows = []
        for col in COLS:
            valid = mask & measured[col].notna()
            y, p = measured.loc[valid, col], pred.loc[valid, col]
            err = (p-y).abs()
            n = len(y)
            width = rec.PEAK_BASE_WIDTH[col]
            rows.append(dict(Column=col, n=n, MAE_min=err.mean(), RMSE_min=np.sqrt((err**2).mean()),
                             max_abs_error_min=err.max(), R2=r2_score(y,p) if n>=5 else np.nan,
                             Spearman_rho=spearmanr(y,p).statistic if n>=5 else np.nan,
                             W_c_min=width, MAE_over_W_c=err.mean()/width))
        rec.save_csv(pd.DataFrame(rows), OUT / f"rt_errors_{group}.csv")


def rankings(sample, id_col, rt, area_col, weights, metrics, shape, pair_match):
    single, _ = rec.compute_single_column_scores(sample, rt, weights, metrics, id_col, area_col)
    single = rec.integrate_single_with_shape(single, shape, MODE)
    single["n"] = single.Column.map(rt.notna().sum())
    if pair_match:
        pieces = []
        for a, b in itertools.combinations(COLS, 2):
            pair = rt[[a, b]].dropna()
            subset = sample.loc[pair.index]
            pair_weights = weights.loc[pair.index]
            pair_single, _ = rec.compute_single_column_scores(
                subset, pair, pair_weights, metrics, id_col, area_col
            )
            piece, _, _ = rec.compute_2d_recommendations(
                subset, pair, pair_weights, pair_single, id_col
            )
            css = pair_single.set_index("Column").CSS
            piece["CSS_column_1_on_pair"] = css[a]
            piece["CSS_column_2_on_pair"] = css[b]
            piece["n"] = len(pair)
            pieces.append(piece)
        two = pd.concat(pieces, ignore_index=True)
    else:
        two, _, _ = rec.compute_2d_recommendations(sample, rt, weights, single, id_col)
        two["n"] = len(sample)
    two = rec.integrate_2d_with_shape(two, single, MODE)
    for df, score, native in [(single, "ICRS", "CSS"), (two, "Integrated_2D_score", "TOSS")]:
        df["rank"] = df[score].rank(method="min", ascending=False).astype(int)
        df[f"rank_{native}"] = df[native].rank(method="min", ascending=False).astype(int)
    return single, two


def recommendations(sample, id_col, pred, measured):
    area = rec.find_area_col(sample, "Area")
    assert area is not None
    weights = rec.compute_area_weights(sample, area, alpha=rec.AREA_WEIGHT_ALPHA)
    outputs = ROOT / "results/detailed_outputs/retention_validation"
    metrics = rec.load_model_metrics(outputs / "all_columns_model_metrics.csv")
    shape = rec.load_shape_column_risk(ROOT / "data/real_sample_column_structure_risk_ranking.csv")
    assert len(shape) == 10
    pred_match = pred.where(measured.notna())
    agreement = []
    names = ["single_column_measured_vs_predicted.csv", "two_dim_measured_vs_predicted.csv"]
    settings = (sample, id_col, area, weights, metrics, shape)
    a = rankings(*settings[:2], pred_match, *settings[2:], pair_match=True)
    b = rankings(*settings[:2], measured, *settings[2:], pair_match=True)
    for ap, bm, keys, score, name in zip(a, b, KEYS, SCORES, names):
        compare = ap.merge(bm, on=keys, suffixes=("_predicted", "_measured"), validate="one_to_one")
        assert compare.n_predicted.equals(compare.n_measured)
        compare = compare.rename(columns={"n_predicted": "n"}).drop(columns="n_measured")
        compare = compare.sort_values("rank_predicted")
        rec.save_csv(compare, OUT / name)
        for column_rank, rank_score in [("rank", score), ("rank_CSS", "CSS")] if len(keys)==1 else [
            ("rank", score), ("rank_TOSS", "TOSS")
        ]:
            x, y = compare[f"{column_rank}_predicted"], compare[f"{column_rank}_measured"]
            agreement.append(dict(scope="single" if len(keys)==1 else "two_dim", index=rank_score,
                                  n_systems=len(compare), Spearman_rho=spearmanr(x,y).statistic,
                                  Kendall_tau_b=kendalltau(x,y).statistic,
                                  top3_overlap=int(((x<=3)&(y<=3)).sum())))
    rec.save_csv(pd.DataFrame(agreement), OUT / "rank_agreement.csv")


def main():
    start = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    args = read_inputs()
    errors(*args)
    recommendations(*args)
    print(f"Application error analysis elapsed seconds: {perf_counter()-start:.3f}")


if __name__ == "__main__":
    main()
