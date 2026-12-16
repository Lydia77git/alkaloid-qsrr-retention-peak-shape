# Manuscript use: Table 1; Table S3; Figure 2; Table S4 for peak-shape validation.
# Inputs: training RT, descriptors and saved model settings. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: 42. Typical runtime: up to 12.7 hours for full nested CV, or about 29 seconds per bootstrap draw.
"""Resume C8CE RETENTION_RESAMPLING checkpoints with explicit non-finite prediction diagnostics."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

from time import perf_counter

import paths as common

common.single_thread_env()
import numpy as np
import retention_resampling as t2

COLUMN = "C8CE"


def outside_range(case, train, descriptors, selected=()):
    """Compare raw held-out descriptor values with finite raw training bounds."""
    lower = train[descriptors].replace([np.inf,-np.inf], np.nan).min()
    upper = train[descriptors].replace([np.inf,-np.inf], np.nan).max()
    values = case[descriptors].astype(float)
    outside = np.isfinite(values) & ((values < lower) | (values > upper))
    return [dict(descriptor=f, value=float(values[f]), train_min=float(lower[f]),
                 train_max=float(upper[f]), selected=f in selected) for f in values.index[outside]]


def diagnose_nonfinite(pipe, fit, held, train, ids, predictions):
    indices = np.flatnonzero(~np.isfinite(predictions))
    targets = held.iloc[indices]
    compounds = ids[indices]
    details = []
    for member, name in zip(fit.members, fit.member_names):
        transformed = np.asarray(member.estimator.predict(member.transform_X(targets))).ravel()
        state = member.target_state
        original = pipe.inverse_target(transformed, state)
        for i in np.flatnonzero(~np.isfinite(original)):
            f = float(transformed[i])
            argument = float(1 + state.lam*f) if state.method == "boxcox" and np.isfinite(f) else None
            reason = ("nonfinite transformed prediction" if not np.isfinite(f) else
                      "Box-Cox inverse outside domain" if argument is not None and argument < 0 else
                      f"nonfinite {state.method} inverse")
            details.append(dict(compound_id=str(compounds[i]), member=name,
                                selected_descriptors=member.selected_features,
                                target_transform=state.method, transformed_prediction=f if np.isfinite(f) else str(f),
                                boxcox_lambda=state.lam, boxcox_inverse_argument=argument,
                                prediction=str(original[i]), reason=reason,
                                descriptors_outside_training_range=outside_range(
                                    targets.iloc[i],train,member.selected_features,member.selected_features)))
    missing = set(compounds.astype(str)) - {r["compound_id"] for r in details}
    details.extend(dict(compound_id=identifier, member=None, reason="nonfinite ensemble aggregation",
                        descriptors_outside_training_range=[]) for identifier in sorted(missing))
    return details


def run():
    pipe = common.load_pipeline()
    raw = pipe.load_csv(common.TRAIN)
    rt = f"RT {COLUMN}"
    table = raw.dropna(subset=[rt]).reset_index(drop=True)
    y = table[rt].to_numpy(dtype=float)
    ids = pipe.get_compound_ids(table)
    original = common.load_model(pipe,COLUMN)
    specs = [common.limit_spec(member.spec) for member in original.members]
    assert len(specs) == 7
    seed = pipe.RANDOM_STATE
    logger = pipe.setup_logger(common.REVISION/"logs"/"retention_bootstrap_repeated_cv"/COLUMN)
    output = t2.OUT/COLUMN/"checkpoints"
    for method, repeat, fold, train, test in t2.resamples(y,seed):
        path = output/f"{method}_{repeat:03d}_{fold}.json"
        if path.is_file():
            saved = common.load_json(path)
            assert (saved["method"],saved["repeat"],saved["fold"],saved["seed"],saved["test_index"]) == (
                method,repeat,fold,seed,test.tolist()
            )
            continue
        started = perf_counter()
        train_data = table.iloc[train].reset_index(drop=True)
        members = [pipe.FittedQSRRModel(spec, member.feature_cols, logger=logger).fit(train_data,y[train])
                   for spec,member in zip(specs,original.members)]
        fit = pipe.PredictionLevelEnsembleModel(members, original.weights, original.member_names)
        held = table.iloc[test]
        pred = fit.predict(held)
        finite = np.isfinite(pred)
        failed = not finite.all()
        record = dict(column=COLUMN,method=method,repeat=repeat,fold=fold,seed=seed,
                      n_train=len(train),n_test=len(test),test_index=test.tolist(),
                      prediction=[float(p) if ok else None for p,ok in zip(pred,finite)],
                      descriptors=fit.selected_features,status="failed" if failed else "ok")
        if failed:
            record["nonfinite_details"] = diagnose_nonfinite(pipe,fit,held,train_data,ids[test],pred)
        else:
            measures = pipe.metrics_dict(y[test],pred)
            record.update({key:measures[key] for key in t2.METRICS})
        record["elapsed_sec"] = perf_counter()-started
        common.atomic_json(path,record)
        print(f"{COLUMN} {method} {repeat}/{fold} {record['status']} ({record['elapsed_sec']:.2f}s)",flush=True)
    common.atomic_json(t2.OUT/COLUMN/"c8ce_checkpoint_run_complete.json",
                       dict(bootstrap=t2.BOOTSTRAPS,repeats=t2.REPEATS,folds=t2.FOLDS,
                            checkpoint_count=t2.BOOTSTRAPS+t2.REPEATS*t2.FOLDS,seed=seed))


if __name__ == "__main__":
    run()
