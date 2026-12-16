# Manuscript use: Shared publication and analysis support.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.
"""Shared locations and thread controls for the revision workers."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

import json
import os
import pickle
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REVISION = ROOT
RESULTS = ROOT / "results/detailed_outputs"
PIPE = ROOT / "code/retention_models"
TRAIN = ROOT / "data/RT_data.csv"
APP = ROOT / "data/RT_descriptors_final.csv"
ORIGINAL = ROOT / "models/retention_time"
NESTED_SCRIPT = ROOT / "code/validation/nested_cv_validation.py"
NESTED_ARCHIVE = RESULTS / "retention_nested_cv/reference_predictions"
COLS = ("C18HCE", "C18HD", "C8CE", "NBA", "PHPCE", "SILICA", "XAmide", "CYS", "HSCX", "FC8HL")
PRIORITY = ("C18HCE", "FC8HL")
REMAINING = ("NBA", "PHPCE", "SILICA", "CYS", "HSCX")
ARCHIVED = ("XAmide", "C18HD", "C8CE")
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def single_thread_env():
    for key in THREAD_VARS:
        os.environ[key] = "1"


def load_pipeline():
    sys.path.insert(0, str(PIPE))
    import qsrr_pipeline_v10_2 as pipeline
    return pipeline


def metadata(col):
    path = ORIGINAL / col / "tables/final_model_metadata.json"
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_model(pipeline, col):
    for name in ("CandidateSpec", "FittedQSRRModel", "TargetTransformerState",
                 "PredictionLevelEnsembleModel"):
        setattr(sys.modules["__main__"], name, getattr(pipeline, name))
    with (ORIGINAL / col / "models" / f"{col}_final_model.pkl").open("rb") as stream:
        return pickle.load(stream)["model"]


def thread_params(params):
    return {key: 1 for key in params if key.split("__")[-1] in {"n_jobs", "nthread", "thread_count", "num_threads"}}


def limit_estimator(estimator):
    estimator.set_params(**thread_params(estimator.get_params(deep=True)))
    return estimator


def limit_spec(spec):
    from sklearn.base import clone
    return replace(spec, estimator=limit_estimator(clone(spec.estimator)),
                   model_params={**spec.model_params, **thread_params(spec.model_params)})


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def report_section(key, body):
    """Print an analysis summary to the terminal."""
    print(body, flush=True)
