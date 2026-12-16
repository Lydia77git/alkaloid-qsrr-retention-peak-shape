# Manuscript use: Table 1; Table S3; Figure 2; Table S4 for peak-shape validation.
# Inputs: training RT, descriptors and saved model settings. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: 42. Typical runtime: up to 12.7 hours for full nested CV, or about 29 seconds per bootstrap draw.
"""Launch revision phases in an author-owned terminal, up to four column workers."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import paths as common

common.single_thread_env()
import retention_nested_cv
import retention_resampling
import shap_dependence

MAX_WORKERS = 4
SCRIPT = Path(__file__).resolve()
LOGS = common.REVISION / "logs"


@contextmanager
def exclusive_scheduler():
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / "column_scheduler.lock").open("a+b") as file:
        if file.tell() == 0:
            file.write(b"0")
            file.flush()
        file.seek(0)
        if os.name == "nt":
            import msvcrt

            def acquire():
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)

            def release():
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def acquire():
                fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

            def release():
                fcntl.flock(file.fileno(), fcntl.LOCK_UN)

        try:
            acquire()
        except OSError as error:
            raise SystemExit("Another validation batch is running.") from error
        try:
            yield
        finally:
            release()


def jobs_for(phase):
    if phase == "priority":
        return [("retention_nested_cv", col) for col in common.PRIORITY]
    if phase == "shap":
        return [("shap", col) for col in common.COLS]
    if phase == "remaining":
        return ([("retention_nested_cv", col) for col in common.REMAINING[:2]]
                + [("retention_bootstrap_repeated_cv", col) for col in common.PRIORITY]
                + [("retention_nested_cv", col) for col in common.REMAINING[2:]]
                + [("retention_bootstrap_repeated_cv", col) for col in common.COLS if col not in common.PRIORITY])
    raise ValueError(phase)


def complete(task, col):
    if task == "retention_nested_cv":
        return retention_nested_cv.is_complete(col)
    if task == "retention_bootstrap_repeated_cv":
        return retention_resampling.is_complete(col)
    return (shap_dependence.OUT / "checkpoints" / f"{col}.npz").is_file()


def run_worker(task, col):
    log_path = LOGS / task / col / "worker.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        command = [sys.executable,"-B","-u","-X","utf8",str(SCRIPT),"worker",task,col]
        log.write(f"\nStarting {task} {col}\n")
        result = subprocess.run(command, cwd=common.ROOT, stdout=log, stderr=subprocess.STDOUT)
        log.write(f"Exit status {result.returncode}\n")
    return result.returncode, log_path


def run_phase(phase):
    with exclusive_scheduler():
        if phase == "remaining":
            priority_report = retention_nested_cv.OUT / "nested_cv_priority.csv"
            if not priority_report.is_file() or not all(retention_nested_cv.is_complete(c) for c in common.PRIORITY):
                raise SystemExit("Run the priority phase and review the two-column report first.")
        if phase == "shap":
            shap_dependence.inventory()
        jobs = [job for job in jobs_for(phase) if not complete(*job)]
        failed, active = [], {}
        nested_reported = False
        started = perf_counter()
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            while jobs or active:
                active_columns = {col for _, col in active.values()}
                while len(active) < MAX_WORKERS:
                    index = next((i for i, (_, col) in enumerate(jobs) if col not in active_columns), None)
                    if index is None:
                        break
                    task, col = jobs.pop(index)
                    active[pool.submit(run_worker,task,col)] = task,col
                    active_columns.add(col)
                    print(f"START {task} {col} ({len(active)}/{MAX_WORKERS} workers)", flush=True)
                if not active:
                    break
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    task, col = active.pop(future)
                    status, log = future.result()
                    if status or not complete(task, col):
                        failed.append((task,col))
                        print(f"FAILED {task} {col}; {log}", flush=True)
                    else:
                        print(f"DONE {task} {col}", flush=True)
                if phase == "remaining" and not nested_reported and all(retention_nested_cv.is_complete(c) for c in common.REMAINING):
                    retention_nested_cv.report_results(priority_only=False)
                    nested_reported = True

        if phase == "priority" and not failed:
            retention_nested_cv.report_results(priority_only=True)
            print("Priority-column results saved in the nested validation directory.", flush=True)
        if phase == "remaining":
            if not nested_reported and all(retention_nested_cv.is_complete(c) for c in common.REMAINING):
                retention_nested_cv.report_results(priority_only=False)
            if all(retention_resampling.is_complete(c) for c in common.COLS):
                retention_resampling.report_results()
                if nested_reported or all(retention_nested_cv.is_complete(c) for c in common.REMAINING):
                    from retention_performance_tables import write_tables
                    write_tables()
                status = shap_dependence.OUT / "reproduction_status.json"
                if status.is_file() and common.load_json(status)["passed"]:
                    shap_dependence.compare_and_report()
        if phase == "shap" and not failed and not shap_dependence.compare_and_report():
            print("INTERPRETATION reproducibility gate failed; see the terminal summary.", flush=True)
            return 2
        print(f"Phase {phase} elapsed seconds: {perf_counter()-started:.1f}", flush=True)
        return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run","plan"):
        cmd = sub.add_parser(name)
        cmd.add_argument("phase", choices=("priority","remaining","shap"))
    sub.add_parser("prepare-shap")
    worker = sub.add_parser("worker", help=argparse.SUPPRESS)
    worker.add_argument("task", choices=("retention_nested_cv","retention_bootstrap_repeated_cv","shap"))
    worker.add_argument("column", choices=common.COLS)
    args = parser.parse_args()
    if args.command == "worker":
        handlers = {"retention_nested_cv":retention_nested_cv.run_column, "retention_bootstrap_repeated_cv":retention_resampling.run_column, "shap":shap_dependence.run_column}
        handlers[args.task](args.column)
        return 0
    if args.command == "prepare-shap":
        shap_dependence.inventory()
        return 0
    if args.command == "plan":
        print(f"Worker cap {MAX_WORKERS}. " + " ".join(f"{v}=1" for v in common.THREAD_VARS))
        for task, col in jobs_for(args.phase):
            print(task, col)
        return 0
    return run_phase(args.phase)


if __name__ == "__main__":
    raise SystemExit(main())

