# Manuscript use: Table 1; Table S3; Figure 2; Table S4 for peak-shape validation.
# Inputs: frozen Q70 labels, descriptor data and classifier settings. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: 42. Typical runtime: about 20 minutes for all columns.
"""Run the nine remaining PEAK_NESTED columns in two ordered batches."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import paths as common

common.single_thread_env()
import peak_shape_nested_cv as t6
from run_validation import exclusive_scheduler

FIRST = ("C18HCE", "FC8HL", "SILICA", "C18HD", "PHPCE")
SECOND = ("NBA", "C8CE", "XAmide", "CYS")
PILOT = "HSCX"
TOTAL = t6.OUTER_SPLITS * t6.OUTER_REPEATS
OUT = t6.OUT
R2_COMPLETE = common.RESULTS / "retention_bootstrap_repeated_cv" / "resampling_completion.json"


def records(col):
    paths = sorted((OUT / "checkpoints" / col).glob("fold_*.json"))
    if len(paths) != TOTAL:
        return []
    data = [common.load_json(path) for path in paths]
    assert all(row["column"] == col and row["input_sha256"] == t6.fingerprint() for row in data)
    assert [(row["repeat"], row["fold"]) for row in data] == [
        (i // t6.OUTER_SPLITS + 1, i % t6.OUTER_SPLITS + 1) for i in range(TOTAL)
    ]
    return data


def worker(col):
    cfg, data, info, original, descriptors = t6.inputs()
    t6.fit_column(col, cfg, data, info, original.loc[col], descriptors)


def launch(col):
    path = common.REVISION / "logs" / "peak_shape_nested_cv" / col / "worker.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", buffering=1) as log:
        log.write(f"\nStarting PEAK_NESTED {col}\n")
        cmd = [sys.executable, "-B", "-u", "-X", "utf8", str(Path(__file__).resolve()), "--worker", col]
        result = subprocess.run(cmd, cwd=common.ROOT, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        log.write(f"Exit status {result.returncode}\n")
    return result.returncode, path


def run_batch(columns):
    waiting = [col for col in columns if not records(col)]
    running, failed = {}, []
    with ThreadPoolExecutor(max_workers=5) as pool:
        while waiting or running:
            cap = 5 if R2_COMPLETE.is_file() else 4
            while waiting and len(running) < cap:
                col = waiting.pop(0)
                running[pool.submit(launch, col)] = col
                print(f"START {col} ({len(running)}/{cap} PEAK_NESTED workers)", flush=True)
            if not running:
                break
            finished, _ = wait(running, timeout=5, return_when=FIRST_COMPLETED)
            for future in finished:
                col = running.pop(future)
                code, log = future.result()
                if code or not records(col):
                    failed.append(col)
                    print(f"FAILED {col} exit {code}, {log}", flush=True)
                else:
                    print(f"DONE {col}", flush=True)
    if failed:
        raise RuntimeError(f"PEAK_NESTED batch incomplete: {', '.join(failed)}")


def report_batch(columns, historical, key, title):
    payload = [row for col in columns for row in records(col)]
    summary, folds = t6.summaries(payload, historical)
    assert len(summary) == len(columns) and len(folds) == TOTAL*len(columns)
    for name, table in [("shape_nested_cv",summary),("shape_nested_cv_folds",folds)]:
        dest = OUT / f"{name}.csv"
        temp = dest.with_suffix(".csv.tmp")
        table.to_csv(temp,index=False,encoding="utf-8-sig")
        temp.replace(dest)
    lines = [f"## {title}", "", "各项为外层折均值，范围和有效折数见逐柱 CSV。原 OOF 来自冻结峰形性能表。",
             "", "| 柱 | n | 高拖尾 | 原灰区 | 原 OOF AP | 全测试 AP / 宏 F1 / AUC / 平衡准确率 | 去灰区 AP / 宏 F1 / AUC / 平衡准确率 | 同分类器+k+阈值 |",
             "|---|---:|---:|---:|---:|---|---|---:|"]
    for row in summary.to_dict("records"):
        metrics = ["AP", "macro_F1", "ROC_AUC", "balanced_accuracy"]
        all_text = " / ".join(f"{row[f'all_{m}_mean']:.3f}" for m in metrics)
        clean = " / ".join(f"{row[f'non_gray_{m}_mean']:.3f}" for m in metrics)
        lines.append(f"| {row['column']} | {row['n_all']} | {row['n_high']} | {row['n_gray']} | "
                     f"{row['original_AP']:.3f} | {all_text} | {clean} | {row['n_same_all']}/{TOTAL} |")
    lines.extend(["", "[逐柱结果](results/detailed_outputs/peak_shape_nested_cv/shape_nested_cv.csv) · [逐折结果](results/detailed_outputs/peak_shape_nested_cv/shape_nested_cv_folds.csv)"])
    common.report_section(key,"\n".join(lines))
    print(title, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=FIRST+SECOND)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    with exclusive_scheduler():
        started = perf_counter()
        assert records(PILOT), "HSCX pilot must be complete"
        cfg,data,info,_,_=t6.inputs()
        for col in common.COLS:
            t6.outer_column(data,info.loc[col],cfg)
        import pandas as pd
        historical = pd.read_csv(OUT/"shape_original_oof.csv", dtype={"k_original":str}).set_index("column")
        run_batch(FIRST)
        report_batch(FIRST+(PILOT,),historical,"PEAK_NESTED-R2-first","PEAK_NESTED 第一批结果与 HSCX 对照")
        run_batch(SECOND)
        report_batch(common.COLS,historical,"PEAK_NESTED-R2-full","PEAK_NESTED 十柱折均值结果")
        common.atomic_json(OUT/"full_complete.json",dict(columns=list(common.COLS),elapsed_seconds=perf_counter()-started))
        print("PEAK_NESTED all ten columns complete.",flush=True)


if __name__ == "__main__":
    main()
