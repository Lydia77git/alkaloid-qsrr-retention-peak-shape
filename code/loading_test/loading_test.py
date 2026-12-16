# Manuscript use: Table S15; Figure S3.
# Inputs: raw Empower exports, training Tf and frozen Q70 thresholds. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: none. Typical runtime: about 5–10 seconds.
"""Reproduce the loading-test data, table, figure and repeatability calculations."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

import argparse
import csv
import json
import re
from hashlib import sha256
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, FuncFormatter
import numpy as np
import pandas as pd

from figure_fonts import use_arial

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/loading_test"
OUT = ROOT / "analysis_output/loading_test"
LABELS = ROOT / "models/peak_shape/column_label_and_severity_info.csv"
FILES = ("QSRR_load.txt", "QSRR_load_duplicates.txt")
SYSTEMS = "C18HCE HSCX FC8HL C8CE NBA PHPCE C18HD SILICA XAmide CYS".split()
COMPOUNDS = {
    "X9": ("bicuculline", "o", "#2176d2"),
    "X11": ("hydroprotopine", "s", "#f16b21"),
    "X13": ("tetrahydropalmatine", "^", "#00ae91"),
    "X17": ("palmatine", "D", "#e99a00"),
}
PATTERN = re.compile(r"QSRR_(\d{6})_([A-Za-z0-9]+)_(X\d+)_([\d.]+)uL_(\d+)")
TABLE_COLUMNS = [
    "System", "Compound", "Injection_uL", "On_column_mass_ug", "RT_min",
    "USP_tailing", "Duplicate_USP_tailing", "W50_min", "Height_AU", "Above_2p5_AU",
]


def parse_export(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('"SampleName"\t'))
    for row in csv.DictReader(lines[start:], delimiter="\t"):
        sample = row["SampleName"]
        date, system, compound, vol, rep = PATTERN.fullmatch(sample).groups()
        vol = float(vol)
        def number(column, divisor=1):
            return float(row[column]) / divisor if row[column] else None
        yield dict(file=path.name, sample_name=sample, run_date=date, system=system,
                   compound=compound, injection_uL=vol, injection_no=int(rep),
                   on_column_mass_ug=vol * (8.1 if compound == "X9" else 10),
                   RT_min=number("Retention Time"), area=number("Area"),
                   height_AU=number("Height", 1e6), W50_min=number("Width @ 50%"),
                   USP_tailing=number("USP Tailing"), int_type=row["Int Type"],
                   peak_codes=row["Peak Codes"])


def formatted(value, places):
    return "" if pd.isna(value) else f"{value:.{places}f}"


def peak_status(peaks):
    return {0: "no peak", 1: "single"}.get(len(peaks), "split")


def summarize(main, dup):
    rows, points, pairs = [], [], []
    for system, compound in product(SYSTEMS, COMPOUNDS):
        runs = main[(main.system == system) & (main.compound == compound)]
        for vol, group in runs.groupby("injection_uL"):
            shot = group.iloc[0]
            assert group.sample_name.nunique() == 1
            peaks = group.dropna(subset=["RT_min"]).sort_values("RT_min")
            rpt = dup[(dup.system == system) & (dup.compound == compound)
                      & (dup.injection_uL == vol) & (dup.injection_no == 1)].dropna(subset=["RT_min"])
            status = peak_status(peaks)
            repeated = vol == .5 and shot.injection_no == 2
            first_tf = ""
            rt = {"no peak": "no peak", "split": ", ".join(formatted(t, 2) for t in peaks.RT_min)}.get(status, "")
            tf, width, height, above = ("split" if status == "split" else ""), "", "", ""
            if repeated:
                first_tf = formatted(rpt.USP_tailing.iloc[0], 2) if len(rpt) == 1 else peak_status(rpt)
            point = dict(system=system, compound=compound, sample_name=shot.sample_name,
                         injection_uL=vol, injection_no=shot.injection_no,
                         on_column_mass_ug=shot.on_column_mass_ug, peak_status=status,
                         USP_tailing=np.nan, height_AU=np.nan, above_2p5_AU=None)
            if status == "single":
                peak = peaks.iloc[0]
                rt = formatted(peak.RT_min, 2)
                tf = formatted(peak.USP_tailing, 2)
                width = formatted(peak.W50_min, 3)
                height = formatted(peak.height_AU, 2)
                above = "yes" if peak.height_AU > 2.5 else "no"
                point.update(USP_tailing=peak.USP_tailing, height_AU=peak.height_AU,
                             above_2p5_AU=(above == "yes"))
                if repeated and len(rpt) == 1 and system in {"C18HCE", "HSCX", "FC8HL", "NBA"}:
                    first = rpt.iloc[0]
                    assert pd.notna(first.USP_tailing) and pd.notna(peak.USP_tailing)
                    assert pd.notna(first.height_AU) and pd.notna(peak.height_AU)
                    pairs.append(dict(system=system, compound=compound, sample_1=first.sample_name,
                                      sample_2=peak.sample_name, Tf_1=first.USP_tailing,
                                      Tf_2=peak.USP_tailing, height_AU_1=first.height_AU,
                                      height_AU_2=peak.height_AU,
                                      abs_delta_Tf=abs(first.USP_tailing - peak.USP_tailing),
                                      included=max(first.height_AU, peak.height_AU) <= 2.5))
            rows.append([system, compound, f"{vol:.1f}", formatted(shot.on_column_mass_ug, 1),
                         rt, tf, first_tf, width, height, above])
            points.append(point)
    return pd.DataFrame(rows, columns=TABLE_COLUMNS), pd.DataFrame(points), pd.DataFrame(pairs)


def plot(points, labels, path):
    use_arial()
    plt.rcParams.update({"font.size": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "xtick.color": "#555555", "ytick.color": "#555555"})
    fig, axs = plt.subplots(2, 5, figsize=(16.5 / 2.54, 3.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=.102, right=.988, bottom=.228, top=.93, wspace=.12, hspace=.28)
    handles = []
    for ax, system in zip(axs.flat, SYSTEMS):
        local = points[points.system == system]
        ax.set_title(f"{system}  ($C_c$ {labels.at[system, 'severity_factor']:.2f})", size=7, pad=2)
        ax.set(xscale="log", yscale="log", xlim=(3, 65), ylim=(.5, 9))
        ax.set_xticks([5, 10, 20, 50])
        ax.set_yticks([.5, 1, 2, 4, 8])
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            axis.set_minor_locator(NullLocator())
        ax.grid(axis="y", color="#e1e1e1", linewidth=.55)
        ax.axhline(1, linestyle="--", color="#666666", lw=.65)
        for status in ("no peak", "split"):
            missing = list(local.loc[local.peak_status == status, "compound"].unique())
            if missing:
                ax.text(.05, .96, f"{status}: {', '.join(missing)}", transform=ax.transAxes,
                        color="#555555", va="top", fontsize=6)
        for compound, (name, marker, color) in COMPOUNDS.items():
            points_compound = local[(local.compound == compound) & local.USP_tailing.notna()]
            ax.plot(points_compound.on_column_mass_ug, points_compound.USP_tailing, color=color, lw=1.1)
            for row in points_compound.itertuples():
                ax.plot(row.on_column_mass_ug, row.USP_tailing, marker=marker, color=color,
                        markerfacecolor="white" if row.above_2p5_AU else color, markersize=4.1, mew=.9)
    for compound, (name, marker, color) in COMPOUNDS.items():
        handles.append(Line2D([], [], color=color, marker=marker, lw=1.1, markersize=4,
                              label=f"{compound} {name}"))
    handles.append(Line2D([], [], color="#666666", marker="o", markerfacecolor="white",
                          lw=0, markersize=4, label="peak height > 2.5 AU"))
    fig.supxlabel("On-column mass (µg)", y=.115, size=8)
    fig.supylabel("USP tailing factor", x=.015, size=8)
    fig.legend(handles=handles, loc="lower center", ncols=5, frameon=False, fontsize=6.2,
               columnspacing=.9, handletextpad=.35, bbox_to_anchor=(.5, .025))
    fig.savefig(path, dpi=600)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--figure-only", type=Path, help="Render the frozen plot source to this PNG.")
    args = parser.parse_args()
    labels = pd.read_csv(LABELS).set_index("column_short")
    if args.figure_only:
        points = pd.read_csv(ROOT / "results/supporting_information/Figure_S3/Figure_S3_points.csv")
        plot(points, labels, args.figure_only)
        return
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    paths = [DATA / "raw" / name for name in FILES]
    main_peaks, repeats = [pd.DataFrame(parse_export(path)) for path in paths]
    pd.concat([main_peaks, repeats], ignore_index=True).to_csv(out / "loading_test_peaks.csv", index=False)
    table, points, pairs = summarize(main_peaks, repeats)
    table.to_csv(out / "Table_S15.csv", index=False)
    points.to_csv(out / "Figure_S3_points.csv", index=False)
    pairs.to_csv(out / "duplicate_pairs.csv", index=False)
    used = pairs.loc[pairs.included, "abs_delta_Tf"]
    sd = float(np.sqrt(np.mean(used ** 2 / 2)))
    labels = pd.read_csv(LABELS).set_index("column_short")
    training = pd.read_csv(ROOT / "data/training_measurements.csv").dropna(subset=["usp_tailing_factor"])
    q70 = []
    for system, col in training.groupby("column"):
        ref = labels.loc[system]
        tf = col.usp_tailing_factor
        assert len(tf) == ref.n_label_total
        n_close = int((abs(tf - ref.label_threshold_tf) <= 2 * sd).sum())
        q70.append(dict(system=system, Q70=ref.label_threshold_tf, n=len(tf), n_within_2SD=n_close,
                        fraction_within_2SD=n_close / len(tf)))
    pd.DataFrame(q70).to_csv(out / "duplicate_Q70_proximity.csv", index=False)
    info = {"sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in paths},
            "main_rows": len(main_peaks), "duplicate_rows": len(repeats),
            "no_peak_rows": int(main_peaks.RT_min.isna().sum() + repeats.RT_min.isna().sum()),
            "table_rows": len(table), "paired_single_peak": len(pairs), "included_pairs": len(used),
            "included_pairs_by_system": pairs[pairs.included].groupby("system").size().to_dict(),
            "max_absolute_delta_Tf": float(used.max()), "pooled_sd": sd,
            "threshold_proximity": q70}
    (out / "loading_test_audit.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    plot(points, labels, out / "Figure_S3.png")


if __name__ == "__main__":
    main()

