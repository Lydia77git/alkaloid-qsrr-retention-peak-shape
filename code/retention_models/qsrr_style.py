# Manuscript use: Table 1; Table S3; Figure 2; Table S4 for peak-shape validation.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.
"""Centralized plotting style for QSRR v10."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

COLORS = {
    # user-provided dark colors: scatter points
    "red_dark": "#DC2525",
    "teal_dark": "#0D9488",
    "blue_dark": "#2463EC",
    # user-provided light colors: bar plots
    "red_light": "#EC706D",
    "teal_light": "#6CB7AE",
    "blue_light": "#6B94F4",
    # neutral colors
    "identity_line": "#4B5563",   # y = x line, threshold lines
    "axis": "#111827",
    "text": "#111827",
    "light_gray": "#E5E7EB",
    "mid_gray": "#9CA3AF",
    "white": "#FFFFFF",
}

BAR_PALETTE = [COLORS["blue_light"], COLORS["red_light"], COLORS["teal_light"]]
SCATTER_PALETTE = [COLORS["blue_dark"], COLORS["red_dark"], COLORS["teal_dark"]]


def setup_plot_style():
    """Publication-oriented style. Change fonts and sizes here only."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
        "axes.linewidth": 1.0,
        "axes.edgecolor": COLORS["axis"],
        "axes.labelcolor": COLORS["text"],
        "axes.spines.top": True,
        "axes.spines.right": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.minor.width": 0.6,
        "ytick.minor.width": 0.6,
        "xtick.major.size": 5,
        "ytick.major.size": 5,
        "xtick.minor.size": 3,
        "ytick.minor.size": 3,
        "xtick.top": True,
        "ytick.right": True,
        "legend.frameon": True,
        "legend.framealpha": 1.0,
        "legend.edgecolor": "#D1D5DB",
        "legend.fancybox": False,
        "lines.linewidth": 1.2,
        "lines.markersize": 5,
        "axes.grid": False,
    })


def get_blue_heatmap():
    """Light blue gradient for heatmaps."""
    return LinearSegmentedColormap.from_list(
        "qsrr_light_blue",
        ["#F8FBFF", "#DBEAFE", "#BFDBFE", "#93C5FD", COLORS["blue_light"]],
    )


def get_diverging_corr_cmap():
    """Soft blue-white-red for correlation heatmaps only."""
    return LinearSegmentedColormap.from_list(
        "qsrr_corr",
        ["#DBEAFE", "#FFFFFF", "#FECACA"],
    )
