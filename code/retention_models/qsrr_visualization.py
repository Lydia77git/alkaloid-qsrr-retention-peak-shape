# Manuscript use: Table 1; Table S3; Figure 2; Table S4 for peak-shape validation.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.
"""Visualization module for QSRR v10.

This module intentionally contains no model-training logic. It reads saved tables
or receives data frames/arrays from the main pipeline and generates figures.
"""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)


import os
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

from qsrr_style import COLORS, BAR_PALETTE, setup_plot_style, get_blue_heatmap, get_diverging_corr_cmap
from qsrr_config import FIG_FORMATS, DPI, R2_THRESHOLD


class QSRRVisualizer:
    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        setup_plot_style()

    def _save(self, fig, name: str) -> Dict[str, str]:
        paths = {}
        for fmt in FIG_FORMATS:
            fp = self.output_dir / f"{name}.{fmt}"
            fig.savefig(fp, format=fmt, dpi=DPI, bbox_inches="tight")
            paths[fmt] = str(fp)
        plt.close(fig)
        return paths

    @staticmethod
    def _finite_pair(y_true, y_pred):
        yt = np.asarray(y_true, dtype=float).ravel()
        yp = np.asarray(y_pred, dtype=float).ravel()
        mask = np.isfinite(yt) & np.isfinite(yp)
        return yt[mask], yp[mask]

    def plot_prediction_scatter(
        self,
        cv_df: pd.DataFrame,
        test_df: Optional[pd.DataFrame],
        column_name: str,
        model_name: str,
        name: str = "cv_test_scatter",
    ):
        """LOO CV and internal test predicted-vs-observed scatter."""
        has_test = test_df is not None and len(test_df) > 0
        fig, axes = plt.subplots(1, 2 if has_test else 1, figsize=(8 if has_test else 4.2, 4))
        if not has_test:
            axes = [axes]
        else:
            axes = list(axes)

        panels = [(axes[0], cv_df, COLORS["blue_dark"], "LOO CV")]
        if has_test:
            panels.append((axes[1], test_df, COLORS["red_dark"], "Internal test"))

        for ax, df, color, label in panels:
            yt, yp = self._finite_pair(df["y_true"], df["y_pred"])
            ax.scatter(yt, yp, c=color, s=42, alpha=0.82, edgecolors="white", linewidths=0.6, zorder=5)
            if len(yt) > 0:
                mn = min(float(np.min(yt)), float(np.min(yp)))
                mx = max(float(np.max(yt)), float(np.max(yp)))
                mg = max((mx - mn) * 0.06, 0.1)
                ax.plot([mn - mg, mx + mg], [mn - mg, mx + mg], "-", color=COLORS["identity_line"], lw=1.2, alpha=0.9, label="y = x")
                ax.set_xlim(mn - mg, mx + mg)
                ax.set_ylim(mn - mg, mx + mg)
                ax.set_aspect("equal", adjustable="box")
                r2 = df.attrs.get("r2")
                rmse = df.attrs.get("rmse")
                mae = df.attrs.get("mae")
                if r2 is None and {"r2", "rmse", "mae"}.issubset(df.columns):
                    r2, rmse, mae = df["r2"].iloc[0], df["rmse"].iloc[0], df["mae"].iloc[0]
                txt = "\n".join([
                    f"$R^2$ = {float(r2):.4f}" if r2 is not None else "$R^2$ = NA",
                    f"RMSE = {float(rmse):.3f} min" if rmse is not None else "RMSE = NA",
                    f"MAE = {float(mae):.3f} min" if mae is not None else "MAE = NA",
                ])
                ax.text(0.05, 0.95, txt, transform=ax.transAxes, fontsize=9, va="top",
                        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92,
                                  edgecolor="#D1D5DB", linewidth=0.7))
            ax.set_xlabel("Experimental RT (min)")
            ax.set_ylabel("Predicted RT (min)")
            ax.set_title(f"{label} (n = {len(df)})")
            ax.xaxis.set_minor_locator(AutoMinorLocator())
            ax.yaxis.set_minor_locator(AutoMinorLocator())
            ax.legend(loc="lower right")

        fig.suptitle(f"{column_name} | {model_name}", y=1.02, fontsize=13)
        plt.tight_layout()
        return self._save(fig, name)

    def plot_residuals(self, cv_df: pd.DataFrame, test_df: Optional[pd.DataFrame], model_name: str, name="residuals"):
        has_test = test_df is not None and len(test_df) > 0
        res_cv = np.asarray(cv_df["y_true"] - cv_df["y_pred"], dtype=float)
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))

        ax1 = axes[0]
        ax1.scatter(cv_df["y_pred"], res_cv, c=COLORS["blue_dark"], s=30, alpha=0.75,
                    edgecolors="white", linewidths=0.5, label="LOO CV", zorder=5)
        if has_test:
            res_test = np.asarray(test_df["y_true"] - test_df["y_pred"], dtype=float)
            ax1.scatter(test_df["y_pred"], res_test, c=COLORS["red_dark"], s=42, alpha=0.82,
                        edgecolors="white", linewidths=0.5, marker="D", label="Internal test", zorder=6)
        ax1.axhline(0, color=COLORS["identity_line"], lw=1.0, alpha=0.8)
        ax1.set_xlabel("Predicted RT (min)")
        ax1.set_ylabel("Residuals (min)")
        ax1.set_title("(a) Residuals vs predicted")
        ax1.legend()
        ax1.xaxis.set_minor_locator(AutoMinorLocator())
        ax1.yaxis.set_minor_locator(AutoMinorLocator())

        ax2 = axes[1]
        all_data = [res_cv]
        labels = ["LOO CV"]
        colors = [COLORS["blue_dark"]]
        if has_test:
            all_data.append(res_test)
            labels.append("Internal test")
            colors.append(COLORS["red_dark"])
        for idx, (data, color) in enumerate(zip(all_data, colors), start=1):
            parts = ax2.violinplot([data], positions=[idx], showextrema=False, widths=0.65)
            for pc in parts["bodies"]:
                pc.set_facecolor(color)
                pc.set_edgecolor("none")
                pc.set_alpha(0.24)
            bp = ax2.boxplot([data], positions=[idx], widths=0.18, patch_artist=True, showfliers=False,
                             medianprops=dict(color=COLORS["identity_line"], linewidth=1.2),
                             whiskerprops=dict(color="#111827", linewidth=0.8),
                             capprops=dict(color="#111827", linewidth=0.8))
            bp["boxes"][0].set_facecolor(color)
            bp["boxes"][0].set_alpha(0.42)
            rng = np.random.default_rng(42)
            jitter = rng.normal(0, 0.045, size=len(data))
            ax2.scatter(np.full(len(data), idx) + jitter, data, c=color, s=14, alpha=0.60, edgecolors="none", zorder=5)
        ax2.axhline(0, color=COLORS["identity_line"], lw=1.0, alpha=0.75)
        ax2.set_xticks(range(1, len(labels) + 1))
        ax2.set_xticklabels(labels)
        ax2.set_ylabel("Residuals (min)")
        ax2.set_title("(b) Residual distribution")

        ax3 = axes[2]
        stats.probplot(res_cv[np.isfinite(res_cv)], dist="norm", plot=ax3)
        ax3.get_lines()[0].set(markerfacecolor=COLORS["blue_dark"], markeredgecolor="white",
                               markeredgewidth=0.5, markersize=5)
        ax3.get_lines()[1].set_color(COLORS["identity_line"])
        ax3.set_title("(c) Residual Q-Q plot")
        ax3.set_xlabel("Theoretical quantiles")
        ax3.set_ylabel("Ordered residuals")

        fig.suptitle(model_name, y=1.02, fontsize=13)
        plt.tight_layout()
        return self._save(fig, name)

    def plot_feature_importance(self, importance_df: pd.DataFrame, name="feature_importance"):
        if importance_df is None or importance_df.empty:
            return {}
        df = importance_df.sort_values("importance", ascending=True)
        fig, ax = plt.subplots(figsize=(5.2, max(3.5, len(df) * 0.34)))
        colors = [BAR_PALETTE[i % len(BAR_PALETTE)] for i in range(len(df))]
        ax.barh(df["feature"], df["importance"], color=colors, edgecolor="white", linewidth=0.5)
        ax.set_xlabel("Importance")
        ax.set_title("Feature importance")
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        plt.tight_layout()
        return self._save(fig, name)

    def plot_model_comparison(self, metrics_df: pd.DataFrame, name="model_comparison"):
        if metrics_df is None or metrics_df.empty:
            return {}
        df = metrics_df.sort_values("selection_score", ascending=True).tail(20)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, max(4, len(df) * 0.38)))
        y = np.arange(len(df))
        h = 0.36
        ax1.barh(y - h/2, df["loo_cv_r2"], h, color=COLORS["blue_light"], edgecolor="white", label="LOO CV")
        ax1.barh(y + h/2, df["internal_test_r2"], h, color=COLORS["red_light"], edgecolor="white", label="Internal test")
        ax1.axvline(R2_THRESHOLD, color=COLORS["identity_line"], ls="--", lw=1.0, alpha=0.85)
        ax1.set_yticks(y)
        ax1.set_yticklabels(df["candidate_id"], fontsize=8)
        ax1.set_xlim(0, 1.05)
        ax1.set_xlabel("$R^2$")
        ax1.set_title("$R^2$")
        ax1.legend(loc="lower right")

        ax2.barh(y - h/2, df["loo_cv_mae"], h, color=COLORS["blue_light"], edgecolor="white", label="LOO CV")
        ax2.barh(y + h/2, df["internal_test_mae"], h, color=COLORS["red_light"], edgecolor="white", label="Internal test")
        ax2.set_yticks(y)
        ax2.set_yticklabels(df["candidate_id"], fontsize=8)
        ax2.set_xlabel("MAE (min)")
        ax2.set_title("MAE")
        ax2.legend(loc="lower right")
        plt.tight_layout()
        return self._save(fig, name)

    def plot_williams(self, ad_df: pd.DataFrame, model_name: str, name="williams"):
        if ad_df is None or ad_df.empty:
            return {}
        fig, ax = plt.subplots(figsize=(4.8, 4.2))
        hcrit_vals = pd.to_numeric(ad_df.get("h_crit", pd.Series(dtype=float)), errors="coerce")
        hcrit = float(hcrit_vals[np.isfinite(hcrit_vals)].iloc[0]) if np.isfinite(hcrit_vals).any() else np.nan
        if np.isfinite(hcrit):
            ax.fill_between([0, hcrit], [-3, -3], [3, 3], color=COLORS["blue_light"], alpha=0.18, label="AD")
            ax.axvline(hcrit, color=COLORS["identity_line"], ls="--", lw=0.9)
        ax.axhline(3, color=COLORS["identity_line"], ls="--", lw=0.9)
        ax.axhline(-3, color=COLORS["identity_line"], ls="--", lw=0.9)
        x = pd.to_numeric(ad_df.get("leverage", pd.Series(dtype=float)), errors="coerce")
        y = pd.to_numeric(ad_df.get("standardized_residual", pd.Series(dtype=float)), errors="coerce")
        mask = np.isfinite(x) & np.isfinite(y)
        ax.scatter(x[mask], y[mask], c=COLORS["blue_dark"],
                   s=35, alpha=0.78, edgecolors="white", linewidths=0.5, zorder=5)
        if (~mask).any():
            ax.text(0.02, 0.02, f"not plotted: {(~mask).sum()}", transform=ax.transAxes,
                    fontsize=8, color="#6B7280", va="bottom", ha="left")
        ax.set_xlabel("Leverage")
        ax.set_ylabel("Standardized residuals")
        ax.set_title(f"Williams plot | {model_name}")
        ax.legend(loc="upper right")
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        plt.tight_layout()
        return self._save(fig, name)

    def plot_correlation_heatmap(self, corr_df: pd.DataFrame, name="correlation_heatmap"):
        if corr_df is None or corr_df.empty:
            return {}
        fig, ax = plt.subplots(figsize=(max(5, len(corr_df) * 0.52), max(4, len(corr_df) * 0.48)))
        im = ax.imshow(corr_df.values, cmap=get_diverging_corr_cmap(), vmin=-1, vmax=1, aspect="auto")
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Pearson r", fontsize=10)
        ax.set_xticks(range(len(corr_df.columns)))
        ax.set_yticks(range(len(corr_df.index)))
        ax.set_xticklabels(corr_df.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(corr_df.index, fontsize=8)
        ax.set_title("Selected-feature correlation")
        plt.tight_layout()
        return self._save(fig, name)

    def plot_all_columns_summary(self, summary_df: pd.DataFrame, name="all_columns_summary"):
        if summary_df is None or summary_df.empty:
            return {}
        df = summary_df.copy()
        labels = df["column"].str.replace("RT ", "", regex=False)
        x = np.arange(len(df))
        w = 0.34
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(9, len(df) * 0.9), 7.2), sharex=True)
        ax1.bar(x - w/2, df["loo_cv_r2"], w, color=COLORS["blue_light"], edgecolor="white", label="LOO CV")
        ax1.bar(x + w/2, df["internal_test_r2"], w, color=COLORS["red_light"], edgecolor="white", label="Internal test")
        ax1.axhline(R2_THRESHOLD, color=COLORS["identity_line"], ls="--", lw=1.1, alpha=0.85)
        ax1.set_ylabel("$R^2$")
        ax1.set_ylim(0, 1.05)
        ax1.set_title("Model-building performance across columns")
        ax1.legend(loc="lower right")

        ax2.bar(x - w/2, df["loo_cv_mae"], w, color=COLORS["blue_light"], edgecolor="white", label="LOO CV")
        ax2.bar(x + w/2, df["internal_test_mae"], w, color=COLORS["red_light"], edgecolor="white", label="Internal test")
        ax2.set_ylabel("MAE (min)")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, rotation=0)
        ax2.legend(loc="upper right")
        plt.tight_layout()
        return self._save(fig, name)

    def plot_application_error_heatmap(self, error_df: pd.DataFrame, name="real_sample_application_error_heatmap"):
        """Actual complex-sample application error heatmap; not model-building validation."""
        if error_df is None or error_df.empty:
            return {}
        data = error_df.values.astype(float)
        fig, ax = plt.subplots(figsize=(max(7, data.shape[1] * 1.0), max(4, data.shape[0] * 0.38)))
        vmax = np.nanpercentile(data, 95) if np.isfinite(data).any() else 30
        vmax = max(float(vmax), 5.0)
        im = ax.imshow(data, cmap=get_blue_heatmap(), aspect="auto", vmin=0, vmax=vmax)
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("|Relative error| (%)", fontsize=10)
        ax.set_xticks(range(data.shape[1]))
        ax.set_xticklabels([str(c).replace("RT ", "") for c in error_df.columns], rotation=45, ha="right")
        ax.set_yticks(range(data.shape[0]))
        ax.set_yticklabels(error_df.index, fontsize=8)
        ax.set_xlabel("Column")
        ax.set_ylabel("Compound")
        ax.set_title("Actual-sample application error across columns")
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                v = data[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                            color="#111827" if v < vmax * 0.65 else "white")
                else:
                    ax.text(j, i, "—", ha="center", va="center", fontsize=7, color=COLORS["mid_gray"])
        plt.tight_layout()
        return self._save(fig, name)


def regenerate_figures_from_tables(output_dir: str | Path):
    """Rebuild figures without retraining models."""
    output_dir = Path(output_dir)
    summary_file = output_dir / "model_building" / "all_columns_model_metrics.csv"
    if summary_file.exists():
        summary_df = pd.read_csv(summary_file)
        QSRRVisualizer(output_dir / "model_building" / "figures").plot_all_columns_summary(summary_df)

    app_error_file = output_dir / "real_sample_application" / "application_relative_error_matrix.csv"
    if app_error_file.exists():
        error_df = pd.read_csv(app_error_file, index_col=0)
        QSRRVisualizer(output_dir / "real_sample_application" / "figures").plot_application_error_heatmap(error_df)

    for col_dir in (output_dir / "model_building" / "columns").glob("*"):
        tables = col_dir / "tables"
        figs = col_dir / "figures"
        cv_file = tables / "loo_cv_predictions.csv"
        test_file = tables / "internal_test_predictions.csv"
        metrics_file = tables / "candidate_metrics.csv"
        imp_file = tables / "feature_importance.csv"
        ad_file = tables / "applicability_domain.csv"
        if cv_file.exists():
            cv_df = pd.read_csv(cv_file)
            test_df = pd.read_csv(test_file) if test_file.exists() else None
            meta = pd.read_json(tables / "final_model_metadata.json", typ="series") if (tables / "final_model_metadata.json").exists() else {}
            for df, key in [(cv_df, "loo"), (test_df, "test")]:
                if df is not None:
                    for metric in ["r2", "rmse", "mae"]:
                        meta_key = f"{key}_{metric}"
                        if meta_key in meta:
                            df.attrs[metric] = float(meta[meta_key])
            QSRRVisualizer(figs).plot_prediction_scatter(cv_df, test_df, meta.get("column", col_dir.name), meta.get("best_model", "model"))
            QSRRVisualizer(figs).plot_residuals(cv_df, test_df, meta.get("best_model", "model"))
        if metrics_file.exists():
            QSRRVisualizer(figs).plot_model_comparison(pd.read_csv(metrics_file))
        if imp_file.exists():
            QSRRVisualizer(figs).plot_feature_importance(pd.read_csv(imp_file))
        if ad_file.exists():
            meta = pd.read_json(tables / "final_model_metadata.json", typ="series") if (tables / "final_model_metadata.json").exists() else {}
            QSRRVisualizer(figs).plot_williams(pd.read_csv(ad_file), meta.get("best_model", "model"))
