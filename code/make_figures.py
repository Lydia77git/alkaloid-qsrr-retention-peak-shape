"""Render Figures 1–6 and S3–S8 from the deposited panel CSVs.

Inputs: results/main_text and results/supporting_information. Outputs: figures and
the checksums of their unchanged plotting inputs. Seed: none. Runtime: <1 min.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import pandas as pd

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
for folder in ("common", "interpretation", "loading_test"):
    sys.path.insert(0, str(CODE/folder))

from figure_paths import panel_csv
import descriptor_figure
import loading_test
import publication_plots
import workflow_figure


def loo_and_auxiliary(out):
    descriptor_figure.style()

    def panel(ax, letter):
        ax.text(-.17,1.04,letter,transform=ax.transAxes,fontsize=10,
                fontweight="bold",va="bottom")

    frame = pd.read_csv(panel_csv("Figure_S5_LOO_diagnostics"))
    fig, axes = plt.subplots(4, 2, figsize=(7.3,8.1))
    fig.subplots_adjust(left=.11,right=.96,bottom=.075,top=.975,hspace=.66,wspace=.38)
    order = ("C18HCE","FC8HL","XAmide","C8CE")
    palette = ("#4472C4","#54A24B","#E45756","#B8BDC7")
    for row,(column,color) in enumerate(zip(order,palette)):
        loo=frame[frame.Column.eq(column)]
        a,b=axes[row]
        for j,ax in enumerate((a,b)):
            panel(ax,chr(65+row*2+j))
        a.scatter(loo.y_true,loo.y_pred,s=13,facecolors="none",edgecolors=color,linewidth=.6)
        lim=[min(0,loo.y_pred.min()),max(loo.y_true.max(),loo.y_pred.max())+.3]
        a.plot(lim,lim,color="#B8BDC7",ls="--",lw=.7)
        a.set(xlim=lim,ylim=lim,xlabel="Observed RT (min)",ylabel="LOO-predicted RT (min)")
        a.text(.035,.93,column,transform=a.transAxes,va="top",fontsize=8,color=color)
        b.scatter(loo.y_pred,loo.residual,s=13,facecolors="none",edgecolors=color,linewidth=.6)
        b.axhline(0,color="#B8BDC7",ls="--",lw=.7)
        b.set(xlabel="LOO-predicted RT (min)",ylabel="Observed − predicted (min)")
    fig.savefig(out/"Figure_S5_LOO_diagnostics.png",dpi=600)
    plt.close(fig)

    figure, axes = plt.subplots(1,2,figsize=(7.3,2.8))
    figure.subplots_adjust(left=.095,right=.965,bottom=.19,top=.9,wspace=.39)
    panels = (
        ("Figure_S6A_RMSE","loo_cv_rmse","internal_test_rmse","LOO CV RMSE (min)","Internal hold-out RMSE (min)","#4472C4",
         {"CYS":(-5,-5),"C18HCE":(5,-5),"C18HD":(-3,6),"FC8HL":(4,5),"XAmide":(4,-5),"PHPCE":(4,5),"C8CE":(-4,-5),"NBA":(5,-6)}),
        ("Figure_S6B_application_MAPE","application_n","application_mape","Compounds with measured RT","Application MAPE (%)","#E45756",
         {"SILICA":(-4,5),"PHPCE":(4,-5),"C18HD":(-4,-5),"HSCX":(-4,3),"NBA":(4,-5),"XAmide":(-4,4),"FC8HL":(4,4)}),
    )
    for label,ax,(name,x,y,xlabel,ylabel,color,offsets) in zip("AB",axes,panels):
        frame=pd.read_csv(panel_csv(name))
        panel(ax,label)
        ax.scatter(frame[x],frame[y],s=24 if label=="A" else 25,color=color)
        for row in frame.to_dict("records"):
            dx,dy=offsets.get(row["Column"],(3,4))
            ax.annotate(row["Column"],(row[x],row[y]),xytext=(dx,dy),textcoords="offset points",
                        ha="left" if dx >= 0 else "right", va="bottom" if dy >= 0 else "top",fontsize=6.7)
        ax.set(xlabel=xlabel,ylabel=ylabel)
    axes[0].margins(.17)
    axes[1].set(xlim=(6.5,18),ylim=(3,20))
    figure.savefig(out/"Figure_S6_auxiliary_errors.png",dpi=600)
    plt.close(figure)


def render(out):
    fig=workflow_figure.workflow()
    for suffix in ("png","tiff","pdf","svg"):
        opts={"pil_kwargs":{"compression":"tiff_lzw"}} if suffix=="tiff" else {}
        fig.savefig(out/f"Figure_1_workflow.{suffix}",dpi=600,**opts)
    plt.close(fig)
    with patch.object(publication_plots,"FIGURES",out):
        publication_plots.style()
        publication_plots.figure2()
        publication_plots.figure3()
        publication_plots.figure4()
        publication_plots.figure6()
        publication_plots.supplements()
    with patch.object(descriptor_figure,"FIG",out),patch.object(descriptor_figure,"record"):
        descriptor_figure.style()
        descriptor_figure.figure5()
    # Restore style after the descriptor renderer before building the SI figures.
    plt.rcdefaults()
    labels=pd.read_csv(loading_test.LABELS).set_index("column_short")
    loading_test.plot(pd.read_csv(panel_csv("Figure_S3_points")),labels,out/"Figure_S3.png")
    loo_and_auxiliary(out)


def checksums():
    dirs=[ROOT/"results/main_text",ROOT/"results/supporting_information"]
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
            for d in dirs for p in sorted(d.glob("Figure_*/*.csv"))}


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--output",type=Path,default=ROOT/"rendered_figures")
    output=args.parse_args().output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    before=checksums()
    render(output)
    assert checksums()==before
    (output/"panel_source_checksums.json").write_text(json.dumps(before,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()

