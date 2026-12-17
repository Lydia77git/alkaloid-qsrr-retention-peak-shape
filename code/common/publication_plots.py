# Manuscript use: Shared publication and analysis support.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.
"""Render the publication figures from frozen panel CSVs."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

import importlib.util
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.patches import Patch
from matplotlib.text import Text
import numpy as np
import pandas as pd

from paths import ROOT, RESULTS
from figure_fonts import use_arial
from figure_paths import panel_csv

FIGURES = ROOT / "rendered_figures"
ORIGINAL = ROOT / "code/common"
from article_tables_and_panels import COLUMNS, MAIN

BLUE, GREEN, RED, GRAY, INK = "#4472C4", "#54A24B", "#E45756", "#B8BDC7", "#252525"
TEAL, GOLD, PURPLE = "#438F96", "#C49343", "#8B70AC"
SEQ = LinearSegmentedColormap.from_list("manuscript_blue", ["#F4F7FC", BLUE, "#1A427B"])
AUC_OFFSETS = {"C18HD":(-5,-11), "CYS":(4,-8), "XAmide":(4,4), "SILICA":(5,1),
               "C8CE":(4,-9), "NBA":(4,5)}
AUC_LEADERS = {"C18HCE":(.223,.540,"left"), "FC8HL":(.139,.498,"right"),
               "HSCX":(.103,.665,"left"), "PHPCE":(.229,.694,"left")}


def load(name):
    return pd.read_csv(panel_csv(name))


def style():
    use_arial()
    plt.rcParams.update({"font.size":7,"axes.labelsize":8,"axes.titlesize":8,
        "xtick.labelsize":7,"ytick.labelsize":7,"legend.fontsize":7,"figure.labelsize":7,
        "axes.linewidth":.65,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":INK,
        "axes.labelcolor":INK,"text.color":INK,"xtick.color":INK,"ytick.color":INK,
        "xtick.major.width":.6,"ytick.major.width":.6,"xtick.major.size":2.3,"ytick.major.size":2.3,
        "legend.frameon":False,"pdf.fonttype":42,"figure.facecolor":"white","axes.facecolor":"white",
        "hatch.linewidth":.55,"figure.constrained_layout.w_pad":.065,"figure.constrained_layout.h_pad":.055})


def panel(ax, letter):
    ax.text(-.09,1.04,letter,transform=ax.transAxes,fontsize=10,fontweight="bold",va="bottom",ha="right")


def ticks(ax, names, rotation=45):
    ax.set_xticks(np.arange(len(names)),names,rotation=rotation,ha="right" if rotation else "center")
    ax.margins(x=.04)


def export(fig,name):
    fig.canvas.draw()
    assert fig.get_figwidth() in (3.25,7)
    assert all(x.get_fontsize()>=7 for x in fig.findobj(Text) if x.get_visible() and x.get_text()),name
    fig.savefig(FIGURES / f"{name}.png",dpi=600)
    fig.savefig(FIGURES / f"{name}.pdf",dpi=600)
    plt.close(fig)


def figure2():
    spec=importlib.util.spec_from_file_location("manuscript_figure2",ORIGINAL/"source_plotting_tools.py")
    original=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    staged={"Figure_2A":load("Figure_2A").rename(columns={
        "column":"Column","original_LOO_R2":"loo_cv_r2","original_holdout_R2":"internal_test_r2"}),
        "Figure_2B":load("Figure_2B"),
        "Figure_2C":load("Figure_2C").query("Group == 'new'").rename(columns={"MAE_min":"application_mae"}),
        "Figure_2D":load("Figure_2D")}

    def replace_a_and_c(fig, _):
        a,_,c,_=fig.axes
        a.clear()
        c.clear()
        panel(a,"A")
        panel(c,"C")
        d=load("Figure_2A")
        x=np.arange(len(d))
        a.scatter(x-.22,d.original_LOO_R2,c=BLUE,s=18,marker="o",label="LOO",zorder=4)
        a.errorbar(x,d.repeated_cv_r2_mean,yerr=d.repeated_cv_r2_sd,fmt="s",ms=3.4,
                   color=GREEN,capsize=2,elinewidth=.7,label="Repeated 5-fold ± SD",zorder=3)
        sensitivity=pd.read_csv(RESULTS/"retention_bootstrap_repeated_cv/c8ce_without_N29_summary.csv").query(
            "column == 'C8CE' and evaluation == 'without_N29' and method == 'repeated_cv'")
        index=np.flatnonzero(d.column.eq("C8CE"))
        assert len(sensitivity)==len(index)==1
        a.errorbar(index,sensitivity.r2_mean,yerr=sensitivity.r2_sd,fmt="s",ms=4,
                   mfc="white",mec=GREEN,color=GREEN,capsize=2,elinewidth=.7,
                   label="Repeated 5-fold (sensitivity)",zorder=5)
        keep=d.nested_sensitivity_shown
        a.scatter(x[~keep]+.22,d.loc[~keep,"nested_R2_shown"],c=RED,s=19,marker="D",label="Nested CV",zorder=4)
        a.scatter(x[keep]+.22,d.loc[keep,"nested_R2_shown"],facecolors="white",edgecolors=RED,
                  s=25,marker="D",linewidths=1,label="Nested CV sensitivity",zorder=5)
        ticks(a,d.column)
        a.set_ylabel("Validation R²")
        lo=min(d.nested_R2_shown.min(),(d.repeated_cv_r2_mean-d.repeated_cv_r2_sd).min())
        a.set_ylim(min(.35,lo-.04),1.02)
        a.legend(loc="lower center",bbox_to_anchor=(.5,1.015),ncol=2,handletextpad=.4,columnspacing=.9)
        data=load("Figure_2C")
        for group,shift,color,label in [("new",-.2,BLUE,"New compounds"),("overlap",.2,GRAY,"Overlapping compounds")]:
            d=data[data.Group.eq(group)].set_index("Column").reindex(MAIN)
            c.bar(np.arange(len(d))+shift,d.MAE_min,width=.38,color=color,label=label)
        ticks(c,MAIN)
        c.set(ylabel="Application MAE (min)",ylim=(0,data.MAE_min.max()*1.15))
        c.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,handletextpad=.4,columnspacing=.9)
        fig.set_size_inches(7,5.65)
        export(fig,"Figure_2")

    with patch.object(original,"read",staged.__getitem__),patch.object(original,"save",replace_a_and_c),patch.object(original,"record"):
        original.figure2()


def grid(size):
    fig, axs=plt.subplots(2,2,figsize=size,layout="constrained")
    for ax,letter in zip(axs.flat,"ABCD"):
        panel(ax,letter)
    return fig,axs.ravel()


def auc_scatter(ax,data):
    for vol,marker,color in [(1,"o",BLUE),(3,"^",RED)]:
        d=data[data.injection_volume_uL.eq(vol)]
        ax.scatter(d.Q90_minus_median,d.pooled_ROC_AUC,marker=marker,c=color,s=22,linewidths=0,label=f"{vol} µL")
    for row in data.itertuples():
        point=(row.Q90_minus_median,row.pooled_ROC_AUC)
        if row.column in AUC_LEADERS:
            x,y,align=AUC_LEADERS[row.column]
            ax.annotate(row.column,point,xytext=(x,y),ha=align,va="center",
                        arrowprops={"arrowstyle":"-","color":"#6C717A","lw":.45,"shrinkA":2,"shrinkB":3})
        else:
            x,y=AUC_OFFSETS[row.column]
            ax.annotate(row.column,point,xytext=(x,y),textcoords="offset points",
                        ha="right" if x<0 else "left")
    ax.margins(x=.20,y=.16)
    ax.set(xlabel=r"Training $T_\mathrm{f}$ ($Q_{90}$ − median)",ylabel="Pooled outer-test ROC AUC")
    ax.legend(loc="upper left",handletextpad=.4)


def figure3():
    fig,(a,b,c,d)=grid((7,5.65))
    x=np.arange(10)
    data=load("Figure_3A").set_index("column").loc[list(MAIN)]
    a.errorbar(x-.14,data.pooled_all_ROC_AUC_mean,yerr=data.pooled_all_ROC_AUC_sd,fmt="o",ms=4,
               color=BLUE,capsize=2,elinewidth=.75,label="Nested CV mean ± SD")
    a.scatter(x+.14,data.original_ROC_AUC,marker="s",facecolors="white",edgecolors=INK,s=18,label="Original OOF")
    a.axhline(.75,color=RED,ls="--",lw=.8,label="AUC gate (0.75)")
    ticks(a,data.index)
    a.set(ylim=(.43,1.03),ylabel="ROC AUC")
    a.legend(loc="lower center",bbox_to_anchor=(.5,1.00),ncol=2,handletextpad=.45,columnspacing=.8)
    auc_scatter(b,load("Figure_3B"))
    data=load("Figure_3C").set_index("Column").loc[[*COLUMNS,"SILICA","XAmide","CYS"]]
    pos=np.r_[0:7,8:11]
    c.bar(pos,data.C_c,color=[BLUE]*7+[GRAY]*3,width=.68)
    c.axvline(7,color="#9b9b9b",lw=.6,ls=":")
    c.set_xticks(pos,data.index,rotation=45,ha="right")
    c.set(ylabel=r"Column severity ($C_c$)",ylim=(0,2.55))
    c.text(2.7,2.40,"3 µL",ha="center",va="top")
    c.text(9.0,2.45,"1 µL; excluded from\npreparative ranking",ha="center",va="top",fontsize=7)
    twin=c.twinx()
    twin.spines["right"].set_visible(True)
    mask=data.show_application_Tf_median.to_numpy()
    twin.scatter(pos[mask],data.loc[mask,"application_Tf_median"],marker="D",c=RED,s=19,
                 edgecolors="white",linewidths=.35,zorder=4)
    twin.set(ylim=(0,2.55),ylabel=r"Median $T_\mathrm{f}$ of real-sample peaks")
    data=load("Figure_3D")
    for col,color in zip(("C18HD","C8CE","NBA"),(BLUE,GREEN,RED)):
        df=data[data.column.eq(col)].sort_values("R_draw")
        d.scatter(df.R_draw,df.C_draw_over_C_c,s=5,c=color,alpha=.20,linewidths=0)
        d.plot(df.R_draw,df.fitted_C_draw_over_C_c,c=color,lw=1.15,
               label=f"{col}  β={df.beta_c.iat[0]:.3f}, ρ={df.rho_C.iat[0]:.3f}")
    d.set(xlabel=r"Mean relative tailing probability, $R_\mathrm{draw}$",
          ylabel=r"Relative severity, $C_\mathrm{draw}/C_c$")
    d.legend(loc="best",handlelength=1.15,labelspacing=.3)
    export(fig,"Figure_3")


def figure4():
    fig,(a,b,c,d)=grid((7,5.1))
    x=np.arange(7)
    data=load("Figure_4A")
    a.bar(x,data.weighted_CSS,color=BLUE,width=.65,label="0.5 × CSS")
    a.bar(x,data.weighted_PQS_S,bottom=data.weighted_CSS,color=GREEN,width=.65,label="0.5 × PQS")
    ticks(a,data.Column)
    a.set(ylabel="ICRS",ylim=(0,1.07))
    a.legend(loc="lower center",bbox_to_anchor=(.5,1.015),ncol=2,handlelength=1.2)
    data=load("Figure_4B")
    b.scatter(data.CSS_A,data.PQS_S,c=BLUE,s=24)
    offsets={"C18HCE":(6,12),"C18HD":(-5,-9),"C8CE":(5,-15),"NBA":(10,1),"PHPCE":(-5,-9),"HSCX":(5,6),"FC8HL":(-5,7)}
    for r in data.itertuples():
        x,y=offsets[r.Column]
        b.annotate(r.Column,(r.CSS_A,r.PQS_S),xytext=(x,y),textcoords="offset points",ha="right" if x<0 else "left")
    b.set(xlabel="Chromatographic suitability score (CSS)",ylabel="Peak-quality score (PQS)")
    b.margins(x=.22,y=.18)
    data=load("Figure_4C")
    ix={col:i for i,col in enumerate(COLUMNS)}
    values=np.full((7,7),np.nan)
    for r in data.itertuples():
        values[ix[r.Column_2],ix[r.Column_1]]=r.Integrated2D_S_A
    artist=c.imshow(values,cmap=SEQ,vmin=np.floor(np.nanmin(values)*10)/10,vmax=.91,aspect="equal",interpolation="none")
    for r in data.itertuples():
        y,x=ix[r.Column_2],ix[r.Column_1]
        c.text(x,y,f"{values[y,x]:.2f}",color="white" if values[y,x]>.69 else INK,ha="center",va="center",fontsize=7)
    c.set_xticks(range(7),COLUMNS,rotation=48,ha="right")
    c.set_yticks(range(7),COLUMNS)
    c.tick_params(length=0)
    c.spines[["left","bottom"]].set_visible(False)
    colorbar=fig.colorbar(artist,ax=c,shrink=.79,pad=.045)
    colorbar.set_label("Integrated 2D score")
    data=load("Figure_4D").sort_values("rank_scheme_S_A")
    y=np.arange(len(data))
    left=np.zeros(len(y))
    fields=[("weighted_Mean_CSS_A",BLUE,"Mean CSS"),("weighted_Orthogonality_score_A",TEAL,"Orthogonality"),
            ("weighted_Conflict_rescue_score_A",GREEN,"Conflict rescue"),("weighted_Coverage_2D_score_A",GOLD,"2D coverage")]
    for col,color,label in fields:
        d.barh(y-.17,data[col],left=left,color=color,height=.29,label=label)
        left+=data[col].to_numpy()
    d.barh(y+.17,data.PairPQS_S,color=GRAY,height=.25,label="Pair PQS")
    d.set(yticks=y,yticklabels=data.Pair,xlim=(0,1.03),xlabel="Weighted TOSS components and pair PQS")
    d.invert_yaxis()
    d.legend(loc="lower center",bbox_to_anchor=(.5,1.00),ncol=2,handlelength=1.1,columnspacing=.7,labelspacing=.35)
    class HeatmapLayout(ConstrainedLayoutEngine):
        """Keep C and its scale together after each backend lays out the panels."""

        def execute(self, figure):
            layout = super().execute(figure)
            shift = a.get_position().x0 - c.get_position().x0
            for axis in (c, colorbar.ax):
                position = axis.get_position(original=True)
                axis.set_position(position.translated(shift, 0))
                axis.set_in_layout(True)
            return layout

    fig.set_layout_engine(HeatmapLayout())
    export(fig,"Figure_4")


@matplotlib.rc_context({
    "font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8,
})
def figure6():
    fig=plt.figure(figsize=(7,8.1),layout="constrained")
    g=fig.add_gridspec(3,1,height_ratios=(1.05,1.38,.95))
    a,b,c=(fig.add_subplot(g[i]) for i in range(3))
    for ax,letter in zip((a,b,c),"ABC"):
        panel(ax,letter)
    data=load("Figure_6A")
    settings=[
        ("random","main","Random\nLOO / holdout"),
        ("random","amplified","Random\nAll-compound error"),
        ("random","new_amplified","Random\nNew-compound error"),
        ("clustered","main","Clustered\nLOO / holdout"),
        ("clustered","new_amplified","Clustered\nNew-compound error"),
    ]
    for x,(design,method,_) in enumerate(settings):
        subset=data[data.sampling.eq(design)&data.method.eq(method)]
        for n,shift,color in [(18,-.19,BLUE),(10,.19,GREEN)]:
            r=subset[subset.n.eq(n)].iloc[0]
            if pd.isna(r.TOSS_top5_hit):
                continue
            post=r.analysis=="Post hoc"
            a.bar(x+shift,r.TOSS_top5_hit,width=.34,facecolor=color if r.analysis=="Prespecified" else "white",
                  edgecolor=color,hatch="///" if post else None,linewidth=.8)
    a.axhline(5/21,color=INK,ls="--",lw=.65)
    a.set(ylim=(0,1.0),ylabel="Shortlist hit rate",xticks=range(len(settings)),
          xticklabels=[label for _,_,label in settings])
    a.legend(handles=[Patch(color=BLUE,label="Pre-specified test (n = 18)"),
                      Patch(facecolor="white",edgecolor=GREEN,label="Descriptive (n = 10)"),
                      Patch(facecolor="white",edgecolor=INK,hatch="///",label="Post hoc sensitivity"),
                      Line2D([0],[0],color=INK,ls="--",lw=.8,label="Chance (5/21)")],
             loc="lower center",bbox_to_anchor=(.5,1.0),ncol=4,columnspacing=1,handletextpad=.5)
    data=load("Figure_6B").sort_values("rank_scheme_S_C")
    colors=[BLUE,GREEN,RED,TEAL,GOLD,PURPLE,"#7E684D","#576D49","#586A86","#777777"]
    for row,color in zip(data.itertuples(),colors):
        ranks=[getattr(row,f"rank_scheme_S_{layer}") for layer in "ABC"]
        b.plot(range(3),ranks,c=color,lw=1.05,marker="o",ms=3,ls="-" if row.U5_shortlist else "--")
        b.annotate(row.Pair,(2,ranks[2]),xytext=(7,0),textcoords="offset points",va="center",ha="left",color=color)
    b.set(ylim=(21.7,.3),xlim=(-.12,2.77),yticks=[1,5,10,15,21],ylabel="Rank of integrated 2D score",
          xticks=range(3),xticklabels=["Full prediction (18 compounds)","Matched prediction","Matched measurement"])
    b.grid(axis="y",linewidth=.44,color="#dedede")
    b.legend(handles=[Line2D([0],[0],color=INK,lw=1,ls="-",label="Predicted top five"),
                      Line2D([0],[0],color=INK,lw=1,ls="--",label="Other measured top five")],
             loc="lower left",ncol=2,handlelength=1.5)
    data=load("Figure_6C")
    fields=[("ratio_i_application_MAE_over_measured_SD",BLUE,"Application MAE / measured RT SD"),
            ("ratio_iii_LOO_MAE_over_random_measured_SD_median",GRAY,"LOO MAE / median random-sample RT SD")]
    for (col,color,label),shift in zip(fields,(-.19,.19)):
        c.bar(np.arange(len(data))+shift,data[col],width=.36,color=color,label=label)
    ticks(c,data.Column,0)
    c.set(ylabel="MAE / RT SD",ylim=(0,1.16*max(data[col].max() for col,_,_ in fields)))
    c.legend(loc="lower center",bbox_to_anchor=(.5,1.0),ncol=2,handletextpad=.4,columnspacing=.7)
    export(fig,"Figure_6")


def supplements():
    fig,ax=plt.subplots(figsize=(7,2.3),layout="constrained")
    data=load("Figure_S4_compound_weights")
    ax.bar(np.arange(len(data)),data.Smoothed_area_weight,color=BLUE,width=.68)
    ticks(ax,data.compound_id,0)
    ax.set(ylabel="Smoothed compound weight",xlabel="Application compound",ylim=(0,None))
    export(fig,"Figure_S4_compound_weights")
    fig,ax=plt.subplots(figsize=(3.25,3.12),layout="constrained")
    data=load("Figure_S8_intercolumn_retention").query("eligible_n_ge_6")
    ax.plot([-1,1],[-1,1],ls="--",color="#838383",lw=.75)
    ax.scatter(data.rho_measured,data.rho_predicted,s=17,c=BLUE,edgecolors="white",linewidths=.35)
    ax.set(xlabel="Measured intercolumn Spearman ρ",ylabel="Predicted intercolumn Spearman ρ",
           xlim=(-1.04,1.04),ylim=(-1.04,1.04),aspect="equal")
    export(fig,"Figure_S8_intercolumn_retention")
    fig,axs=plt.subplots(2,3,figsize=(7,4.05),layout="constrained")
    for ax,letter in zip(axs.flat,"ABCDE"):
        data=load(f"Figure_S7_HSCX_SHAP_{letter}")
        panel(ax,letter)
        ax.scatter(data.standardized_descriptor,data.SHAP_log1p_RT,c=BLUE,s=10,alpha=.73,linewidths=0)
        ax.axhline(0,ls="--",lw=.65,color="#888888")
        ax.set_title(f"{data.descriptor.iat[0]}   ρ = {data.spearman_rho.iat[0]:.2f}")
        ax.set(xlabel="Standardized descriptor",ylabel="SHAP contribution to log1p(RT)")
    axs.flat[-1].axis("off")
    export(fig,"Figure_S7_HSCX_SHAP")


if __name__=="__main__":
    style()
    figure2()
    figure3()
    figure4()
    figure6()
    supplements()
    print("Manuscript figures rendered.",flush=True)
