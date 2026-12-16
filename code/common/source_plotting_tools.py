# Manuscript use: Shared publication and analysis support.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.
"""Micro-revision from completed second-pass tables only.

Runtime: CPython 3.9.23
No model objects are loaded, trained, or queried. Every table is an existing
saved artifact; transformations below are plotting selections, joins, or order.
"""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

from pathlib import Path
import argparse
import hashlib
import importlib.util
import io
import json
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, PathPatch
from matplotlib.path import Path as MplPath
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = ROOT / 'results/main_text'
SRC = ROOT / 'results/main_text'
FIG = HERE / 'figures'
DATA = HERE / 'source_data'
AUDIT = HERE / 'audit'
BLUE, GREEN, RED, GRAY, INK = '#4472C4', '#54A24B', '#E45756', '#B8BDC7', '#252525'
ORDER = ['C18HCE','C18HD','C8CE','NBA','PHPCE','SILICA','XAmide','CYS','HSCX','FC8HL']
REPS = ['C18HCE','FC8HL','XAmide','C8CE']
IDS = [f'X{i}' for i in range(1,19)]
SEQ = LinearSegmentedColormap.from_list('white_blue', ['white', BLUE])
RISK = LinearSegmentedColormap.from_list('white_red', ['white', RED])
DIV = LinearSegmentedColormap.from_list('blue_white_red', [BLUE, 'white', RED])
LOW_HIGH = LinearSegmentedColormap.from_list('continuous_blue_red', [BLUE, RED])
GRADE_COLORS = {'A':GREEN,'B':BLUE,'C':BLUE,'D':RED}
FLAG_COLORS = {'Good':GREEN,'Caution':BLUE,'Poor':RED}
INPUTS, PANELS, CHECKS = {}, {}, {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    path = HERE/'inputs/Figure_6C_nine_pairs.csv' if name=='rescue9' else SRC / (name + '.csv')
    INPUTS[str(path.relative_to(ROOT))] = sha(path)
    return pd.read_csv(path)


def record(name, frame, sources, operation='Unchanged saved values; display order only.'):
    frame.to_csv(DATA / (name + '.csv'), index=False, encoding='utf-8-sig')
    PANELS[name] = {'source_files': [str(HERE/'inputs/Figure_6C_nine_pairs.csv' if p=='rescue9' else SRC / (p + '.csv')) for p in sources],
                    'operation': operation, 'rows': len(frame)}


def style():
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
        'font.size':7,'axes.labelsize':7.5,'xtick.labelsize':6.7,'ytick.labelsize':6.7,
        'legend.fontsize':6.6,'axes.linewidth':.65,'lines.linewidth':.9,
        'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':INK,
        'axes.labelcolor':INK,'text.color':INK,'xtick.color':INK,'ytick.color':INK,
        'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.size':2.3,'ytick.major.size':2.3,
        'legend.frameon':False,'svg.fonttype':'none','pdf.fonttype':42,
        'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white',
        'figure.constrained_layout.h_pad':.035,'figure.constrained_layout.w_pad':.045,
        'figure.constrained_layout.hspace':.06,'figure.constrained_layout.wspace':.055})


def panel(ax, letter, x=-.12, y=1.06):
    ax.text(x,y,letter,transform=ax.transAxes,fontsize=10,fontweight='bold',va='bottom')


def four(height=5.0, ratios=(1,1)):
    fig, axs = plt.subplots(2,2,figsize=(7.3,height),constrained_layout=True,
                            gridspec_kw={'width_ratios':ratios})
    for ax, letter in zip(axs.flat,'ABCD'):
        panel(ax,letter)
    return fig, axs


def ticks(ax, names, rotation=48):
    ax.set_xticks(np.arange(len(names)), names, rotation=rotation, ha='right')
    ax.margins(x=.025)


def heatmap(ax, frame, cmap, vmin, vmax):
    values=np.asarray(frame)
    rows,cols=values.shape
    artist=ax.pcolormesh(np.arange(cols+1)-.5,np.arange(rows+1)-.5,values,
                         cmap=cmap,vmin=vmin,vmax=vmax,shading='flat',rasterized=False,
                         edgecolors='face',linewidth=.08,antialiased=False,snap=True)
    ax.set_xlim(-.5,cols-.5);ax.set_ylim(rows-.5,-.5)
    return artist


def save(fig, name):
    for artist in fig.findobj():
        if hasattr(artist,'get_rasterized') and artist.get_rasterized():
            artist.set_rasterized(False)
    fig.canvas.draw()
    assert not any(ax.get_title() for ax in fig.axes), name
    CHECKS[name] = {'axes_titles':[], 'width_inches':float(fig.get_figwidth()),
                    'height_inches':float(fig.get_figheight()), 'png_dpi':600,
                    'editable_svg_text':True,
                    'axes_bounds': [list(ax.get_position().bounds) for ax in fig.axes]}
    fig.savefig(FIG / (name + '.svg'))
    fig.savefig(FIG / (name + '.png'), dpi=600)
    plt.close(fig)


def figure2():
    m = read('Figure_2A').sort_values('loo_cv_r2',ascending=False)
    errors = read('Figure_2B')
    app = read('Figure_2C').sort_values('application_mae')
    loo = read('Figure_2D')
    loo = loo[loo.Column.isin(REPS[:2])].copy()
    assert set(loo.Column)==set(REPS[:2])
    assert np.allclose(errors.absolute_LOO_error_min, np.abs(errors.y_pred-errors.y_true),rtol=0,atol=1e-12)
    fig, axs = four(5.0, (1,1.18))
    ax=axs[0,0]; x=np.arange(10)
    ax.bar(x-.18,m.loo_cv_r2,.36,color=BLUE,label='LOO CV')
    ax.bar(x+.18,m.internal_test_r2,.36,color=RED,label='Internal hold-out')
    for threshold in [.80,.85]:ax.axhline(threshold,color=GRAY,lw=.65,ls=(0,(3,3)),alpha=.75,zorder=3)
    ticks(ax,m.Column)
    ax.set_ylim(0,1.02);ax.set_ylabel('$R^2$')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.015),ncol=2,handlelength=1.3,columnspacing=1.0)
    ax=axs[0,1]
    values=[errors.loc[errors.Column==c,'absolute_LOO_error_min'].to_numpy() for c in m.Column]
    violins=ax.violinplot(values,positions=x,widths=.72,showextrema=False,showmedians=False,points=250,bw_method='scott')
    for body in violins['bodies']:
        body.set_facecolor(BLUE);body.set_edgecolor(BLUE);body.set_alpha(.28);body.set_linewidth(.65)
    boxes=ax.boxplot(values,positions=x,widths=.14,patch_artist=True,showfliers=False,showcaps=False,
        medianprops={'color':'white','linewidth':1.1},boxprops={'edgecolor':BLUE,'linewidth':.7},
        whiskerprops={'color':INK,'linewidth':.65})
    for b in boxes['boxes']:b.set_facecolor(BLUE)
    ticks(ax,m.Column);ax.set_xlim(-.6,9.6);ax.set_ylim(0,max(v.max() for v in values)*1.035)
    ax.set_ylabel('Absolute LOO prediction error (min)')
    ax=axs[1,0];ax.bar(np.arange(10),app.application_mae,color=BLUE,width=.72)
    ticks(ax,app.Column);ax.set_ylabel('Application MAE (min)');ax.set_ylim(0,.80)
    ax=axs[1,1]
    for c,color,marker in [('C18HCE',BLUE,'o'),('FC8HL',GREEN,'s')]:
        p=loo[loo.Column==c]
        ax.scatter(p.y_true,p.y_pred,s=16,marker=marker,facecolors='none',edgecolors=color,linewidths=.7,alpha=.85,label=c)
    limit=max(loo.y_true.max(),loo.y_pred.max())+.2
    ax.plot([0,limit],[0,limit],color=GRAY,ls='--',lw=.8)
    ax.set_xlim(0,limit);ax.set_ylim(0,limit);ax.set_aspect('auto')
    ax.set_xlabel('Observed RT (min)');ax.set_ylabel('LOO-predicted RT (min)')
    ax.legend(loc='lower center',bbox_to_anchor=(.50,1.015),ncol=2,handletextpad=.35,columnspacing=.9)
    save(fig,'Figure_2')
    for letter,df in [('A',m),('B',errors),('C',app),('D',loo)]:
        record('Figure_2'+letter,df,['Figure_2'+letter],
               'Saved final-model LOO rows restricted to C18HCE and FC8HL; no new predictions.' if letter=='D' else 'Existing saved values; violin and Tukey boxplot of individual absolute LOO errors in B. All tails retained in violin; individual outlier dots omitted.')


def figure3():
    rel=read('Figure_3A').sort_values('selected_auc_roc',ascending=False)
    rank=read('Figure_3B').sort_values(['comparison_group','rank_within_group'])
    pq=read('Figure_3C')
    heat=read('Figure_3D').set_index('compound_id')
    # Original two-by-two composition and direct labels in the horizontal risk bars.
    fig,axs=four(5.0,(1,1.08)); ax=axs[0,0];x=np.arange(10)
    ax.bar(x-.18,rel.selected_auc_roc,.36,color=BLUE,label='AUC-ROC')
    ax.bar(x+.18,rel.selected_auc_pr,.36,color=RED,label='AUC-PR')
    ticks(ax,rel.column_short);ax.set_ylim(0,1.03);ax.set_ylabel('AUC')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.015),ncol=2,handlelength=1.2,columnspacing=.8)
    ax=axs[0,1]
    colors=[BLUE if g.startswith('HILIC') else RED for g in rank.comparison_group]
    ax.barh(range(10),rank.weighted_mean_structure_risk,height=.78,color=colors)
    for y,c in enumerate(rank.column_short):ax.text(.012,y,c,ha='left',va='center',fontsize=6.5,color='white')
    ax.axhline(2.5,color=GRAY,lw=.6);ax.invert_yaxis();ax.set_yticks([]);ax.set_xlim(0,1.02)
    ax.text(1.0,1,'HILIC',ha='right',va='center',fontsize=6.5,color=BLUE)
    ax.text(1.0,6,'Non-HILIC',ha='right',va='center',fontsize=6.5,color=RED)
    ax.set_xlabel('Weighted structural tailing risk')
    # Separate plotting regions make the independent normalization explicit.
    slot=axs[1,0].get_subplotspec();axs[1,0].remove()
    sub=slot.subgridspec(1,2,width_ratios=[3,7],wspace=.08)
    for j,(group,color,label) in enumerate([('HILIC',BLUE,'HILIC'),('non_HILIC',RED,'Non-HILIC')]):
        ax=fig.add_subplot(sub[j]);p=pq[pq.Shape_comparison_group==group].sort_values('peak_quality_score',ascending=False)
        ax.bar(range(len(p)),p.peak_quality_score,color=color,width=.72)
        ticks(ax,p.Column);ax.set_ylim(0,1.16);ax.set_yticks([0,.5,1])
        ax.text(.5,.995,label,ha='center',va='top',transform=ax.transAxes,fontsize=6.7,color=color)
        if j==0:ax.set_ylabel('Within-group PQS');panel(ax,'C',x=-.37)
        else:ax.tick_params(axis='y',labelsize=6)
    ax=axs[1,1];heat=heat.loc[sorted(IDS),rank.column_short.tolist()]
    assert np.isfinite(heat.to_numpy()).all()
    im=heatmap(ax,heat.values,LOW_HIGH,0,heat.values.max())
    ticks(ax,heat.columns);ax.set_yticks(range(18),heat.index,fontsize=6)
    ax.tick_params(length=0)
    cb=fig.colorbar(im,ax=ax,fraction=.038,pad=.025);cb.set_label('Structural risk',fontsize=7);cb.ax.tick_params(labelsize=6)
    save(fig,'Figure_3')
    for letter,df in [('A',rel),('B',rank),('C',pq),('D',heat.reset_index())]:
        record('Figure_3'+letter,df,['Figure_3'+letter], 'Same saved values. Panel C uses two visually separate normalization groups. Panel D restores original lexicographic compound display order.')


def figure4():
    single=read('Figure_4AB');two=read('Figure_4CD')
    fig,axs=four(5.0);s=single.sort_values('ICRS',ascending=False)
    ax=axs[0,0];ax.bar(range(10),s.ICRS,color=[GRADE_COLORS[g] for g in s.Integrated_grade],width=.75)
    ticks(ax,s.Column);ax.set_ylim(0,1.05);ax.set_ylabel('ICRS')
    grade_handles=[Line2D([],[],ls='',marker='s',color=color,markersize=4,label=label) for label,color in [('Grade A',GREEN),('Grade B/C',BLUE),('Grade D',RED)]]
    ax.legend(handles=grade_handles,loc='lower center',bbox_to_anchor=(.5,1.015),ncol=3,fontsize=5.8,handletextpad=.3,columnspacing=.7)
    ax=axs[0,1]
    offsets={'C18HCE':(-4,-7),'FC8HL':(-4,5),'SILICA':(3,4),'HSCX':(3,-7),'C8CE':(-4,5),'C18HD':(-4,0),'PHPCE':(-4,4),'CYS':(3,4),'XAmide':(3,4),'NBA':(-4,4)}
    for _,r in single.iterrows():
        color=FLAG_COLORS[r.peak_shape_flag]
        ax.scatter(r.CSS,r.peak_quality_score,s=30,marker={'Good':'o','Caution':'^','Poor':'s'}[r.peak_shape_flag],color=color,edgecolor='white',linewidth=.45)
        dx,dy=offsets[r.Column]
        ax.annotate(r.Column,(r.CSS,r.peak_quality_score),xytext=(dx,dy),textcoords='offset points',fontsize=6.2,ha='left' if dx>0 else 'right',va='bottom' if dy>=0 else 'top')
    ax.set_xlim(.50,.90);ax.set_ylim(-.055,1.15);ax.set_xlabel('Retention suitability (CSS)');ax.set_ylabel('Peak-quality score (PQS)')
    handles=[Line2D([],[],ls='',marker=mark,color=FLAG_COLORS[flag],markersize=4,label=flag) for flag,mark in [('Good','o'),('Caution','^'),('Poor','s')]]
    ax.legend(handles=handles,loc='lower left',ncol=1,fontsize=6.1,handletextpad=.4,labelspacing=.25)
    cols=sorted(ORDER);matrix=pd.DataFrame(np.nan,index=cols,columns=cols)
    for _,r in two.iterrows():matrix.loc[r.Column_1,r.Column_2]=matrix.loc[r.Column_2,r.Column_1]=r.Integrated_2D_score
    ax=axs[1,0];im=heatmap(ax,matrix,LOW_HIGH,0,1)
    ticks(ax,cols);ax.set_yticks(range(10),cols);ax.tick_params(length=0)
    i,j=cols.index('C18HCE'),cols.index('FC8HL')
    for y,x in [(i,j),(j,i)]:ax.add_patch(Rectangle((x-.5,y-.5),1,1,fill=False,edgecolor=GREEN,lw=1.4))
    cb=fig.colorbar(im,ax=ax,fraction=.035,pad=.025);cb.set_label('Integrated2D',fontsize=7);cb.ax.tick_params(labelsize=6)
    ax=axs[1,1];top=two.sort_values('Integrated_2D_score',ascending=False).head(8)
    ax.barh(range(8),top.Integrated_2D_score,color=[GRADE_COLORS[g] for g in top.Integrated_2D_grade],height=.72)
    ax.set_yticks(range(8),top.Column_1+' × '+top.Column_2,fontsize=6.5);ax.invert_yaxis();ax.set_xlim(0,1)
    ax.set_xlabel('Integrated2D')
    pair_handles=[Line2D([],[],ls='',marker='s',color=GRADE_COLORS[g],markersize=4,label='Grade '+g) for g in ['A','B']]
    ax.legend(handles=pair_handles,loc='lower center',bbox_to_anchor=(.5,1.015),ncol=2,fontsize=5.8,handletextpad=.3)
    save(fig,'Figure_4')
    record('Figure_4AB',single,['Figure_4AB']);record('Figure_4CD',two,['Figure_4CD'])


def figure5():
    a=read('Figure_5A').set_index('Column');b=read('Figure_5B').set_index('Column')
    c=read('Figure_5C').set_index('Column');d=read('Figure_5D').set_index('Column')
    fig,axs=four(5.15,(1.05,1.0))
    for ax,df,cmap,lo,hi,label in [(axs[0,0],a,LOW_HIGH,0,a.values.max(),'Normalized |SHAP|'),(axs[1,0],c,DIV,-1,1,'Spearman ρ'),(axs[1,1],d,LOW_HIGH,0,1,'Jaccard index')]:
        im=heatmap(ax,df,cmap,lo,hi)
        ticks(ax,df.columns,55 if len(df.columns)>10 else 48)
        ax.set_yticks(range(len(df)),df.index);ax.tick_params(length=0)
        if len(df.columns)>10:ax.tick_params(axis='x',labelsize=6)
        cb=fig.colorbar(im,ax=ax,fraction=.035,pad=.02);cb.set_label(label,fontsize=6.7);cb.ax.tick_params(labelsize=6)
    ax=axs[0,1];ax.bar(range(10),b.r2,color=BLUE,width=.75);ticks(ax,b.index);ax.set_ylim(0,1);ax.set_ylabel('Unified-model $R^2$')
    save(fig,'Figure_5')
    for letter,df in [('A',a),('B',b),('C',c),('D',d)]:record('Figure_5'+letter,df.reset_index(),['Figure_5'+letter])


def figure6():
    points=read('Figure_6A')
    assert len(points)==18 and set(points.compound_id)==set(IDS)
    two=read('Figure_4CD').sort_values('Integrated_2D_score',ascending=False).head(4)
    pairs=read('rescue9')
    fields=['Mean_CSS','Orthogonality_score','Conflict_rescue_score','Coverage_2D_score','pair_peak_quality_score','Integrated_2D_score']
    compact=two[['Column_1','Column_2']+fields].copy()
    fig=plt.figure(figsize=(7.3,5.65))
    a=fig.add_axes([.085,.585,.355,.34]);b=fig.add_axes([.605,.675,.37,.23]);c=fig.add_axes([.23,.095,.65,.335])
    panel(a,'A',x=-.19,y=1.03);panel(b,'B',x=-.32,y=1.13);panel(c,'C',x=-.24,y=1.08)
    a.scatter(points.C18HCE,points.FC8HL,s=1050*points.Smoothed_area_weight,color=BLUE,edgecolor='white',linewidth=.5,alpha=.88)
    offsets={'X1':(5,-6),'X2':(4,4),'X3':(-4,-6),'X4':(-5,1),'X7':(4,2),'X8':(4,-4),
      'X6':(-4,-7),'X13':(-4,5),'X14':(5,5),'X15':(5,-6),'X17':(4,6),'X18':(-6,-4),'X9':(-4,4),'X12':(4,4),'X10':(4,-5),'X11':(4,-5),'X16':(4,-5),'X5':(4,3)}
    for _,r in points.iterrows():
        dx,dy=offsets[r.compound_id];a.annotate(r.compound_id,(r.C18HCE,r.FC8HL),xytext=(dx,dy),textcoords='offset points',fontsize=6.3,ha='left' if dx>=0 else 'right',va='bottom' if dy>=0 else 'top')
    a.set_xlim(1.85,5.3);a.set_ylim(3.2,7.7);a.set_xlabel('Predicted RT, C18HCE (min)');a.set_ylabel('Predicted RT, FC8HL (min)')
    key=a.inset_axes([.54,.79,.46,.19]);key.set_xlim(0,1);key.set_ylim(0,1);key.axis('off')
    for px,w in zip([.15,.47,.83],[.03,.10,.25]):
        key.scatter(px,.61,s=1050*w,color=BLUE,edgecolor='white',lw=.5,clip_on=False)
        key.text(px,-.04,f'{w:.2f}',ha='center',va='top',fontsize=5.8)
    key.text(.5,1.16,'Smoothed abundance weight',ha='center',va='bottom',fontsize=5.8)
    # Row hue identifies the selected pair. Cell opacity and printed values use
    # saved 0–1 metrics directly; no row/column normalization is applied.
    values=compact[fields].to_numpy()
    for row in range(4):
        for col in range(len(fields)):
            color=GREEN if row==0 else GRAY
            b.add_patch(Rectangle((col-.5,row-.5),1,1,facecolor=color,alpha=float(values[row,col]),edgecolor='none'))
            b.text(col,row,f'{values[row,col]:.3f}',ha='center',va='center',fontsize=6.7,color=INK)
    b.add_patch(Rectangle((-.5,-.5),len(fields),1,fill=False,ec=GREEN,lw=1.1))
    b.set_xlim(-.5,len(fields)-.5);b.set_ylim(3.5,-.5)
    b.set_xticks(range(len(fields)),['Mean CSS','Orthogonality','Conflict rescue','2D coverage','Pair-level PQS','Integrated2D'],rotation=45,ha='right',fontsize=6.3)
    b.set_yticks(range(4),compact.Column_1+' ×\n'+compact.Column_2,fontsize=6.5)
    b.get_yticklabels()[0].set_color(GREEN);b.get_yticklabels()[0].set_fontweight('bold')
    b.tick_params(length=0);b.spines[['left','bottom']].set_visible(False)
    for y,r in pairs.iterrows():
        successful=bool(r.Rescued_by_column_2);color=GREEN if successful else RED
        c.plot([r.Rs_column_1,r.Rs_column_2],[y,y],color=color,lw=1.05)
        c.scatter(r.Rs_column_1,y,s=18,color=GRAY,marker='o',edgecolor='white',lw=.4,zorder=3)
        c.scatter(r.Rs_column_2,y,s=22,color=color,marker='s',edgecolor='white',lw=.4,zorder=4)
    c.set_yticks(range(9),pairs.Compound_i+'–'+pairs.Compound_j+'   '+pairs.Conflict_column+' → '+pairs.Rescue_column,fontsize=5.8)
    c.invert_yaxis();c.set_xlim(-.15,13.2);c.set_xticks([0,1.5,3,6,9,12]);c.set_xlabel('Estimated pairwise $R_s$')
    c.axvline(1.5,color=GRAY,ls='--',lw=.85)
    c.text(1.5,1.015,'$R_s = 1.5$',transform=c.get_xaxis_transform(),ha='center',va='bottom',fontsize=6.6)
    handles=[Line2D([],[],marker='o',ls='',color=GRAY,label='Conflict dimension',markersize=4),Line2D([],[],marker='s',ls='-',color=GREEN,label='Rescued',markersize=4),Line2D([],[],marker='s',ls='-',color=RED,label='Unresolved',markersize=4)]
    c.legend(handles=handles,loc='lower right',bbox_to_anchor=(1,1.065),ncol=3,fontsize=6.0,handlelength=1,handletextpad=.4,columnspacing=.7)
    save(fig,'Figure_6')
    record('Figure_6A',points,['Figure_6A'],'All 18 coordinates and marker areas unchanged: 1050 × existing smoothed weight. Horizontal conventional size legend.')
    record('Figure_6B',compact,['Figure_4CD'],'Top four by saved Integrated_2D_score; six existing 0–1 columns, no new normalization or score. Mean CSS retained to support the unchanged body-text claim and compare retention suitability.')
    record('Figure_6C',pairs,['rescue9'],'Current six pairs retained plus two saved rescues and one saved unresolved pair: nine illustrative pairs, unchanged Rs, linear axis, no clipping.')


def graphical_abstract():
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D
    structures=read('Graphical_Abstract_structures')
    positions=read('Figure_6A')
    loo=read('Figure_2D');single=read('Figure_4AB').sort_values('ICRS',ascending=False)
    fig,ax=plt.subplots(figsize=(7.3,3.65));fig.subplots_adjust(left=0,right=1,bottom=0,top=1)
    ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
    # Scientific plate: molecular drawings, real saved validation, schematic
    # shape profiles, real recommendation bars and a weighted 2D elution map.
    ax.text(.025,.957,'Structural diversity',fontsize=9,fontweight='bold')
    ax.text(.344,.957,'Prediction',fontsize=9,fontweight='bold')
    ax.text(.722,.957,'System selection',fontsize=9,fontweight='bold')
    ax.text(.025,.075,'101 alkaloids',fontsize=9,fontweight='bold',color=BLUE)
    ax.text(.025,.035,'10 chromatographic systems',fontsize=6.8)
    ax.text(.344,.899,'Retention',fontsize=7.5,color=BLUE,fontweight='bold')
    rt=fig.add_axes([.383,.57,.254,.29])
    for name,color,marker in [('C18HCE',BLUE,'o'),('FC8HL',GREEN,'s')]:
        part=loo[loo.Column==name]
        rt.scatter(part.y_true,part.y_pred,s=7,facecolors='none',edgecolors=color,marker=marker,lw=.45,alpha=.85,label=name)
    rt.plot([0,8],[0,8],color=GRAY,ls='--',lw=.6)
    rt.set(xlim=(0,8),ylim=(0,8),xticks=[0,4,8],yticks=[0,4,8])
    rt.set_xlabel('Observed RT (min)',fontsize=5.8,labelpad=1.5)
    rt.set_ylabel('LOO-predicted RT (min)',fontsize=5.8,labelpad=1.5)
    rt.tick_params(labelsize=5.2,length=2,pad=1.5)
    rt.legend(loc='lower center',bbox_to_anchor=(.5,1.015),ncol=2,fontsize=5.3,
              handletextpad=.3,columnspacing=.8,borderpad=0)
    ax.text(.344,.432,'Peak shape',fontsize=7.5,color=BLUE,fontweight='bold')
    shape=fig.add_axes([.355,.15,.29,.225])
    x=np.linspace(0,1,650)
    for offset,tail,color in [(.75,False,GREEN),(0,True,RED)]:
        trace=np.zeros_like(x)
        for center,height in [(.20,.68),(.41,.90),(.62,.60),(.83,.45)]:
            y=np.exp(-.5*((x-center)/.014)**2)
            if tail:y=np.where(x<=center,y,np.exp(-(x-center)/.063))
            trace+=height*y
        shape.plot(x,offset+.6*trace,color=color,lw=.85)
        shape.plot([0,1],[offset,offset],color=GRAY,lw=.4)
    shape.text(.98,1.22,'Sharp',ha='right',fontsize=5.7,color=GREEN)
    shape.text(.98,.43,'Tailing',ha='right',fontsize=5.7,color=RED)
    shape.set_xlim(0,1);shape.set_ylim(-.02,1.5);shape.set_xticks([]);shape.set_yticks([])
    shape.spines[['left','bottom']].set_visible(False)
    ax.text(.50,.095,'Schematic chromatographic profiles',ha='center',fontsize=5.6,color=INK)
    # Small open transitions link the evidence regions without process boxes.
    for cx in [.307,.68]:
        ax.annotate('',xy=(cx+.014,.505),xytext=(cx-.014,.505),arrowprops={'arrowstyle':'->','color':GRAY,'lw':.8})
    ax.text(.744,.899,'C18HCE',fontsize=8.4,color=GREEN,fontweight='bold')
    rank=fig.add_axes([.756,.61,.215,.255])
    rank.barh(range(10),single.ICRS,color=[GREEN]+[GRAY]*9,height=.63)
    rank.invert_yaxis();rank.set_xlim(0,1);rank.set_xticks([0,.5,1]);rank.set_yticks([])
    rank.set_xlabel('Single-column score',fontsize=5.8,labelpad=1.5)
    rank.tick_params(labelsize=5.2,length=2,pad=1.5);rank.spines['left'].set_visible(False)
    ax.text(.733,.487,'C18HCE × FC8HL',fontsize=8.1,color=GREEN,fontweight='bold')
    mapax=fig.add_axes([.756,.14,.215,.294])
    mapax.scatter(positions.C18HCE,positions.FC8HL,s=400*positions.Smoothed_area_weight,color=GREEN,edgecolor='white',lw=.4,alpha=.90)
    # Rugs show the projected one-dimensional retention distributions.
    mapax.plot(positions.C18HCE,np.full(18,3.25),'|',color=GRAY,ms=3,markeredgewidth=.55)
    mapax.plot(np.full(18,1.92),positions.FC8HL,'_',color=GRAY,ms=3,markeredgewidth=.55)
    mapax.set(xlim=(1.8,5.3),ylim=(3.1,7.7),xticks=[2,3.5,5],yticks=[3.5,5.5,7.5])
    mapax.set_xlabel('C18HCE RT (min)',fontsize=5.8,labelpad=1.5);mapax.set_ylabel('FC8HL RT (min)',fontsize=5.8,labelpad=1.5)
    mapax.tick_params(labelsize=5.2,length=2,pad=1.5)
    ax.text(.856,.035,'18 application compounds',ha='center',fontsize=5.7)
    save(fig,'Graphical_Abstract')
    # Add genuine molecular vectors and a matching RDKit PNG rendering.
    svg=FIG/'Graphical_Abstract.svg';tree=ET.parse(svg);root=tree.getroot()
    canvas=Image.open(FIG/'Graphical_Abstract.png').convert('RGB')
    boxes=[(.025,.65,.255,.235),(.025,.39,.265,.245),(.018,.125,.275,.245)]
    for (_,row),(left,bottom,width,height) in zip(structures.iterrows(),boxes):
        mol=Chem.MolFromSmiles(row.SMILES);assert mol is not None
        w,h=round(width*7.3*600),round(height*3.65*600)
        drawer=rdMolDraw2D.MolDraw2DSVG(w,h);drawer.drawOptions().useBWAtomPalette();drawer.drawOptions().bondLineWidth=3.2
        drawer.DrawMolecule(mol);drawer.FinishDrawing()
        element=ET.fromstring(drawer.GetDrawingText())
        element.set('x',str(left*7.3*72));element.set('y',str((1-bottom-height)*3.65*72))
        element.set('width',str(width*7.3*72));element.set('height',str(height*3.65*72));element.set('viewBox',f'0 0 {w} {h}')
        root.append(element)
        drawer=rdMolDraw2D.MolDraw2DCairo(w,h);drawer.drawOptions().useBWAtomPalette();drawer.drawOptions().bondLineWidth=3.2
        drawer.DrawMolecule(mol);drawer.FinishDrawing()
        canvas.paste(Image.open(io.BytesIO(drawer.GetDrawingText())).convert('RGB'),(round(left*7.3*600),round((1-bottom-height)*3.65*600)))
    tree.write(svg,encoding='utf-8',xml_declaration=True)
    canvas.save(FIG/'Graphical_Abstract.png',dpi=(600,600))
    assert len(ET.parse(svg).findall('.//{http://www.w3.org/2000/svg}text'))>0
    record('Graphical_Abstract_structures',structures,['Graphical_Abstract_structures'],'Same three genuine alkaloid SMILES redrawn with RDKit. Peak profiles are explicitly conceptual; not new predictions.')
    record('Graphical_Abstract_map',positions,['Figure_6A'],'Miniature result map uses the saved 18-compound RT coordinates, without identifiers. No new 2D data.')
    record('Graphical_Abstract_LOO',loo,['Figure_2D'],'Existing two-column LOO predictions; no new model inference.')
    record('Graphical_Abstract_ranking',single,['Figure_4AB'],'Existing ten-column ICRS ranking; no new scores.')


def contact_sheet():
    paths=list(FIG.glob('*.png'));tiles=[]
    for path in paths:
        with Image.open(path) as im:
            thumb=im.convert('RGB');thumb.thumbnail((700,520))
        tile=Image.new('RGB',(730,555),'white');tile.paste(thumb,((730-thumb.width)//2,28))
        ImageDraw.Draw(tile).text((12,6),path.stem,fill='black');tiles.append(tile)
    sheet=Image.new('RGB',(1460,555*((len(tiles)+1)//2)),GRAY)
    for i,tile in enumerate(tiles):sheet.paste(tile,((i%2)*730,(i//2)*555))
    sheet.save(AUDIT/'figure_contact.png')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--only',choices=['2','3','4','5','6','ga','all'],default='all');args=parser.parse_args()
    for folder in [FIG,DATA,AUDIT]:folder.mkdir(parents=True,exist_ok=True)
    style()
    functions={'2':figure2,'3':figure3,'4':figure4,'5':figure5,'6':figure6,'ga':graphical_abstract}
    for key,fn in functions.items():
        if args.only in ['all',key]:fn();print('Exported',key,flush=True)
    for path,digest in INPUTS.items():assert sha(ROOT/path)==digest,path
    manifest_path=AUDIT/'plot_manifest.json'
    prior=json.loads(manifest_path.read_text(encoding='utf8')) if manifest_path.exists() else {'inputs':{},'panels':{},'figures':{}}
    prior['inputs'].update(INPUTS);prior['panels'].update(PANELS);prior['figures'].update(CHECKS)
    manifest_path.write_text(json.dumps(prior,ensure_ascii=False,indent=2),encoding='utf-8')
    contact_sheet()


if __name__=='__main__':main()
