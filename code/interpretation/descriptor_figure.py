# Manuscript use: Figure 5; Figures S7 and S8.
# Inputs: frozen descriptor, SHAP or cross-column RT data. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: 42 where fitting is used. Typical runtime: seconds to minutes by column.
"""Final targeted color/category/label revision from completed micro-revision tables.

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
from matplotlib.font_manager import FontProperties
from PIL import Image, ImageDraw

from figure_fonts import use_arial

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = ROOT / 'code/common'
SRC = ROOT / 'results/main_text'
FIG = HERE / 'figures'
DATA = HERE / 'source_data'
AUDIT = HERE / 'audit'
BLUE, GREEN, RED, GRAY, INK = '#4472C4', '#54A24B', '#E45756', '#B8BDC7', '#252525'
ORDER = ['C18HCE','C18HD','C8CE','NBA','PHPCE','SILICA','XAmide','CYS','HSCX','FC8HL']
REPS = ['C18HCE','FC8HL','XAmide','C8CE']
IDS = [f'X{i}' for i in range(1,19)]
SEQ = LinearSegmentedColormap.from_list('white_blue', ['white', BLUE])
DIV = LinearSegmentedColormap.from_list('blue_white_red', [BLUE, 'white', RED])
GRADE_COLORS = {'A':GREEN,'B':BLUE,'C':GRAY,'D':RED}
FLAG_COLORS = {'Good':GREEN,'Caution':BLUE,'Poor':RED}
INPUTS, PANELS, CHECKS = {}, {}, {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    from figure_paths import panel_csv
    path = panel_csv('Figure_6C' if name=='rescue9' else name)
    INPUTS[str(path.relative_to(ROOT))] = sha(path)
    return pd.read_csv(path)


def record(name, frame, sources, operation='Unchanged saved values; display order only.'):
    frame.to_csv(DATA / (name + '.csv'), index=False, encoding='utf-8-sig')
    PANELS[name] = {'source_files': [str(SRC/'Figure_6C.csv' if p=='rescue9' else SRC / (p + '.csv')) for p in sources],
                    'operation': operation, 'rows': len(frame)}


def style():
    use_arial()
    plt.rcParams.update({'font.size':7,'axes.labelsize':7.5,'xtick.labelsize':6.7,'ytick.labelsize':6.7,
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
    im=heatmap(ax,heat.values,SEQ,0,heat.values.max())
    ticks(ax,heat.columns);ax.set_yticks(range(18),heat.index,fontsize=6)
    ax.tick_params(length=0)
    cb=fig.colorbar(im,ax=ax,fraction=.038,pad=.025);cb.set_label('Structural risk',fontsize=7);cb.ax.tick_params(labelsize=6)
    save(fig,'Figure_3')
    for letter,df in [('A',rel),('B',rank),('C',pq),('D',heat.reset_index())]:
        record('Figure_3'+letter,df,['Figure_3'+letter], 'Unchanged current values and display order. D recolored blue sequential; A-C unchanged.')


def figure4():
    single=read('Figure_4AB');two=read('Figure_4CD')
    fig,axs=four(5.0);s=single.sort_values('ICRS',ascending=False)
    ax=axs[0,0];ax.bar(range(10),s.ICRS,color=[GRADE_COLORS[g] for g in s.Integrated_grade],width=.75)
    ticks(ax,s.Column);ax.set_ylim(0,1.05);ax.set_ylabel('ICRS')
    grade_handles=[Line2D([],[],ls='',marker='s',color=GRADE_COLORS[g],markersize=4,label='Grade '+g) for g in ['A','B','C','D']]
    ax.legend(handles=grade_handles,loc='lower center',bbox_to_anchor=(.5,1.015),ncol=4,fontsize=5.8,handletextpad=.3,columnspacing=.7)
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
    ax=axs[1,0];im=heatmap(ax,matrix,SEQ,0,1)
    ticks(ax,cols);ax.set_yticks(range(10),cols);ax.tick_params(length=0)
    i,j=cols.index('C18HCE'),cols.index('FC8HL')
    for y,x in [(i,j),(j,i)]:ax.add_patch(Rectangle((x-.5,y-.5),1,1,fill=False,edgecolor=GREEN,lw=1.4))
    cb=fig.colorbar(im,ax=ax,fraction=.035,pad=.025);cb.set_label('Integrated2D',fontsize=7);cb.ax.tick_params(labelsize=6)
    ax=axs[1,1];top=two.sort_values('Integrated_2D_score',ascending=False).head(8)
    ax.barh(range(8),top.Integrated_2D_score,color=[GRADE_COLORS[g] for g in top.Integrated_2D_grade],height=.72)
    ax.set_yticks(range(8),top.Column_1+' × '+top.Column_2,fontsize=6.5);ax.invert_yaxis();ax.set_xlim(0,1)
    ax.set_xlabel('Integrated2D')
    present=[g for g in ['A','B','C','D'] if g in set(top.Integrated_2D_grade)]
    pair_handles=[Line2D([],[],ls='',marker='s',color=GRADE_COLORS[g],markersize=4,label='Grade '+g) for g in present]
    ax.legend(handles=pair_handles,loc='lower center',bbox_to_anchor=(.5,1.015),ncol=2,fontsize=5.8,handletextpad=.3)
    save(fig,'Figure_4')
    record('Figure_4AB',single,['Figure_4AB']);record('Figure_4CD',two,['Figure_4CD'])


def figure5():
    """Render the four frozen panels at the aspect ratio of the submitted artwork."""
    panels = {letter: read('Figure_5' + letter).set_index('Column') for letter in 'ABCD'}
    width, height = 1871, 1296
    dpi = 600
    output_width = 4200
    output_height = round(output_width * height / width)
    fig = plt.figure(figsize=(output_width / dpi, output_height / dpi))

    # The submitted layout uses a shared row height and separate colorbar axes.
    # Use its top-left coordinate system to keep panel geometry fixed at export.
    def axes(left, top, span):
        row_height = 442.5
        return fig.add_axes([left / width, 1 - (top + row_height) / height,
                             span / width, row_height / height])

    for letter, left, baseline in [('A', 1, 37), ('B', 994, 37),
                                   ('C', 1, 740), ('D', 994, 740)]:
        fig.text(left / width, 1 - baseline / height, letter, fontsize=11.7, va='baseline')

    def matrix(letter, left, top, span, bar_left, cmap, lower, upper, label):
        frame = panels[letter]
        ax = axes(left, top, span)
        image = heatmap(ax, frame, cmap, lower, upper)
        ticks(ax, frame.columns, 55 if letter == 'A' else 48)
        if letter == 'A':
            plt.setp(ax.get_xticklabels(), rotation_mode='anchor', fontsize=6.5)
        ax.set_yticks(range(len(frame)), frame.index)
        ax.tick_params(length=0, pad=2.5)
        bar = fig.colorbar(image, cax=axes(bar_left, top, 22))
        bar.set_label(label, fontsize=6.7, labelpad=3.3)
        bar.ax.tick_params(labelsize=6)

    matrix('A', 108.5, 54, 680.5, 802.5, SEQ, 0, panels['A'].values.max(), 'Normalized |SHAP|')
    scores = panels['B']
    ax = axes(1096.5, 54, 648.5)
    ax.bar(range(len(scores)), scores.r2, color=BLUE, width=.75)
    ticks(ax, scores.index)
    ax.tick_params(axis='x', pad=2.3)
    ax.set_ylim(0, 1)
    ax.set_ylabel(r'Unified-model $\mathrm{R}^2$', fontsize=6.7)
    matrix('C', 108.5, 752.5, 680.5, 802.5, DIV, -1, 1, 'Spearman ρ')
    matrix('D', 1096.5, 752.5, 648.5, 1758, SEQ, 0, 1, 'Jaccard index')

    save(fig, 'Figure_5')
    with Image.open(FIG / 'Figure_5.png') as image:
        image.convert('RGB').save(FIG / 'Figure_5.tif', dpi=(dpi, dpi), compression='tiff_lzw')
    for letter, frame in panels.items():
        name = 'Figure_5' + letter
        record(name, frame.reset_index(), [name])


def place_compound_labels(fig, ax, points):
    """Place labels in physical points; preserve all data coordinates and areas.

    Candidate offsets are searched deterministically. Text rectangles must clear
    every marker disk by at least 3 pt and other labels by at least 2 pt.
    Thin leader lines identify distant labels, especially in the central cluster.
    """
    fig.canvas.draw();renderer=fig.canvas.get_renderer();unit=72/fig.dpi
    centers=ax.transData.transform(points[['C18HCE','FC8HL']].to_numpy())*unit
    radii=np.sqrt(1050*points.Smoothed_area_weight.to_numpy())/2
    bounds=ax.get_window_extent().bounds
    left,bottom,width,height=np.array(bounds)*unit
    limits=np.array([left+2,bottom+2,left+width-2,bottom+height-2])
    font=FontProperties(family='Arial',size=6.3)
    dims=np.array([renderer.get_text_width_height_descent(n,font,False)[:2] for n in points.compound_id])*unit
    dims[:,1]=np.maximum(dims[:,1],6.3)
    preferred={'X1':-35,'X2':35,'X3':-45,'X4':145,'X5':140,'X6':215,'X7':45,'X8':-45,
               'X9':-20,'X10':-55,'X11':-50,'X12':25,'X13':145,'X14':50,'X15':-45,'X16':-80,'X17':145,'X18':-135}
    candidates=[]
    for i,name in enumerate(points.compound_id):
        options=[]
        for distance in [12,16,20,25,31,38,46]:
            for angle in np.arange(0,360,15):
                theta=np.deg2rad(angle);delta=distance*np.array([np.cos(theta),np.sin(theta)])
                pos=centers[i]+delta;half=dims[i]/2
                box=np.r_[pos-half,pos+half]
                if np.any(box[:2]<limits[:2]) or np.any(box[2:]>limits[2:]):continue
                closest=np.maximum(box[:2],np.minimum(centers,box[2:]))
                clear=np.linalg.norm(closest-centers,axis=1)-radii
                if clear.min()<3:continue
                v=pos-centers[i];t=np.clip(((centers-centers[i])@v)/(v@v),0,1)
                d=np.linalg.norm(centers-(centers[i]+t[:,None]*v),axis=1)-radii
                crossed=sum(d[j]<1 for j in range(len(points)) if j!=i)
                angular=1-np.cos(np.deg2rad(angle-preferred[name]))
                options.append((distance+.9*angular+100*crossed,pos,box,clear.min()))
        candidates.append(sorted(options,key=lambda item:item[0]))
        assert candidates[-1],name
    base_order=sorted(range(len(points)),key=lambda i:len(candidates[i]))
    rng=np.random.default_rng(23);best=None
    for trial in range(80):
        order=base_order if trial==0 else rng.permutation(len(points))
        placed={};score=0
        for i in order:
            for cost,pos,box,clearance in candidates[i]:
                if any(np.all(box[:2]<other[2:]+2) and np.all(other[:2]<box[2:]+2) for _,other,_,_ in placed.values()):continue
                placed[i]=(pos,box,clearance,cost);score+=cost;break
            else:break
        if len(placed)==len(points) and (best is None or score<best[0]):best=(score,placed)
    assert best is not None,'No collision-free label assignment found'
    report=[];texts=[]
    for i,r in enumerate(points.itertuples()):
        pos,box,clearance,cost=best[1][i];delta=pos-centers[i]
        endpoint=np.maximum(box[:2],np.minimum(centers[i],box[2:]))
        direction=endpoint-centers[i];length=np.linalg.norm(direction);direction/=length
        start=centers[i]+direction*(radii[i]+1.2);end=endpoint-direction*1.0
        if length>radii[i]+3:
            segment=ax.transData.inverted().transform(np.array([start,end])/unit)
            ax.plot(segment[:,0],segment[:,1],color=GRAY,lw=.45,zorder=4)
        texts.append(ax.annotate(r.compound_id,(r.C18HCE,r.FC8HL),xytext=delta,textcoords='offset points',
            fontsize=6.3,ha='center',va='center',zorder=6))
        report.append({'compound_id':r.compound_id,'offset_points':delta.tolist(),
                       'label_box_points':box.tolist(),'bubble_clearance_points':float(clearance)})
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    actual_boxes=[];actual_clearances=[]
    for i,text in enumerate(texts):
        box=np.array(text.get_window_extent(renderer).extents)*unit
        closest=np.maximum(box[:2],np.minimum(centers,box[2:]))
        clearance=float((np.linalg.norm(closest-centers,axis=1)-radii).min())
        assert clearance>2,points.compound_id.iloc[i]
        assert not any(np.all(box[:2]<other[2:]) and np.all(other[:2]<box[2:]) for other in actual_boxes)
        actual_boxes.append(box);actual_clearances.append(clearance)
        report[i]['actual_label_box_points']=box.tolist()
        report[i]['actual_bubble_clearance_points']=clearance
    (AUDIT/'Figure_6A_label_layout.json').write_text(json.dumps({'labels':report,
        'label_count':18,'label_label_overlaps':0,'label_bubble_overlaps':0,
        'minimum_bubble_clearance_points':min(actual_clearances),
        'font_size_pt':6.3,'marker_size_factor':1050},indent=2),encoding='utf8')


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
    a.set_xlim(1.85,5.3);a.set_ylim(3.2,7.7);a.set_xlabel('Predicted RT, C18HCE (min)');a.set_ylabel('Predicted RT, FC8HL (min)')
    place_compound_labels(fig,a,points)
    key=fig.add_axes([.105,.475,.325,.065]);key.set_xlim(0,1);key.set_ylim(0,1);key.axis('off')
    for px,w in zip([.43,.67,.90],[.03,.10,.25]):
        key.scatter(px,.66,s=1050*w,color=BLUE,edgecolor='white',lw=.5,clip_on=False)
        key.text(px,-.03,f'{w:.2f}',ha='center',va='top',fontsize=5.8)
    key.text(.0,.52,'Smoothed\nweight',ha='left',va='center',fontsize=5.8)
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
    record('Figure_6A',points,['Figure_6A'],'All 18 coordinates and marker areas unchanged: 1050 × existing smoothed weight. Collision-avoiding labels, thin leaders, external size legend.')
    record('Figure_6B',compact,['Figure_4CD'],'Top four by saved Integrated_2D_score; six existing 0–1 columns, no new normalization or score. Mean CSS retained to support the unchanged body-text claim and compare retention suitability.')
    record('Figure_6C',pairs,['rescue9'],'Unchanged current nine illustrative pairs, Rs values, and display; no selection or recomputation in this pass.')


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
    parser=argparse.ArgumentParser();parser.add_argument('--only',choices=['3','4','5','6','all'],default='all');args=parser.parse_args()
    for folder in [FIG,DATA,AUDIT]:folder.mkdir(parents=True,exist_ok=True)
    style()
    functions={'3':figure3,'4':figure4,'5':figure5,'6':figure6}
    for key,fn in functions.items():
        if args.only in ['all',key]:fn();print('Exported',key,flush=True)
    for path,digest in INPUTS.items():assert sha(ROOT/path)==digest,path
    manifest_path=AUDIT/'plot_manifest.json'
    prior=json.loads(manifest_path.read_text(encoding='utf8')) if manifest_path.exists() else {'inputs':{},'panels':{},'figures':{}}
    prior['inputs'].update(INPUTS);prior['panels'].update(PANELS);prior['figures'].update(CHECKS)
    manifest_path.write_text(json.dumps(prior,ensure_ascii=False,indent=2),encoding='utf-8')
    contact_sheet()


if __name__=='__main__':main()
