# Manuscript use: Figure 5; Figures S7 and S8.
# Inputs: frozen descriptor, SHAP or cross-column RT data. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: 42 where fitting is used. Typical runtime: seconds to minutes by column.
"""
QSRR 跨色谱柱保留机理比较分析
=================================
统一pipeline + SHAP分析
"""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)


import pandas as pd
import numpy as np
import warnings
import os
import json
import shap
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, cross_val_predict, cross_val_score
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
)
from sklearn.svm import SVR
from sklearn.feature_selection import RFE
from sklearn.impute import KNNImputer
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

warnings.filterwarnings('ignore')
np.random.seed(42)

# ============================================================
# 配置
# ============================================================
DATA_FILE = "data/mechanism_RT_data.csv"
OUTPUT_DIR = "mechanism_analysis_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RT_COLS = [
    'RT C18HCE', 'RT C18HD', 'RT C8CE', 'RT NBA', 'RT PHPCE',
    'RT SILICA', 'RT XAmide', 'RT CYS', 'RT HSCX', 'RT FC8HL'
]

# 统一参数
CORR_THRESHOLD = 0.85

 # 略多一些以保证各柱都有足够信息
CANDIDATE_MODELS = {
    'GradientBoosting': GradientBoostingRegressor(
        n_estimators=150, max_depth=3, learning_rate=0.08,
        subsample=0.8, random_state=42
    ),
    'ExtraTrees': ExtraTreesRegressor(
        n_estimators=200, max_depth=None, min_samples_leaf=2, random_state=42, n_jobs=-1
    ),
    'RandomForest': RandomForestRegressor(
        n_estimators=200, max_depth=None, min_samples_leaf=2, random_state=42, n_jobs=-1
    ),
}
CV_FOLDS = 5  # Use 5-fold instead of LOO for speed

# ============================================================
# 数据处理（统一pipeline）
# ============================================================
def load_and_prepare(filepath):
    df = pd.read_csv(filepath, encoding='utf-8')
    exclude_prefixes = ['NO.', 'RT ']
    feature_cols = [
        c for c in df.columns
        if not any(c.startswith(p) for p in exclude_prefixes)
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    return df, feature_cols

def unified_preprocess(df, feature_cols, target_col, n_features=N_FEATURES, corr_thresh=CORR_THRESHOLD):
    """统一预处理：相同阈值、相同特征选择方法、相同特征数"""
    sub = df.dropna(subset=[target_col]).copy()
    y_orig = sub[target_col].values
    y = np.log1p(y_orig)
    
    X_df = sub[feature_cols].copy().replace([np.inf, -np.inf], np.nan)
    if X_df.isnull().sum().sum() > 0:
        X_df = pd.DataFrame(
            KNNImputer(n_neighbors=5).fit_transform(X_df),
            columns=feature_cols
        )
    
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_df), columns=feature_cols)
    
    # 去相关
    corr = X_scaled.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [c for c in upper.columns if any(upper[c] > corr_thresh)]
    kept_cols = [c for c in feature_cols if c not in to_drop]
    
    # SVR-RFE
    n_sel = min(n_features, len(kept_cols))
    try:
        rfe = RFE(SVR(kernel='linear', C=100, max_iter=50000), n_features_to_select=n_sel, step=0.1)
        rfe.fit(X_scaled[kept_cols].values, y)
        selected = [kept_cols[i] for i in range(len(kept_cols)) if rfe.support_[i]]
    except:
        from sklearn.feature_selection import mutual_info_regression
        mi = mutual_info_regression(X_scaled[kept_cols].values, y, random_state=42)
        selected = pd.Series(mi, index=kept_cols).nlargest(n_sel).index.tolist()
    
    X = X_scaled[selected].values
    return X, y, y_orig, selected, scaler

# ============================================================
# Step 1: 筛选统一算法
# ============================================================
def select_unified_model(df, feature_cols):
    """对所有柱子×所有候选算法做LOO-CV，选全局最稳定的"""
    print("=" * 70)
    print("Step 1: 筛选统一算法")
    print("=" * 70)
    
    score_matrix = {}  # {model_name: {col: r2}}
    
    for model_name, model_template in CANDIDATE_MODELS.items():
        score_matrix[model_name] = {}
        for col in RT_COLS:
            sub = df.dropna(subset=[col])
            if len(sub) < 30:
                continue
            try:
                X, y, y_orig, feats, _ = unified_preprocess(df, feature_cols, col)
                from sklearn.base import clone
                model = clone(model_template)
                y_pred = cross_val_predict(model, X, y, cv=KFold(n_splits=CV_FOLDS, shuffle=True, random_state=42), n_jobs=-1)
                y_pred_orig = np.expm1(y_pred)
                r2 = r2_score(y_orig, y_pred_orig)
                mae = mean_absolute_error(y_orig, y_pred_orig)
                score_matrix[model_name][col] = {'r2': r2, 'mae': mae}
                print(f"  {model_name:20s} | {col:12s} | R²={r2:.4f} | MAE={mae:.4f}")
            except Exception as e:
                print(f"  {model_name:20s} | {col:12s} | FAILED: {e}")
                score_matrix[model_name][col] = {'r2': -1, 'mae': 99}
    
    # 选择标准：所有柱子R²的最小值最大（worst-case最好）
    print("\n--- 算法汇总 ---")
    best_model_name = None
    best_min_r2 = -np.inf
    
    for model_name, cols_scores in score_matrix.items():
        r2_vals = [v['r2'] for v in cols_scores.values()]
        min_r2 = min(r2_vals)
        mean_r2 = np.mean(r2_vals)
        print(f"  {model_name:20s} | min R²={min_r2:.4f} | mean R²={mean_r2:.4f}")
        if min_r2 > best_min_r2:
            best_min_r2 = min_r2
            best_model_name = model_name
    
    print(f"\n✅ 选定统一算法: {best_model_name} (worst-case R²={best_min_r2:.4f})")
    return best_model_name, score_matrix

# ============================================================
# Step 2: 统一建模 + SHAP
# ============================================================
def run_unified_shap(df, feature_cols, model_name):
    print("\n" + "=" * 70)
    print(f"Step 2: 统一建模 + SHAP ({model_name})")
    print("=" * 70)
    
    from sklearn.base import clone
    model_template = CANDIDATE_MODELS[model_name]
    
    all_results = {}
    all_shap_values = {}
    all_features_used = {}
    all_metrics = {}
    
    for col in RT_COLS:
        sub = df.dropna(subset=[col])
        if len(sub) < 30:
            print(f"  {col}: 样本不足, 跳过")
            continue
        
        print(f"\n  Processing {col}...")
        X, y, y_orig, feats, scaler = unified_preprocess(df, feature_cols, col)
        
        model = clone(model_template)
        model.fit(X, y)
        
        # LOO predictions
        y_pred = cross_val_predict(clone(model_template), X, y, cv=KFold(n_splits=CV_FOLDS, shuffle=True, random_state=42), n_jobs=-1)
        y_pred_orig = np.expm1(y_pred)
        r2 = r2_score(y_orig, y_pred_orig)
        mae = mean_absolute_error(y_orig, y_pred_orig)
        
        # SHAP
        if model_name in ['GradientBoosting', 'ExtraTrees', 'RandomForest']:
            explainer = shap.TreeExplainer(model)
        else:
            explainer = shap.KernelExplainer(model.predict, X)
        
        shap_values = explainer.shap_values(X)
        
        # 存储
        all_results[col] = {
            'model': model, 'X': X, 'y': y, 'y_orig': y_orig,
            'features': feats, 'scaler': scaler,
            'y_pred_orig': y_pred_orig
        }
        all_shap_values[col] = shap_values
        all_features_used[col] = feats
        all_metrics[col] = {'r2': r2, 'mae': mae, 'n_samples': len(y_orig)}
        
        print(f"    R²={r2:.4f}, MAE={mae:.4f}, n={len(y_orig)}, features={len(feats)}")
    
    return all_results, all_shap_values, all_features_used, all_metrics

# ============================================================
# Step 3: 跨柱分析
# ============================================================
def cross_column_analysis(df, all_results, all_shap_values, all_features_used, all_metrics):
    print("\n" + "=" * 70)
    print("Step 3: 跨柱比较分析")
    print("=" * 70)
    
    active_cols = [c for c in RT_COLS if c in all_results]
    
    # --- 3a. SHAP importance matrix ---
    all_feats = sorted(set(f for feats in all_features_used.values() for f in feats))
    
    shap_importance = pd.DataFrame(0.0, index=all_feats, columns=active_cols)
    shap_direction = pd.DataFrame(0.0, index=all_feats, columns=active_cols)
    
    for col in active_cols:
        sv = all_shap_values[col]
        feats = all_features_used[col]
        mean_abs = np.abs(sv).mean(axis=0)
        # direction: mean(shap * feature_value sign) -> positive = feature↑ -> RT↑
        X = all_results[col]['X']
        mean_shap = sv.mean(axis=0)
        
        for i, f in enumerate(feats):
            shap_importance.loc[f, col] = mean_abs[i]
            # Correlation of SHAP with feature value for direction
            if np.std(X[:, i]) > 0:
                corr_val = np.corrcoef(X[:, i], sv[:, i])[0, 1]
                shap_direction.loc[f, col] = corr_val
    
    # Normalize per column (rank-based for fair comparison)
    shap_importance_norm = shap_importance.copy()
    for col in active_cols:
        vals = shap_importance_norm[col]
        total = vals.sum()
        if total > 0:
            shap_importance_norm[col] = vals / total
    
    # --- 3b. Feature overlap (Jaccard) ---
    jaccard = pd.DataFrame(0.0, index=active_cols, columns=active_cols)
    for i, c1 in enumerate(active_cols):
        for j, c2 in enumerate(active_cols):
            s1 = set(all_features_used[c1])
            s2 = set(all_features_used[c2])
            jaccard.loc[c1, c2] = len(s1 & s2) / len(s1 | s2) if len(s1 | s2) > 0 else 0
    
    # --- 3c. RT correlation between columns ---
    rt_data = df[active_cols].copy()
    rt_corr = rt_data.corr(method='spearman')
    
    # --- 3d. Top features per column ---
    top_features_per_col = {}
    for col in active_cols:
        top5 = shap_importance[col].nlargest(5)
        top_features_per_col[col] = list(zip(top5.index, top5.values))
    
    return {
        'shap_importance': shap_importance,
        'shap_importance_norm': shap_importance_norm,
        'shap_direction': shap_direction,
        'jaccard': jaccard,
        'rt_corr': rt_corr,
        'top_features': top_features_per_col,
        'active_cols': active_cols,
        'all_feats': all_feats,
    }

# ============================================================
# Step 4: 生成图表
# ============================================================
def generate_plots(analysis, all_results, all_shap_values, all_metrics):
    active_cols = analysis['active_cols']
    short_names = [c.replace('RT ', '') for c in active_cols]
    
    # --- Fig 1: 模型性能汇总 ---
    fig, ax = plt.subplots(figsize=(10, 5))
    r2_vals = [all_metrics[c]['r2'] for c in active_cols]
    mae_vals = [all_metrics[c]['mae'] for c in active_cols]
    x = np.arange(len(active_cols))
    bars = ax.bar(x, r2_vals, color='#4C78A8', alpha=0.85)
    ax.axhline(0.75, color='red', linestyle='--', alpha=0.5, label='R²=0.75 threshold')
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=45, ha='right')
    ax.set_ylabel('LOO-CV R²')
    ax.set_title('Unified Model Performance Across Columns')
    ax.legend()
    for i, v in enumerate(r2_vals):
        ax.text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=8)
    plt.tight_layout()
    fig.savefig(f'{OUTPUT_DIR}/fig1_model_performance.png', dpi=200)
    plt.close()
    
    # --- Fig 2: SHAP importance heatmap (normalized) ---
    imp = analysis['shap_importance_norm']
    # Filter to features that are top-5 in at least one column
    top_mask = pd.Series(False, index=imp.index)
    for col in active_cols:
        top5_idx = imp[col].nlargest(7).index
        top_mask[top5_idx] = True
    imp_filtered = imp.loc[top_mask].copy()
    
    # Sort by mean importance
    imp_filtered = imp_filtered.loc[imp_filtered.mean(axis=1).sort_values(ascending=True).index]
    
    fig, ax = plt.subplots(figsize=(12, max(6, len(imp_filtered) * 0.35)))
    im = ax.imshow(imp_filtered.values, aspect='auto', cmap='YlOrRd', interpolation='nearest')
    ax.set_xticks(range(len(active_cols)))
    ax.set_xticklabels(short_names, rotation=45, ha='right')
    ax.set_yticks(range(len(imp_filtered)))
    ax.set_yticklabels(imp_filtered.index, fontsize=8)
    ax.set_title('Normalized SHAP Feature Importance Across Columns')
    plt.colorbar(im, ax=ax, label='Normalized |SHAP|', shrink=0.8)
    plt.tight_layout()
    fig.savefig(f'{OUTPUT_DIR}/fig2_shap_heatmap.png', dpi=200)
    plt.close()
    
    # --- Fig 3: SHAP direction heatmap ---
    direction = analysis['shap_direction']
    dir_filtered = direction.loc[top_mask].copy()
    dir_filtered = dir_filtered.loc[imp_filtered.index]
    
    fig, ax = plt.subplots(figsize=(12, max(6, len(dir_filtered) * 0.35)))
    vmax = max(abs(dir_filtered.values.min()), abs(dir_filtered.values.max()), 0.5)
    im = ax.imshow(dir_filtered.values, aspect='auto', cmap='RdBu_r', 
                   interpolation='nearest', vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(active_cols)))
    ax.set_xticklabels(short_names, rotation=45, ha='right')
    ax.set_yticks(range(len(dir_filtered)))
    ax.set_yticklabels(dir_filtered.index, fontsize=8)
    ax.set_title('SHAP Direction: Red=Feature↑→RT↑, Blue=Feature↑→RT↓')
    plt.colorbar(im, ax=ax, label='Corr(feature, SHAP)', shrink=0.8)
    plt.tight_layout()
    fig.savefig(f'{OUTPUT_DIR}/fig3_shap_direction.png', dpi=200)
    plt.close()
    
    # --- Fig 4: Column clustering (RT correlation + dendrogram) ---
    from scipy.cluster.hierarchy import dendrogram
    rt_corr = analysis['rt_corr']
    # Use 1 - |corr| as distance
    dist = 1 - rt_corr.abs().values
    np.fill_diagonal(dist, 0)
    dist = (dist + dist.T) / 2  # symmetrize
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method='ward')
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Dendrogram
    dn = dendrogram(Z, labels=short_names, ax=axes[0], leaf_rotation=45)
    axes[0].set_title('Column Clustering (Ward, 1-|Spearman ρ|)')
    axes[0].set_ylabel('Distance')
    
    # RT correlation heatmap
    im = axes[1].imshow(rt_corr.values, cmap='coolwarm', vmin=-1, vmax=1)
    axes[1].set_xticks(range(len(active_cols)))
    axes[1].set_xticklabels(short_names, rotation=45, ha='right', fontsize=8)
    axes[1].set_yticks(range(len(active_cols)))
    axes[1].set_yticklabels(short_names, fontsize=8)
    axes[1].set_title('Spearman Correlation of RT Values')
    plt.colorbar(im, ax=axes[1], shrink=0.8)
    
    plt.tight_layout()
    fig.savefig(f'{OUTPUT_DIR}/fig4_column_clustering.png', dpi=200)
    plt.close()
    
    # --- Fig 5: Jaccard similarity ---
    jaccard = analysis['jaccard']
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(jaccard.values, cmap='Greens', vmin=0, vmax=1)
    ax.set_xticks(range(len(active_cols)))
    ax.set_xticklabels(short_names, rotation=45, ha='right')
    ax.set_yticks(range(len(active_cols)))
    ax.set_yticklabels(short_names)
    for i in range(len(active_cols)):
        for j in range(len(active_cols)):
            ax.text(j, i, f'{jaccard.values[i, j]:.2f}', ha='center', va='center', fontsize=7)
    ax.set_title('Feature Set Jaccard Similarity Between Columns')
    plt.colorbar(im, ax=ax, label='Jaccard Index', shrink=0.8)
    plt.tight_layout()
    fig.savefig(f'{OUTPUT_DIR}/fig5_jaccard.png', dpi=200)
    plt.close()
    
    # --- Fig 6: Per-column SHAP beeswarm (top 3 columns as example) ---
    for col in active_cols[:3]:
        short = col.replace('RT ', '')
        feats = all_results[col]['features']
        sv = all_shap_values[col]
        X = all_results[col]['X']
        
        fig, ax = plt.subplots(figsize=(8, 6))
        # Manual beeswarm-like: horizontal strip plot
        n_feats = len(feats)
        feat_imp_order = np.argsort(np.abs(sv).mean(axis=0))[::-1]
        
        for rank, idx in enumerate(feat_imp_order[:10]):
            y_pos = rank
            vals = sv[:, idx]
            feat_vals = X[:, idx]
            # color by feature value
            ax.scatter(vals, np.full_like(vals, y_pos) + np.random.uniform(-0.2, 0.2, len(vals)),
                      c=feat_vals, cmap='coolwarm', s=8, alpha=0.6, edgecolors='none')
        
        ax.set_yticks(range(min(10, n_feats)))
        ax.set_yticklabels([feats[i] for i in feat_imp_order[:10]], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel('SHAP value')
        ax.set_title(f'SHAP Summary - {short}')
        ax.axvline(0, color='grey', linewidth=0.5)
        plt.tight_layout()
        fig.savefig(f'{OUTPUT_DIR}/fig6_shap_beeswarm_{short}.png', dpi=200)
        plt.close()
    
    print(f"\n✅ 图表已保存到 {OUTPUT_DIR}/")

# ============================================================
# Main
# ============================================================
def main():
    df, feature_cols = load_and_prepare(DATA_FILE)
    print(f"数据: {df.shape[0]} 化合物, {len(feature_cols)} 描述符, {len(RT_COLS)} 色谱柱")
    
    # Step 1
    best_model_name, score_matrix = select_unified_model(df, feature_cols)
    
    # Step 2
    all_results, all_shap_values, all_features_used, all_metrics = \
        run_unified_shap(df, feature_cols, best_model_name)
    
    # Step 3
    analysis = cross_column_analysis(df, all_results, all_shap_values, all_features_used, all_metrics)
    
    # Step 4
    generate_plots(analysis, all_results, all_shap_values, all_metrics)
    
    # Save data for visualization
    results_json = {
        'model_name': best_model_name,
        'metrics': {col: {k: float(v) for k, v in m.items()} for col, m in all_metrics.items()},
        'shap_importance_norm': analysis['shap_importance_norm'].to_dict(),
        'shap_direction': analysis['shap_direction'].to_dict(),
        'jaccard': analysis['jaccard'].to_dict(),
        'rt_corr': analysis['rt_corr'].to_dict(),
        'top_features': {col: [(f, float(v)) for f, v in items] 
                        for col, items in analysis['top_features'].items()},
        'score_matrix': {mn: {col: {k: float(v) for k,v in scores.items()} 
                        for col, scores in cols.items()} 
                        for mn, cols in score_matrix.items()},
        'features_used': {col: list(feats) for col, feats in all_features_used.items()},
    }
    
    with open(f'{OUTPUT_DIR}/analysis_results.json', 'w') as f:
        json.dump(results_json, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ 完整结果已保存到 {OUTPUT_DIR}/analysis_results.json")
    return results_json

if __name__ == '__main__':
    results = main()
