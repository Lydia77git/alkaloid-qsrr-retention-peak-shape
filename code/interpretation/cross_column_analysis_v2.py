# Manuscript use: Figure 5; Figures S7 and S8.
# Inputs: frozen descriptor, SHAP or cross-column RT data. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: 42 where fitting is used. Typical runtime: seconds to minutes by column.
"""
QSRR Cross-Column Mechanism Comparison - Optimized v2
======================================================
Unified GBR (depth=4) | corr=0.85 | 20 features | no qed/sparse fr_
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
import json
import shap
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.feature_selection import RFE
from sklearn.impute import KNNImputer
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.base import clone
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

warnings.filterwarnings('ignore')
np.random.seed(42)

DATA_FILE = "data/mechanism_RT_data.csv"
OUTPUT = 'mechanism_analysis_output_v2'
import os; os.makedirs(OUTPUT, exist_ok=True)

RT_COLS = ['RT C18HCE','RT C18HD','RT C8CE','RT NBA','RT PHPCE','RT SILICA','RT XAmide','RT CYS','RT HSCX','RT FC8HL']
CORR_THRESH = 0.85
N_FEATURES = 20
MODEL_TEMPLATE = GradientBoostingRegressor(
    n_estimators=200, max_depth=4, learning_rate=0.05,
    subsample=0.85, random_state=42
)

# Load data
df = pd.read_csv(DATA_FILE, encoding='utf-8')

# Exclude sparse features + qed
fr_cols = [c for c in df.columns if c.startswith('fr_')]
sparse_fr = [c for c in fr_cols if (df[c] != 0).sum() < 5]
EXCLUDE = set(sparse_fr + ['qed'])

exclude_prefixes = ['NO.', 'RT ']
feature_cols = [c for c in df.columns
    if not any(c.startswith(p) for p in exclude_prefixes)
    and pd.api.types.is_numeric_dtype(df[c])
    and c not in EXCLUDE]

print(f"Data: {df.shape[0]} compounds, {len(feature_cols)} descriptors (after removing {len(EXCLUDE)} sparse/qed)")

# ============================================================
# Unified preprocessing
# ============================================================
def unified_preprocess(df, feature_cols, target_col):
    sub = df.dropna(subset=[target_col]).copy()
    y_orig = sub[target_col].values
    y = np.log1p(y_orig)
    
    X_df = sub[feature_cols].copy().replace([np.inf, -np.inf], np.nan)
    if X_df.isnull().sum().sum() > 0:
        X_df = pd.DataFrame(KNNImputer(n_neighbors=5).fit_transform(X_df), columns=feature_cols)
    
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_df), columns=feature_cols)
    
    corr = X_scaled.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [c for c in upper.columns if any(upper[c] > CORR_THRESH)]
    kept = [c for c in feature_cols if c not in to_drop]
    
    n_sel = min(N_FEATURES, len(kept))
    try:
        rfe = RFE(SVR(kernel='linear', C=100, max_iter=50000), n_features_to_select=n_sel, step=0.1)
        rfe.fit(X_scaled[kept].values, y)
        selected = [kept[i] for i in range(len(kept)) if rfe.support_[i]]
    except:
        from sklearn.feature_selection import mutual_info_regression
        mi = mutual_info_regression(X_scaled[kept].values, y, random_state=42)
        selected = pd.Series(mi, index=kept).nlargest(n_sel).index.tolist()
    
    return X_scaled[selected].values, y, y_orig, selected, scaler

# ============================================================
# Run all columns
# ============================================================
all_results = {}
all_shap = {}
all_features = {}
all_metrics = {}

for col in RT_COLS:
    short = col.replace('RT ', '')
    sub = df.dropna(subset=[col])
    if len(sub) < 30:
        print(f"  {short}: insufficient samples, skipping")
        continue
    
    print(f"\n  {short}...", end=' ', flush=True)
    X, y, y_orig, feats, scaler = unified_preprocess(df, feature_cols, col)
    
    # Fit full model for SHAP
    model = clone(MODEL_TEMPLATE)
    model.fit(X, y)
    
    # CV predictions
    y_pred = cross_val_predict(clone(MODEL_TEMPLATE), X, y,
        cv=KFold(5, shuffle=True, random_state=42))
    y_pred_orig = np.expm1(y_pred)
    r2 = r2_score(y_orig, y_pred_orig)
    mae = mean_absolute_error(y_orig, y_pred_orig)
    
    # SHAP
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    
    all_results[short] = {'X': X, 'y': y, 'y_orig': y_orig, 'features': feats, 'model': model}
    all_shap[short] = shap_values
    all_features[short] = feats
    all_metrics[short] = {'r2': round(r2, 4), 'mae': round(mae, 4), 'n': len(y_orig)}
    
    print(f"R²={r2:.4f} MAE={mae:.4f} n={len(y_orig)} feats={len(feats)}")

active_cols = list(all_results.keys())

# ============================================================
# Cross-column analysis
# ============================================================
print("\n\nCross-column analysis...")

# 1. SHAP importance (normalized)
all_feat_set = sorted(set(f for feats in all_features.values() for f in feats))
shap_imp = pd.DataFrame(0.0, index=all_feat_set, columns=active_cols)
shap_dir = pd.DataFrame(0.0, index=all_feat_set, columns=active_cols)

IMP_THRESHOLD = 0.03  # 3% threshold for direction display

for col in active_cols:
    sv = all_shap[col]
    feats = all_features[col]
    X = all_results[col]['X']
    mean_abs = np.abs(sv).mean(axis=0)
    total = mean_abs.sum()
    
    for i, f in enumerate(feats):
        norm_imp = mean_abs[i] / total if total > 0 else 0
        shap_imp.loc[f, col] = round(norm_imp, 4)
        
        # Direction: only compute if importance > threshold
        if norm_imp >= IMP_THRESHOLD and np.std(X[:, i]) > 0:
            corr_val = np.corrcoef(X[:, i], sv[:, i])[0, 1]
            shap_dir.loc[f, col] = round(corr_val, 3)

# 2. RT correlation
rt_full_cols = ['RT ' + c for c in active_cols]
rt_corr = df[rt_full_cols].corr(method='spearman').round(3)
rt_corr.index = active_cols
rt_corr.columns = active_cols

# 3. Jaccard similarity
jaccard = pd.DataFrame(0.0, index=active_cols, columns=active_cols)
for c1 in active_cols:
    for c2 in active_cols:
        s1, s2 = set(all_features[c1]), set(all_features[c2])
        jaccard.loc[c1, c2] = round(len(s1 & s2) / len(s1 | s2), 3) if len(s1 | s2) > 0 else 0

# 4. Top features per column
top_features = {}
for col in active_cols:
    top5 = shap_imp[col].nlargest(5)
    top_features[col] = [[f, round(v, 4)] for f, v in zip(top5.index, top5.values)]

# 5. Filter features for heatmap display: important in at least one column (>= 3%)
display_mask = shap_imp.max(axis=1) >= IMP_THRESHOLD
display_feats = shap_imp.index[display_mask].tolist()
# Sort by max importance
display_feats.sort(key=lambda f: -shap_imp.loc[f].max())

print(f"  Display features (>={IMP_THRESHOLD*100}% in any column): {len(display_feats)}")

# ============================================================
# Save results JSON
# ============================================================
output = {
    'model': 'GradientBoosting (depth=4, n=200, lr=0.05)',
    'params': {'corr_thresh': CORR_THRESH, 'n_features': N_FEATURES},
    'excluded': f'{len(EXCLUDE)} features (sparse fr_ + qed)',
    'cols': active_cols,
    'metrics': {c: all_metrics[c] for c in active_cols},
    'top': top_features,
    'display_feats': display_feats,
    'heatmap': {f: {c: float(shap_imp.loc[f, c]) for c in active_cols} for f in display_feats},
    'dirmap': {f: {c: float(shap_dir.loc[f, c]) for c in active_cols} for f in display_feats},
    'rt_corr': rt_corr.to_dict(),
    'jaccard': jaccard.to_dict(),
    'features': {c: list(all_features[c]) for c in active_cols},
}

with open(f'{OUTPUT}/results_v2.json', 'w') as f:
    json.dump(output, f, indent=2, ensure_ascii=False)

print(f"\nSaved to {OUTPUT}/results_v2.json")

# Print summary
print("\n" + "="*80)
print("SUMMARY")
print("="*80)
for col in active_cols:
    m = all_metrics[col]
    t = top_features[col]
    print(f"  {col:8s}  R²={m['r2']:.4f}  MAE={m['mae']:.4f}  n={m['n']:3d}  Top: {t[0][0]}({t[0][1]:.1%}), {t[1][0]}({t[1][1]:.1%})")
