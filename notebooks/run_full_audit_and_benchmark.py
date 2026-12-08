import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

print('='*75)
print('LEVEL 1: DATA & ARITHMETIC CONSISTENCY AUDIT')
print('='*75)

panel = pd.read_csv('bihar_multiyear_spatiotemporal_panel_2021_2026.csv')
chronic = pd.read_csv('bihar_526_blocks_6yr_chronic_index.csv')
master533 = pd.read_csv('bihar_533_blocks_flood_master.csv')

print(f'Panel Total Rows: {len(panel):,}')
print(f'Unique Blocks: {panel["object_id"].nunique()}')
print(f'Train Rows (2021-2025): {(panel["year"] < 2026).sum():,}')
print(f'Test Rows (2026): {(panel["year"] == 2026).sum():,}')

print('\n--- Year-by-Year Panel Transition & Lag Audit ---')
audit_rows = []
for yr, grp in panel.groupby('year'):
    audit_rows.append({
        'Year': yr, 'Target_Dates': grp['target_date'].nunique(),
        'Blocks': grp['object_id'].nunique(), 'Transitions_N': len(grp),
        'Min_Lag_d': grp['lag_days'].min(), 'Med_Lag_d': grp['lag_days'].median(),
        'Max_Lag_d': grp['lag_days'].max(), 'Mean_Target_Flood_%': round(grp['target_flood_pct'].mean(), 3)
    })
print(pd.DataFrame(audit_rows).to_string(index=False))

print('\n--- Reconciling 2026 Mean Peak Inundation (5.93% vs 5.12%) ---')
print(f'chronic peak_flood_pct_2026 mean (526 blocks): {chronic["peak_flood_pct_2026"].mean():.4f}%')
print(f'master533 peak_flood_pct_2026 mean (533 blocks): {master533["peak_flood_pct_2026"].mean():.4f}%')
print(f'chronic mean_flood_pct_2026 mean (526 blocks): {chronic["mean_flood_pct_2026"].mean():.4f}%')
print(f'North Bihar (Lat>=25.50, n={(chronic["block_lat"]>=25.5).sum()}): {chronic.loc[chronic["block_lat"]>=25.5, "peak_flood_pct_2026"].mean():.4f}%')
print(f'South Bihar (Lat<25.50, n={(chronic["block_lat"]<25.5).sum()}): {chronic.loc[chronic["block_lat"]<25.5, "peak_flood_pct_2026"].mean():.4f}%')
p26 = panel[panel['year'] == 2026]
max_from_panel = p26.groupby('object_id')[['self_flood_lag1', 'target_flood_pct']].max().max(axis=1)
print(f'Max across all 42 snapshots in 2026 panel (526 blocks): {max_from_panel.mean():.4f}%')

print('\n' + '='*75)
print('LEVEL 2: 5-MODEL BENCHMARKING ON UNSEEN 2026 TEST SET')
print('='*75)

train = panel[panel['year'] < 2026].copy()
test = panel[panel['year'] == 2026].copy()
y_train = train['target_flood_pct'].values
y_test = test['target_flood_pct'].values

def eval_preds(name, y_true, y_pred):
    return {'Model': name, 'R2': round(r2_score(y_true, y_pred), 4), 'RMSE': round(np.sqrt(mean_squared_error(y_true, y_pred)), 4), 'MAE': round(mean_absolute_error(y_true, y_pred), 4)}

feat_full = ['self_flood_lag1', 'neighbor_flood_lag1', 'spatial_gradient', 'lag_days', 'doy', 'block_lat', 'block_lon', 'dist_to_station_km', 'rail_km', 'road_km']
feat_nospat = ['self_flood_lag1', 'lag_days', 'doy', 'block_lat', 'block_lon', 'dist_to_station_km', 'rail_km', 'road_km']

results = []
results.append(eval_preds('1. Naive Persistence (F_i,t-1)', y_test, test['self_flood_lag1'].values))
results.append(eval_preds('2. Spatial Persistence (W*F_j,t-1)', y_test, test['neighbor_flood_lag1'].values))
ols = LinearRegression().fit(train[feat_full], y_train)
results.append(eval_preds('3. Linear STAR (OLS Full)', y_test, ols.predict(test[feat_full])))
gbr_nospat = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=5, random_state=42).fit(train[feat_nospat], y_train)
results.append(eval_preds('4. GBR (Non-Spatial Ablation)', y_test, gbr_nospat.predict(test[feat_nospat])))
gbr_full = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=5, random_state=42).fit(train[feat_full], y_train)
pred_gbr_full = gbr_full.predict(test[feat_full])
results.append(eval_preds('5. GBR (Full Spatio-Temporal)', y_test, pred_gbr_full))
rf_full = RandomForestRegressor(n_estimators=200, max_depth=12, n_jobs=-1, random_state=42).fit(train[feat_full], y_train)
results.append(eval_preds('6. Random Forest (Full ST)', y_test, rf_full.predict(test[feat_full])))
print(pd.DataFrame(results).to_string(index=False))

print('\n--- Forecast Horizon Breakdown (2026 Test Set by lag_days) ---')
test['pred_gbr'] = pred_gbr_full
test['horizon_bin'] = pd.cut(test['lag_days'], bins=[0, 4, 8, 100], labels=['1-4 days', '5-8 days', '>8 days'])
for hbin, grp in test.groupby('horizon_bin', observed=False):
    if len(grp) > 0:
        print(f'Horizon {str(hbin):8s} (n={len(grp):5,}): Persistence R2={r2_score(grp["target_flood_pct"], grp["self_flood_lag1"]):.4f} (RMSE={np.sqrt(mean_squared_error(grp["target_flood_pct"], grp["self_flood_pct"] if False else grp["self_flood_lag1"])):.3f}) | Full GBR R2={r2_score(grp["target_flood_pct"], grp["pred_gbr"]):.4f} (RMSE={np.sqrt(mean_squared_error(grp["target_flood_pct"], grp["pred_gbr"])):.3f})')

print('\n--- Spatial Generalization: Leave-One-Region-Out ---')
for rname, cond in [('Train South -> Test North', panel['block_lat'] >= 25.5), ('Train North -> Test South', panel['block_lat'] < 25.5)]:
    tr_s, te_s = panel[~cond], panel[cond]
    m_s = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=5, random_state=42).fit(tr_s[feat_full], tr_s['target_flood_pct'])
    pr_s = m_s.predict(te_s[feat_full])
    print(f'{rname:26s} (n={len(te_s):6,}): Persistence R2={r2_score(te_s["target_flood_pct"], te_s["self_flood_lag1"]):.4f} | Full GBR R2={r2_score(te_s["target_flood_pct"], pr_s):.4f} (RMSE={np.sqrt(mean_squared_error(te_s["target_flood_pct"], pr_s)):.3f})')
