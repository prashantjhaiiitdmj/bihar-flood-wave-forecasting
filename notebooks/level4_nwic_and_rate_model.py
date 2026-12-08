import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

panel = pd.read_csv('bihar_multiyear_spatiotemporal_panel_2021_2026.csv')
chronic = pd.read_csv('bihar_526_blocks_6yr_chronic_index.csv')[['object_id', 'nearest_rwl_station']]
panel = panel.merge(chronic, on='object_id', how='left')

# Load NWIC hourly river water levels (2021-2026)
rwl21 = pd.read_csv('rwl_tel_hr_bihar_999_2021_2025.csv', usecols=['Station', 'Data Acquisition Time', 'River Water Level Telemetry Hourly (meter)'])
rwl26 = pd.read_csv('rwl_tel_hr_bihar_999_2026_2030.csv', usecols=['Station', 'Data Acquisition Time', 'River Water Level Telemetry Hourly (meter)'])
rwl = pd.concat([rwl21, rwl26], ignore_index=True)
rwl.columns = ['station', 'dt', 'wl']
rwl['wl'] = pd.to_numeric(rwl['wl'], errors='coerce')
rwl = rwl.dropna(subset=['wl'])
rwl['date'] = pd.to_datetime(rwl['dt'], errors='coerce').dt.strftime('%Y-%m-%d')
daily_wl = rwl.groupby(['station', 'date'], as_index=False)['wl'].max()

# Compute station-specific baseline & 3-day rise prior to target_date
daily_wl = daily_wl.sort_values(['station', 'date'])
daily_wl['wl_mean_st'] = daily_wl.groupby('station')['wl'].transform('median')
daily_wl['wl_anom'] = daily_wl['wl'] - daily_wl['wl_mean_st']
daily_wl['wl_rise_3d'] = daily_wl.groupby('station')['wl'].diff(3).fillna(0)
# Shift by 1 day so strictly pre-target telemetry is used (zero leakage)
daily_wl['wl_anom_lag'] = daily_wl.groupby('station')['wl_anom'].shift(1).fillna(0)
daily_wl['wl_rise_lag'] = daily_wl.groupby('station')['wl_rise_3d'].shift(1).fillna(0)

panel = panel.merge(daily_wl[['station', 'date', 'wl_anom_lag', 'wl_rise_lag']], left_on=['nearest_rwl_station', 'target_date'], right_on=['station', 'date'], how='left')
panel['wl_anom_lag'] = panel['wl_anom_lag'].fillna(0)
panel['wl_rise_lag'] = panel['wl_rise_lag'].fillna(0)

# Rate-normalized target: daily inundation change rate (%/day)
panel['rate_df'] = (panel['target_flood_pct'] - panel['self_flood_lag1']) / panel['lag_days'].clip(lower=1)

train = panel[panel['year'] < 2026].copy()
test = panel[panel['year'] == 2026].copy().reset_index(drop=True)

feats = ['self_flood_lag1', 'neighbor_flood_lag1', 'spatial_gradient', 'doy', 'block_lat', 'block_lon', 'dist_to_station_km', 'wl_anom_lag', 'wl_rise_lag', 'rail_km', 'road_km']

ridge = Ridge(alpha=10.0).fit(train[feats], train['rate_df'])
pred_ridge = np.clip(test['self_flood_lag1'] + ridge.predict(test[feats]) * test['lag_days'], 0, 100)

gbr_rate = GradientBoostingRegressor(n_estimators=250, learning_rate=0.03, max_depth=3, subsample=0.8, random_state=42).fit(train[feats], train['rate_df'])
pred_gbr_rate = np.clip(test['self_flood_lag1'] + gbr_rate.predict(test[feats]) * test['lag_days'], 0, 100)

print('=== NWIC-Integrated Rate-Normalized Models on 2026 Test (N=21,566) ===')
for name, p in [('Naive Persistence', test['self_flood_lag1']), ('NWIC-Ridge Rate STAR', pred_ridge), ('NWIC-GBR Rate STAR', pred_gbr_rate)]:
    print(f'{name:24s} -> R2: {r2_score(test["target_flood_pct"], p):.4f} | RMSE: {np.sqrt(mean_squared_error(test["target_flood_pct"], p)):.4f} | MAE: {mean_absolute_error(test["target_flood_pct"], p):.4f}')

# Check Rising-Limb Onset Events (where flood expanded > 3%)
onset = (test['target_flood_pct'] - test['self_flood_lag1']) > 3.0
print(f'\n=== Rapid Flood Onset Events (Delta F > +3%, n={onset.sum()}) ===')
for name, p in [('Naive Persistence', test.loc[onset, 'self_flood_lag1']), ('NWIC-Ridge Rate STAR', pred_ridge[onset]), ('NWIC-GBR Rate STAR', pred_gbr_rate[onset])]:
    print(f'{name:24s} -> RMSE: {np.sqrt(mean_squared_error(test.loc[onset, "target_flood_pct"], p)):.4f} | MAE: {mean_absolute_error(test.loc[onset, "target_flood_pct"], p):.4f}')

# Feature importances of NWIC-GBR Rate model
imp = pd.Series(gbr_rate.feature_importances_, index=feats).sort_values(ascending=False)
print('\n=== NWIC-GBR Rate Feature Importances ===')
print(imp.round(4).to_string())
