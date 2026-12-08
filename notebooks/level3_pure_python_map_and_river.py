import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from matplotlib.collections import PolyCollection
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# 1. Parse WKT MULTIPOLYGON / POLYGON directly with pure Python + matplotlib
def parse_wkt_polys(wkt_str):
    polys = []
    for ring in re.findall(r'\(([0-9.,\s-]+)\)', str(wkt_str)):
        pts = []
        for pair in ring.split(','):
            parts = pair.strip().split()
            if len(parts) >= 2:
                pts.append((float(parts[0]), float(parts[1])))
        if len(pts) >= 3:
            polys.append(pts)
    return polys

bm = pd.read_csv('BharatMaps_variables_FOHoK7T.csv')
chronic = pd.read_csv('bihar_526_blocks_6yr_chronic_index.csv')
merged = bm.merge(chronic[['object_id', 'years_flooded_above_10pct', 'mean_6yr_peak_flood_pct', 'max_6yr_peak_flood_pct', 'block_lat', 'block_lon', 'nearest_rwl_station']], on='object_id', how='inner')

all_polys = []
all_vals = []
for _, row in merged.iterrows():
    rings = parse_wkt_polys(row['geometry'])
    for r in rings:
        all_polys.append(r)
        all_vals.append(row['mean_6yr_peak_flood_pct'])

fig, ax = plt.subplots(figsize=(12, 8.8), dpi=300)
fig.patch.set_facecolor('white')
ax.set_facecolor('#F4F7FA')

norm = mcolors.Normalize(vmin=0, vmax=40)
cmap = plt.get_cmap('YlOrRd')
pc = PolyCollection(all_polys, array=np.array(all_vals), cmap=cmap, norm=norm, edgecolors='#64748B', linewidths=0.35, zorder=2)
ax.add_collection(pc)

cbar = plt.colorbar(pc, ax=ax, shrink=0.58, pad=0.02)
cbar.set_label('6-Year Mean Peak Subdistrict Inundation (%) [2021-2026]', fontsize=8.5, fontweight='bold')

# North vs South Bihar divider
ax.axhline(25.50, xmin=0.03, xmax=0.97, color='#0F294A', linestyle='--', linewidth=1.0, alpha=0.85, zorder=4)
ax.text(83.35, 25.54, 'North Bihar Plains (Lat >= 25.50 N | n = 311 blocks)', fontsize=8, fontweight='bold', color='#0F294A', zorder=5)
ax.text(83.35, 25.41, 'South Bihar Plains (Lat < 25.50 N | n = 215 blocks)', fontsize=8, fontweight='bold', color='#475569', zorder=5)

# Highlight Top 10 Chronic Hotspots
top10 = merged.sort_values('mean_6yr_peak_flood_pct', ascending=False).head(10)
offsets = [(22, 16), (-115, -18), (16, -28), (-45, -30), (18, 22), (-95, 22), (16, -8), (-15, 32), (24, -10), (-110, 6)]
for idx, (_, row) in enumerate(top10.iterrows()):
    ax.scatter(row['block_lon'], row['block_lat'], s=36, color='#7F1D1D', edgecolor='white', linewidth=0.8, zorder=6)
    ax.annotate(f"#{idx+1} {row['sdtname']} ({row['mean_6yr_peak_flood_pct']:.1f}%)",
                xy=(row['block_lon'], row['block_lat']), xytext=offsets[idx], textcoords='offset points',
                fontsize=7.2, fontweight='bold', color='#0F172A',
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='#CBD5E1', alpha=0.94),
                arrowprops=dict(arrowstyle='->', color='#334155', lw=0.75), zorder=7)

ax.set_xlim(83.2, 88.6)
ax.set_ylim(24.2, 27.65)
ax.set_xlabel('Longitude (E)', fontsize=9.5, fontweight='bold')
ax.set_ylabel('Latitude (N)', fontsize=9.5, fontweight='bold')
ax.set_title('Figure 1: Subdistrict-Level Chronic Flood Inundation Across Bihar (2021-2026)\nReal Administrative Boundaries (N = 526 Active Community Development Blocks)', fontsize=11.5, fontweight='bold', color='#0F294A', pad=12)
fig.text(0.10, 0.015, 'Source: Authors\' calculations from FMISC Bihar (2021-2026) and Bharat Maps Subdistrict Polygons.', fontsize=7.5, color='#475569', style='italic')
plt.tight_layout(rect=[0, 0.025, 1, 1])
plt.savefig('Bihar_Real_526_Blocks_Map.png', dpi=300)
print('SAVED REAL 526-BLOCK MAP: Bihar_Real_526_Blocks_Map.png')

# 2. Test Residual Change (Delta F) & Active Flood Transitions
panel = pd.read_csv('bihar_multiyear_spatiotemporal_panel_2021_2026.csv')
panel['delta_f'] = panel['target_flood_pct'] - panel['self_flood_lag1']
train = panel[panel['year'] < 2026].copy()
test = panel[panel['year'] == 2026].copy().reset_index(drop=True)

feat_full = ['self_flood_lag1', 'neighbor_flood_lag1', 'spatial_gradient', 'lag_days', 'doy', 'block_lat', 'block_lon', 'dist_to_station_km', 'rail_km', 'road_km']
gbr_delta = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=42).fit(train[feat_full], train['delta_f'])
pred_level = np.clip(test['self_flood_lag1'].values + gbr_delta.predict(test[feat_full]), 0, 100)

print('\n--- Residual-Change Model (F_t = F_t-1 + GBR(Delta F)) on 2026 Test ---')
print(f'All 2026 Test (n={len(test):,}): R2={r2_score(test["target_flood_pct"], pred_level):.4f} | RMSE={np.sqrt(mean_squared_error(test["target_flood_pct"], pred_level)):.4f} | MAE={mean_absolute_error(test["target_flood_pct"], pred_level):.4f}')

mask = (test['self_flood_lag1'] > 2.0) | (test['target_flood_pct'] > 2.0)
print(f'Active Flood Zone (>2% flooded, n={mask.sum():,}): Persistence R2={r2_score(test.loc[mask, "target_flood_pct"], test.loc[mask, "self_flood_lag1"]):.4f} (RMSE={np.sqrt(mean_squared_error(test.loc[mask, "target_flood_pct"], test.loc[mask, "self_flood_lag1"])):.3f}) | Delta-GBR R2={r2_score(test.loc[mask, "target_flood_pct"], pred_level[mask]):.4f} (RMSE={np.sqrt(mean_squared_error(test.loc[mask, "target_flood_pct"], pred_level[mask])):.3f})')
