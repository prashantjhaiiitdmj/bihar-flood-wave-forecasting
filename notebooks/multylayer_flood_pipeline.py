import pandas as pd
import numpy as np
import os, glob, re
from datetime import datetime
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import r2_score, mean_squared_error, roc_auc_score

download_dir = r"C:\Users\cosir\Downloads"

# 1. Load 533 Bihar Blocks & Parse WKT Polygons
print("=== 1. LOADING 533 BIHAR BLOCKS & RASTERIZING POLYGONS ===")
df_bm = pd.read_csv(os.path.join(download_dir, "BharatMaps_variables_FOHoK7T.csv"))

def parse_wkt_polygons(wkt_str):
    rings = re.findall(r'\(\(([^()]+)\)\)', str(wkt_str))
    parsed = []
    for ring in rings:
        pts = [(float(p.split()[0]), float(p.split()[1])) for p in ring.split(',') if len(p.strip().split()) >= 2]
        if len(pts) >= 3:
            parsed.append(pts)
    return parsed

df_bm['rings'] = df_bm['geometry'].apply(parse_wkt_polygons)
all_lons = [pt[0] for rings in df_bm['rings'] for r in rings for pt in r]
all_lats = [pt[1] for rings in df_bm['rings'] for r in rings for pt in r]
min_lon, max_lon = min(all_lons), max(all_lons)
min_lat, max_lat = min(all_lats), max(all_lats)

# Base raster template at standard FMISC resolution (4175 x 2952)
BASE_W, BASE_H = 4175, 2952
PX_LEFT, PX_RIGHT = 115.0, 3365.0
PX_TOP, PX_BOTTOM = 195.0, 2810.0

def geo_to_pixel(lon, lat):
    px = PX_LEFT + ((lon - min_lon) / (max_lon - min_lon)) * (PX_RIGHT - PX_LEFT)
    py = PX_TOP + ((max_lat - lat) / (max_lat - min_lat)) * (PX_BOTTOM - PX_TOP)
    return (px, py)

id_img = Image.new("I", (BASE_W, BASE_H), 0)
draw = ImageDraw.Draw(id_img)
for idx, row in df_bm.iterrows():
    for ring in row['rings']:
        draw.polygon([geo_to_pixel(lon, lat) for lon, lat in ring], fill=idx + 1)

base_id_grid = np.array(id_img)
base_pixel_counts = np.bincount(base_id_grid.ravel(), minlength=len(df_bm)+1)[1:]
valid_mask = base_pixel_counts > 0
df_valid = df_bm[valid_mask].copy().reset_index(drop=True)

# 2. Parse All 94 Multi-Year FMISC Flood Map Files (2021-2026)
print("=== 2. BATCH EXTRACTING ALL MULTI-YEAR SATELLITE FLOOD MAPS (2021-2026) ===")
month_map = {
    'JAN': 1, 'FEB': 2, 'MAR': 3, 'APR': 4, 'MAY': 5, 'JUN': 6, 'JUNE': 6,
    'JUL': 7, 'JULY': 7, 'AUG': 8, 'SEP': 9, 'SEPT': 9, 'OCT': 10, 'NOV': 11, 'DEC': 12
}

def parse_flood_date(fname):
    m = re.search(r'STATE-FLOOD-(\d{1,2})([A-Z]+)(\d{2})', fname.upper())
    if not m:
        return None
    day, mon_str, yr = int(m.group(1)), m.group(2), 2000 + int(m.group(3))
    mon = month_map.get(mon_str)
    if not mon:
        return None
    try:
        return datetime(yr, mon, day)
    except ValueError:
        return None

flood_files = glob.glob(os.path.join(download_dir, "**", "STATE-FLOOD-*.jp*g"), recursive=True)
records = []
seen_dates = set()

for fpath in sorted(flood_files):
    fname = os.path.basename(fpath)
    dt = parse_flood_date(fname)
    if dt is None or dt in seen_dates:
        continue
    seen_dates.add(dt)
    
    img = Image.open(fpath).convert("RGB")
    if img.size != (BASE_W, BASE_H):
        img = img.resize((BASE_W, BASE_H), Image.NEAREST)
    arr = np.array(img)
    R, G, B = arr[:,:,0].astype(int), arr[:,:,1].astype(int), arr[:,:,2].astype(int)
    fmask = (B > 175) & ((B - R) > 45) & (G > 110)
    
    f_counts = np.bincount(base_id_grid[fmask].ravel(), minlength=len(df_bm)+1)[1:]
    pcts = np.round((f_counts[valid_mask] / base_pixel_counts[valid_mask]) * 100, 2)
    
    records.append({
        'date': dt,
        'year': dt.year,
        'doy': dt.timetuple().tm_yday,
        'fname': fname,
        'pcts': pcts
    })

records.sort(key=lambda x: x['date'])
print(f"Successfully processed {len(records)} unique dated satellite flood maps across years: {sorted(list(set(r['year'] for r in records)))}")

# Yearly Summary Table
year_rows = []
for yr in sorted(list(set(r['year'] for r in records))):
    yr_recs = [r for r in records if r['year'] == yr]
    mat = np.vstack([r['pcts'] for r in yr_recs]) # (n_dates, n_blocks)
    peak_per_block = mat.max(axis=0)
    year_rows.append({
        'Year': yr,
        'Snapshots': len(yr_recs),
        'Mean_Peak_Inundation_Pct': round(peak_per_block.mean(), 2),
        'Blocks_Above_15Pct': int((peak_per_block > 15.0).sum()),
        'Max_Single_Block_Pct': round(peak_per_block.max(), 2)
    })
print("\n=== MULTI-YEAR MONSOON FLOOD SEVERITY SUMMARY (2021-2026) ===")
print(pd.DataFrame(year_rows).to_string(index=False))

# 3. Load Hydrological & Infrastructure Features
hydro_df = pd.read_csv(os.path.join(download_dir, "bihar_533_blocks_empirical_results.csv"))
base_meta = pd.merge(df_valid[['object_id']], hydro_df, on='object_id', how='inner')
valid_idx_in_meta = [i for i, oid in enumerate(df_valid['object_id']) if oid in set(base_meta['object_id'])]

# Spatial Inverse-Distance Weights Matrix (within 35 km)
coords = np.radians(base_meta[['block_lat', 'block_lon']].values)
lat1, lon1 = coords[:, 0:1], coords[:, 1:2]
a = np.sin((lat1 - lat1.T)/2)**2 + np.cos(lat1)*np.cos(lat1.T)*np.sin((lon1 - lon1.T)/2)**2
dist_mat = 2 * 6371.0 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
W = np.where((dist_mat > 0) & (dist_mat <= 35.0), 1.0 / (dist_mat + 1.0), 0.0)
W_norm = np.where(W.sum(axis=1, keepdims=True) > 0, W / W.sum(axis=1, keepdims=True), 0.0)

# 4. Build Multi-Year Spatio-Temporal Panel (2021-2026) for True Out-of-Year Forecasting
panel_list = []
for yr in sorted(list(set(r['year'] for r in records))):
    yr_recs = [r for r in records if r['year'] == yr]
    for i in range(1, len(yr_recs)):
        prev_r, curr_r = yr_recs[i-1], yr_recs[i]
        lag_days = (curr_r['date'] - prev_r['date']).days
        if lag_days <= 0 or lag_days > 35:
            continue
        f_prev = prev_r['pcts'][valid_idx_in_meta]
        f_curr = curr_r['pcts'][valid_idx_in_meta]
        neigh_prev = W_norm @ f_prev
        
        df_step = pd.DataFrame({
            'object_id': base_meta['object_id'].values,
            'dtname': base_meta['dtname'].values,
            'sdtname': base_meta['sdtname'].values,
            'year': yr,
            'target_date': curr_r['date'].strftime('%Y-%m-%d'),
            'lag_days': lag_days,
            'doy': curr_r['doy'],
            'self_flood_lag1': f_prev,
            'neighbor_flood_lag1': neigh_prev,
            'spatial_gradient': neigh_prev - f_prev,
            'block_lat': base_meta['block_lat'].values,
            'block_lon': base_meta['block_lon'].values,
            'dist_to_station_km': base_meta['dist_to_station_km'].values,
            'rail_km': base_meta['rail_km'].values,
            'road_km': base_meta['road_km'].values,
            'target_flood_pct': f_curr
        })
        panel_list.append(df_step)

panel_all = pd.concat(panel_list, ignore_index=True)
print(f"\nTotal Spatio-Temporal Panel Observations: {len(panel_all):,}")

# Train ONLY on 2021-2025 -> Predict Completely Unseen 2026 Monsoon Season!
train_panel = panel_all[panel_all['year'] < 2026]
test_panel = panel_all[panel_all['year'] == 2026].copy()

features = [
    'self_flood_lag1', 'neighbor_flood_lag1', 'spatial_gradient',
    'lag_days', 'doy', 'block_lat', 'block_lon', 'dist_to_station_km', 'rail_km', 'road_km'
]

model = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=5, random_state=42)
model.fit(train_panel[features], train_panel['target_flood_pct'])

test_panel['predicted_flood_pct'] = np.clip(model.predict(test_panel[features]), 0, 100)
ooy_r2 = r2_score(test_panel['target_flood_pct'], test_panel['predicted_flood_pct'])
ooy_rmse = np.sqrt(mean_squared_error(test_panel['target_flood_pct'], test_panel['predicted_flood_pct']))

print("\n=== 3. TRUE OUT-OF-YEAR FORECASTING (TRAINED ON 2021-2025 -> TESTED ON 2026) ===")
print(f"Training Samples (2021-2025): {len(train_panel):,} | Unseen Test Samples (2026): {len(test_panel):,}")
print(f"Out-of-Year Predictive R² on 2026 Monsoon: {ooy_r2:.4f}")
print(f"Out-of-Year RMSE on 2026 Monsoon: {ooy_rmse:.2f}% inundated area")

imp = pd.DataFrame({'Feature': features, 'Importance': model.feature_importances_.round(4)}).sort_values('Importance', ascending=False)
print("\nMulti-Year Predictive Drivers:")
print(imp.to_string(index=False))

# 5. Compute 6-Year Chronic Flood Recurrence Index per Block
all_yr_peaks = []
for yr in sorted(list(set(r['year'] for r in records))):
    yr_recs = [r for r in records if r['year'] == yr]
    mat = np.vstack([r['pcts'][valid_idx_in_meta] for r in yr_recs])
    all_yr_peaks.append(mat.max(axis=0))

peaks_6yr = np.vstack(all_yr_peaks) # (6 years, 526 blocks)
base_meta['years_flooded_above_10pct'] = (peaks_6yr > 10.0).sum(axis=0)
base_meta['mean_6yr_peak_flood_pct'] = peaks_6yr.mean(axis=0).round(2)
base_meta['max_6yr_peak_flood_pct'] = peaks_6yr.max(axis=0).round(2)

print("\n=== 4. TOP 15 CHRONIC MULTI-YEAR FLOOD HOTSPOTS IN BIHAR (2021-2026) ===")
chronic_top = base_meta.sort_values(['years_flooded_above_10pct', 'mean_6yr_peak_flood_pct'], ascending=False).head(15)
print(chronic_top[['dtname', 'sdtname', 'years_flooded_above_10pct', 'mean_6yr_peak_flood_pct', 'max_6yr_peak_flood_pct', 'schools_count', 'health_centres_count']].to_string(index=False))

# Save Multi-Year Master Datasets & Publication Figure
panel_all.to_csv(os.path.join(download_dir, "bihar_multiyear_spatiotemporal_panel_2021_2026.csv"), index=False)
base_meta.to_csv(os.path.join(download_dir, "bihar_526_blocks_6yr_chronic_index.csv"), index=False)

fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), dpi=300)
# Panel A: Out-of-Year 2026 Prediction Scatter
axes[0].scatter(test_panel['target_flood_pct'], test_panel['predicted_flood_pct'], alpha=0.25, s=12, color='#16365c')
mx = max(test_panel['target_flood_pct'].max(), test_panel['predicted_flood_pct'].max())
axes[0].plot([0, mx], [0, mx], 'r--', linewidth=1.5, label='1:1 Perfect Forecast')
axes[0].set_title(f'A. Out-of-Year 2026 Flood Forecast (R² = {ooy_r2:.3f})', fontweight='bold')
axes[0].set_xlabel('Actual 2026 Subdistrict Inundation (%)')
axes[0].set_ylabel('Predicted Inundation from 2021-2025 Model (%)')
axes[0].legend()

# Panel B: 6-Year Recurrence Distribution Across 526 Subdistricts
rec_counts = base_meta['years_flooded_above_10pct'].value_counts().sort_index()
sns.barplot(x=rec_counts.index, y=rec_counts.values, palette='Blues_d', ax=axes[1], hue=rec_counts.index, legend=False)
axes[1].set_title('B. Multi-Year Flood Recurrence (2021-2026, >10% Inundated)', fontweight='bold')
axes[1].set_xlabel('Number of Monsoon Years Inundated (Out of 6 Years)')
axes[1].set_ylabel('Number of Bihar Subdistricts')
for idx_b, val_b in enumerate(rec_counts.values):
    axes[1].text(idx_b, val_b + 4, str(val_b), ha='center', fontweight='bold', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(download_dir, "fig4_multiyear_forecast_and_recurrence.png"))
print("\n[SUCCESS] Multi-Year Pipeline Complete! Saved panel CSV, chronic index CSV, and fig4!")