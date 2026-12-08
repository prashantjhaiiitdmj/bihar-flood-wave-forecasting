# Rate-Normalized Spatio-Temporal Flood Wave Forecasting and Multi-Year Infrastructure Exposure Across Bihar Subdistricts (2021–2026)

**Authors:** Prashant Kumar Jha, Neha Raj  
**Working Paper:** SSRN Abstract ID `7797478`

## Overview
This repository provides the reproducible analytical pipeline, hydrological feature engineering scripts, and subdistrict-level exposure outputs accompanying our research on rate-normalized flood wave forecasting across Bihar subdistricts (2021–2026), integrating satellite remote sensing, river gauge telemetry, and machine learning models.

## Repository Structure
- `data/` — Processed subdistrict-level hydrological, telemetry, and infrastructure exposure summary tables (public/open-source derived).
- `notebooks/` — Jupyter notebooks implementing rate-normalized hydrological feature engineering, spatio-temporal lag modeling, and multi-year infrastructure exposure scoring.
- `figures/` — Spatial flood wave propagation maps, model validation plots, and subdistrict risk classifications.
- `requirements.txt` — Python dependencies required to reproduce the analysis.

## Methodology Highlights
1. **Rate-Normalized Telemetry Integration:** Standardizes upstream-to-downstream river gauge rise rates across major Bihar basins (Kosi, Gandak, Bagmati, Ganga, Mahananda).
2. **Satellite Inundation & Exposure Overlay:** Quantifies multi-year (2021–2026) inundation recurrence against subdistrict road, school, and settlement footprints.
3. **Spatio-Temporal ML Forecasting:** Evaluates lead-time flood wave arrival and peak exceedance risk across vulnerable blocks.

```

## Citation
> Jha, P. K., & Raj, N. (2026). *Rate-Normalized Spatio-Temporal Flood Wave Forecasting and Multi-Year Infrastructure Exposure Across Bihar Subdistricts (2021-2026): A Satellite, River Telemetry, and Machine Learning Framework*. SSRN Working Paper No. 7797478.
## Reproducibility
```bash
pip install -r requirements.txt
