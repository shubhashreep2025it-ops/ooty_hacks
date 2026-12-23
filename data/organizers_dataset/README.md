# FIRELINE data pipeline (Bandipur prototype)

**This package contains code and documentation, not data.** Run it to download the real observations.
It uses no organiser-provided dataset.

## Run (Google Colab or any machine with open internet, Python 3.10+)
    pip install -r requirements.txt
    export FIRMS_MAP_KEY=...        # free: https://firms.modaps.eosdis.nasa.gov/api/map_key/
    python run.py all
In Colab: upload the zip, then `!unzip fireline_project.zip`, `%cd fireline_project`,
`%env FIRMS_MAP_KEY=...`, and prefix the commands above with `!`.

Downloads are cached, so rerunning resumes. If Open-Meteo returns HTTP 429, wait and rerun.
A stage that fails leaves its columns empty and is listed at the end; nothing is filled in.

## Outputs (data/bandipur/)
| Path | Content |
|---|---|
| raw/ + raw/manifest.jsonl | Downloads with URL, time, SHA-256. MODIS and Sentinel-2 are read as windows from the cloud, so only item IDs are kept for them |
| processed/tables/grid_cells.parquet, .csv.gz | Unified static table, one row per 100 m cell |
| processed/tables/fire_with_context.parquet | Detections with weather and terrain |
| processed/tables/weather_*_hourly.parquet | Weather time series per node |
| processed/geotiff/ | Aligned rasters |
| processed/vector/ | Boundary, study area, detections (GeoJSON) |
| processed/reports/quality_report.md | Audit generated from your downloaded data |

## Simulator inputs
    python run.py scenario --start 2024-03-01T06:00Z --hours 6
writes 10-minute weather (interpolated and labelled; wind interpolated as a vector). This adds no real
10-minute information. 30 and 60 minute forecasts, burn probability and burned area come from your spread
model, not from this pipeline. Suggested approach: Rothermel surface spread on the fuel, slope and wind
layers, cellular or level-set propagation, and many perturbed runs to get per-cell probability.

## Before trusting results
- Check the boundary properties and area in the quality report.
- config/fuel_models.csv is an assumption: forest = TL6, shrub = SH2, grass = GR4, cropland non-burnable.
  TL6 ignores grass and shrub understorey, so it will likely understate spread in dry deciduous forest.
  Farm residue burning can also happen on "non-burnable" cropland.
- Live fuel loads, surface-area-to-volume ratios and moisture of extinction are not in the table; take them
  from RMRS-GTR-153 before running Rothermel.
- 10 m wind is from a ~25 km grid. Downscale for terrain before relying on spread direction.
- Grid cells are 100 m, but weather stays 11-25 km and NDVI 250 m.

## New forest
Copy config/bandipur.yaml, change id, name pattern and expected areas (or give boundary_path), then
`python run.py all --config config/yourforest.yaml`. The UTM zone is chosen automatically.

## Tests
`python -m pytest -q tests` uses artificial inputs in a temporary folder. It checks the code, not the data.
