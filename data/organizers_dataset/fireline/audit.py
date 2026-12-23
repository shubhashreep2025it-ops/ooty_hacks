"""Data quality report computed from the files actually present."""
import json
import numpy as np, pandas as pd, rasterio
from .dictionary import D

EXPECTED = ["grid_cells", "fire_detections", "weather_era5_land_hourly", "weather_era5_hourly", "ndvi_composites"]
NOTES = """## Source reliability and limitations
- FIRMS: satellite thermal anomalies. Cloud, canopy and overpass timing cause misses, so no detection does not mean no fire. A detection is a pixel (375 m or about 1 km), not a fire perimeter or ignition point.
- ERA5 / ERA5-Land: reanalysis at about 25 km / 11 km, not station measurements. It cannot resolve valley or ridge winds.
- Copernicus GLO-30: a surface model, so height and slope include canopy.
- WorldCover: single 2021 snapshot; published global overall accuracy 76.7%, local accuracy not assessed here.
- Fuel values: estimated from US models, uncalibrated. Understorey (including invasive shrubs) is not mapped.
- NDMI: proxy only. No live or dead fuel moisture measurements are included.
- Outliers below are flagged, never deleted.
"""

def table_report(name, df):
    L = [f"## {name}", f"Rows: {len(df):,}  Columns: {df.shape[1]}",
         f"Duplicate rows: {int(df.duplicated().sum())}"]
    if {"latitude", "longitude"} <= set(df):
        bad = ~(df.latitude.between(-90, 90) & df.longitude.between(-180, 180))
        L.append(f"Invalid coordinates: {int(bad.sum())}")
        if len(df): L.append(f"Extent: lat {df.latitude.min():.4f}..{df.latitude.max():.4f}, lon {df.longitude.min():.4f}..{df.longitude.max():.4f}")
    if "timestamp_utc" in df and len(df):
        L.append(f"Temporal coverage: {df.timestamp_utc.min()} to {df.timestamp_utc.max()}")
        if "node_id" in df:
            gaps = sum(len(pd.date_range(x.min(), x.max(), freq="h")) - x.nunique() for _, x in df.groupby("node_id").timestamp_utc)
            L.append(f"Missing hourly timestamps across nodes: {gaps}")
    L += ["", "| column | dtype | missing | missing % | outside plausible range | IQR outliers | unit |", "|---|---|---|---|---|---|---|"]
    for c in df:
        s = df[c]; rng = D.get(c); phys = iqr = ""
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and s.notna().any():
            if rng:
                lo, hi = rng[4], rng[5]
                phys = int((s < (-np.inf if lo is None else lo)).sum() + (s > (np.inf if hi is None else hi)).sum())
            q1, q3 = s.quantile([.25, .75])
            if c not in ("cell_id", "landcover_class", "type", "acq_time"):
                iqr = int(((s < q1 - 1.5 * (q3 - q1)) | (s > q3 + 1.5 * (q3 - q1))).sum())
        pct = 100 * s.isna().mean() if len(s) else 0
        L.append(f"| {c} | {s.dtype} | {int(s.isna().sum())} | {pct:.1f} | {phys} | {iqr} | {rng[0] if rng else 'UNDOCUMENTED'} |")
    return "\n".join(L) + "\n"

def run(ctx):
    L = ["# Data quality report", f"Site: {ctx.cfg['site']['id']}", ""]
    present = {n: ctx.out / "tables" / f"{n}.parquet" for n in EXPECTED}
    missing = [n for n, p in present.items() if not p.exists()]
    L.append("**Not obtained:** " + (", ".join(missing) if missing else "none") + "\n")
    for n, p in present.items():
        if p.exists(): L.append(table_report(n, pd.read_parquet(p)))
    L += ["## Rasters", "| file | CRS | shape | empty % | value type |", "|---|---|---|---|---|"]
    for f in sorted((ctx.out / "geotiff").glob("*.tif")):
        with rasterio.open(f) as d:
            a = d.read(1)
            L.append(f"| {f.name} | {d.crs} | {d.height}x{d.width} | {100*np.isnan(a).mean():.1f} | {d.tags().get('value_type','')} |")
    b = ctx.out / "vector" / "boundary.geojson"
    if b.exists(): L += ["", "## Boundary", "```json", json.dumps(json.loads(b.read_text())["features"][0]["properties"], indent=1), "```"]
    L += ["", NOTES]
    (ctx.out / "reports" / "quality_report.md").write_text("\n".join(L))
    m = ctx.raw / "manifest.jsonl"
    if m.exists(): (ctx.out / "reports" / "download_manifest.jsonl").write_text(m.read_text())
    return missing
