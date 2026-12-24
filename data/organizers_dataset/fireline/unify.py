"""One row per grid cell, plus fire detections matched to the weather of their hour."""
import numpy as np, pandas as pd, shapely
from pyproj import Transformer
from .common import Grid, read_tif
from .weather import SETS

LAYERS = ["elevation_m", "slope_deg", "aspect_deg", "landcover_class", "tree_fraction", "shrub_fraction",
          "grass_fraction", "fuel_load_dead_kgm2", "fuel_bed_depth_m", "ndvi_latest", "ndmi_median",
          "ndmi_valid_days", "fire_days_history"]

def nearest(lat, lon, table):
    n = table[["node_id", "node_lat", "node_lon"]].drop_duplicates()
    k = np.cos(np.radians(np.mean(lat)))
    d = (np.asarray(lat)[:, None] - n.node_lat.values) ** 2 + ((np.asarray(lon)[:, None] - n.node_lon.values) * k) ** 2
    return n.node_id.values[d.argmin(axis=1)]

def run(ctx):
    g = Grid(ctx)
    x, y = g.centres()
    lon, lat = Transformer.from_crs(g.crs, 4326, always_xy=True).transform(x.ravel(), y.ravel())
    pts = shapely.points(lon, lat)
    t = pd.DataFrame({"cell_id": np.arange(x.size), "x_m": x.ravel(), "y_m": y.ravel(), "latitude": lat,
                      "longitude": lon, "in_park": shapely.intersects(g.park, pts)})
    for name in LAYERS:
        a = read_tif(ctx, name)
        t[name] = a.ravel() if a is not None else np.nan      # not obtained -> empty, never filled
    t = t[shapely.intersects(g.study, pts)].reset_index(drop=True)
    weather = {m: ctx.out / "tables" / f"weather_{m}_hourly.parquet" for m in SETS}
    weather = {m: pd.read_parquet(p) for m, p in weather.items() if p.exists()}
    for m, w in weather.items(): t[f"{m}_node_id"] = nearest(t.latitude, t.longitude, w)
    t.to_parquet(ctx.out / "tables" / "grid_cells.parquet", index=False)
    t.to_csv(ctx.out / "tables" / "grid_cells.csv.gz", index=False)
    fp = ctx.out / "tables" / "fire_detections.parquet"
    if fp.exists():
        f = pd.read_parquet(fp)
        f["weather_hour_utc"] = f.timestamp_utc.dt.floor("h")
        for m, w in weather.items():
            f[f"{m}_node_id"] = nearest(f.latitude, f.longitude, w)
            cols = [c for c in w.columns if c in ("temperature_c", "relative_humidity_pct", "soil_moisture_m3m3",
                    "wind_speed_ms", "wind_from_deg", "rainfall_mm")]
            f = f.merge(w[["node_id", "timestamp_utc", *cols]].rename(columns={"node_id": f"{m}_node_id",
                        "timestamp_utc": "weather_hour_utc"}), on=[f"{m}_node_id", "weather_hour_utc"], how="left")
        f = f.merge(t[["cell_id", "elevation_m", "slope_deg", "aspect_deg", "landcover_class"]], on="cell_id", how="left")
        f.to_parquet(ctx.out / "tables" / "fire_with_context.parquet", index=False)
