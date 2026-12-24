"""NASA FIRMS active-fire detections (needs free FIRMS_MAP_KEY)."""
import datetime as dt, io, os
import numpy as np, pandas as pd, shapely
from .common import Grid, write_geojson, save_tif

API = "https://firms.modaps.eosdis.nasa.gov/api"
PRODUCTS = ["MODIS", "VIIRS_SNPP", "VIIRS_NOAA20", "VIIRS_NOAA21"]

def _check(header):
    def f(b):
        if not b.decode("utf-8", "replace").startswith(header):
            raise RuntimeError("Unexpected FIRMS response: " + b[:120].decode("utf-8", "replace"))
    return f

def download(ctx, g):
    key = os.environ.get("FIRMS_MAP_KEY")
    if not key: raise RuntimeError("Set FIRMS_MAP_KEY (https://firms.modaps.eosdis.nasa.gov/api/map_key/)")
    av = ctx.fetch(f"{API}/data_availability/csv/{key}/all", "firms/availability.csv", secret=key, validate=_check("data_id"))
    av = pd.read_csv(av).set_index("data_id")
    box = ",".join(f"{v:.4f}" for v in g.study.bounds)
    start, end = (dt.date.fromisoformat(ctx.cfg["fires"][k]) for k in ("start", "end"))
    step = ctx.cfg["fires"]["day_range"]
    for p in PRODUCTS:
        sp_end = None
        for suffix in ("SP", "NRT"):       # standard processing first; NRT only fills later dates
            src = f"{p}_{suffix}"
            if src not in av.index: continue
            lo = max(start, dt.date.fromisoformat(str(av.loc[src, "min_date"])))
            hi = min(end, dt.date.fromisoformat(str(av.loc[src, "max_date"])))
            if suffix == "SP": sp_end = hi
            elif sp_end: lo = max(lo, sp_end + dt.timedelta(days=1))
            while lo <= hi:
                n = min(step, (hi - lo).days + 1)
                ctx.fetch(f"{API}/area/csv/{key}/{src}/{box}/{n}/{lo}", f"firms/{src}_{lo}_{n}.csv",
                          secret=key, validate=_check("latitude"))
                lo += dt.timedelta(days=n)

def clean(df):
    """Return (valid, rejected). Nothing is imputed."""
    t = df["acq_time"].astype(int).astype(str).str.zfill(4)
    df["timestamp_utc"] = pd.to_datetime(df["acq_date"] + " " + t, format="%Y-%m-%d %H%M", utc=True, errors="coerce")
    for c in ("latitude", "longitude", "frp"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    reason = pd.Series("", index=df.index)
    reason[~(df.latitude.between(-90, 90) & df.longitude.between(-180, 180))] = "invalid_coordinate"
    reason[df.timestamp_utc.isna()] = "invalid_time"
    reason[df.frp < 0] = "negative_frp"
    key = ["source", "satellite", "timestamp_utc", "latitude", "longitude"]
    reason[(reason == "") & df.duplicated(key)] = "duplicate"
    return df[reason == ""].copy(), df[reason != ""].assign(reject_reason=reason[reason != ""])

def run(ctx):
    g = Grid(ctx)
    download(ctx, g)
    frames = []
    for f in sorted((ctx.raw / "firms").glob("*_[SN]*.csv")):
        if f.name == "availability.csv": continue
        d = pd.read_csv(f, dtype={"confidence": str, "version": str})
        if len(d): frames.append(d.assign(source=f.name.rsplit("_", 2)[0]))
    if not frames:
        print("fires: FIRMS returned no detections for this box and period"); return
    raw = pd.concat(frames, ignore_index=True)
    if "type" not in raw: raw["type"] = np.nan      # NRT files carry no type field
    ok, bad = clean(raw)
    f = ctx.cfg["fires"]      # cached files from an earlier, wider run are not mixed in
    ok = ok[(ok.acq_date >= f["start"]) & (ok.acq_date <= f["end"])].copy()
    pts = shapely.points(ok.longitude.values, ok.latitude.values)
    ok["in_study_area"] = shapely.intersects(g.study, pts)
    ok["in_park"] = shapely.intersects(g.park, pts)
    ok = ok[ok.in_study_area].reset_index(drop=True)
    ok["cell_id"] = g.cell_id(ok.longitude, ok.latitude)
    ok["value_type"] = "satellite_detection"
    ok.to_parquet(ctx.out / "tables" / "fire_detections.parquet", index=False)
    ok.to_csv(ctx.out / "tables" / "fire_detections.csv", index=False)
    bad.to_csv(ctx.out / "reports" / "rejected_fire_records.csv", index=False)
    write_geojson(ctx.out / "vector" / "fire_detections.geojson",
        [(shapely.Point(r.longitude, r.latitude), {"timestamp_utc": r.timestamp_utc.isoformat(), "source": r.source,
          "frp_mw": None if pd.isna(r.frp) else float(r.frp), "confidence": r.confidence}) for r in ok.itertuples()])
    # history: distinct detection days per cell (pixel centre; footprint is 375 m to 1 km+)
    veg = ok[(ok["type"].isna() | (ok["type"] == 0)) & (ok.cell_id >= 0)]
    hist = np.zeros(g.width * g.height, "float32")
    days = veg.assign(day=veg.timestamp_utc.dt.date).drop_duplicates(["cell_id", "day"]).cell_id.value_counts()
    hist[days.index.values] = days.values
    save_tif(ctx, g, "fire_days_history", hist.reshape(g.shape), value_type="derived", source="NASA FIRMS",
             period=f"{ctx.cfg['fires']['start']}..{ctx.cfg['fires']['end']}")
