"""ERA5 / ERA5-Land hourly reanalysis through Open-Meteo (CC BY 4.0, free for non-commercial use)."""
import datetime as dt, json
import numpy as np, pandas as pd, shapely
from .common import Grid

URL = "https://archive-api.open-meteo.com/v1/archive"
SETS = {"era5_land": (0.1, ["temperature_2m", "relative_humidity_2m", "soil_moisture_0_to_7cm"]),
        "era5": (0.25, ["wind_speed_10m", "wind_direction_10m", "precipitation"])}
NAMES = {"temperature_2m": "temperature_c", "relative_humidity_2m": "relative_humidity_pct",
         "soil_moisture_0_to_7cm": "soil_moisture_m3m3", "wind_speed_10m": "wind_speed_ms",
         "wind_direction_10m": "wind_from_deg", "precipitation": "rainfall_mm"}

def nodes(area, step):
    """Model grid nodes whose cell touches the study area."""
    w, s, e, n = area.bounds
    out = []
    for i in range(int(np.floor(s / step)), int(np.ceil(n / step)) + 1):
        for j in range(int(np.floor(w / step)), int(np.ceil(e / step)) + 1):
            la, lo = round(i * step, 2), round(j * step, 2)
            if area.intersects(shapely.box(lo - step / 2, la - step / 2, lo + step / 2, la + step / 2)):
                out.append((la, lo))
    return out

def run(ctx):
    g = Grid(ctx)
    start, end = (dt.date.fromisoformat(ctx.cfg["weather"][k]) for k in ("start", "end"))
    for model, (step, variables) in SETS.items():
        frames = []
        for la, lo in nodes(g.study, step):
            for year in range(start.year, end.year + 1):
                a, b = max(start, dt.date(year, 1, 1)), min(end, dt.date(year, 12, 31))
                p = dict(latitude=la, longitude=lo, start_date=str(a), end_date=str(b), models=model,
                         hourly=",".join(variables), wind_speed_unit="ms", timezone="UTC")
                f = ctx.fetch(URL, f"weather/{model}_{la}_{lo}_{a}_{b}.json", params=p)
                j = json.loads(f.read_text())
                d = pd.DataFrame(j["hourly"]).rename(columns=NAMES)
                d["timestamp_utc"] = pd.to_datetime(d.pop("time"), utc=True)
                frames.append(d.assign(node_id=f"{model}_{la}_{lo}", node_lat=la, node_lon=lo,
                                       returned_lat=j["latitude"], returned_lon=j["longitude"]))
        df = pd.concat(frames, ignore_index=True).drop_duplicates(["node_id", "timestamp_utc"])
        df["value_type"] = "modelled_reanalysis"
        df.to_parquet(ctx.out / "tables" / f"weather_{model}_hourly.parquet", index=False)

def to_10min(hourly):
    """One node, hourly -> 10 min. Interpolated values are flagged; gaps longer than 1 h stay empty."""
    h = hourly.set_index("timestamp_utc").sort_index()
    idx = pd.date_range(h.index[0], h.index[-1], freq="10min")
    cols = [c for c in ("temperature_c", "relative_humidity_pct", "soil_moisture_m3m3") if c in h]
    if "wind_speed_ms" in h:            # interpolate vectors, never raw degrees
        r = np.radians(h.wind_from_deg)
        h["u"], h["v"] = -h.wind_speed_ms * np.sin(r), -h.wind_speed_ms * np.cos(r)
        cols += ["u", "v"]
    full = h[cols].astype(float).reindex(idx)
    out = full.interpolate("time", limit=5, limit_area="inside")
    hours = idx.floor("h")
    gap = ~(hours.isin(h.index) & (hours + pd.Timedelta("1h")).isin(h.index)) & ~idx.isin(h.index)
    out[gap] = np.nan
    if "u" in out:
        out["wind_speed_ms"] = np.hypot(out.u, out.v)
        out["wind_from_deg"] = np.degrees(np.arctan2(-out.u, -out.v)) % 360
        out = out.drop(columns=["u", "v"])
    if "rainfall_mm" in h:              # hourly total ending at the stamp, split evenly
        out["rainfall_mm"] = h.rainfall_mm.reindex(idx.ceil("h")).to_numpy() / 6
    out["value_type"] = np.where(idx.isin(h.index), "hourly_reanalysis_time", "interpolated")
    return out.rename_axis("timestamp_utc").reset_index()

def scenario(ctx, start, hours):
    t0 = pd.Timestamp(start)
    t0 = t0.tz_localize("UTC") if t0.tzinfo is None else t0.tz_convert("UTC")
    t1 = t0 + pd.Timedelta(hours=hours)
    for model in SETS:
        d = pd.read_parquet(ctx.out / "tables" / f"weather_{model}_hourly.parquet")
        d = d[d.timestamp_utc.between(t0 - pd.Timedelta("1h"), t1 + pd.Timedelta("1h"))]
        if d.empty: raise SystemExit("No weather for that window; widen weather.start/end.")
        out = pd.concat([to_10min(x).assign(node_id=k) for k, x in d.groupby("node_id")])
        out[out.timestamp_utc.between(t0, t1)].to_csv(
            ctx.out / "tables" / f"scenario_{model}_{t0:%Y%m%dT%H%M}_10min.csv", index=False)
