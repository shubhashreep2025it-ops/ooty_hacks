"""MODIS MOD/MYD13Q1 NDVI and Sentinel-2 NDMI via Microsoft Planetary Computer (no account)."""
import numpy as np, pandas as pd, rasterio
from rasterio.windows import from_bounds
from rasterio.warp import transform_bounds
from .common import Grid, warp, save_tif

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"

def _search(collection, bbox, a, b, **kw):
    import planetary_computer, pystac_client
    cat = pystac_client.Client.open(STAC, modifier=planetary_computer.sign_inplace)
    return list(cat.search(collections=[collection], bbox=bbox, datetime=f"{a}/{b}", **kw).items())

def _read(href, g):
    with rasterio.open(href) as d:
        b = transform_bounds(4326, d.crs, *g.study.buffer(0.02).bounds)
        full = rasterio.windows.Window(0, 0, d.width, d.height)
        win = from_bounds(*b, d.transform).round_offsets().round_lengths()
        if not rasterio.windows.intersect(win, full): return None
        win = win.intersection(full)
        return d.read(1, window=win), d.window_transform(win), d.crs

def ndvi_mask(ndvi_dn, reliability):
    v = ndvi_dn.astype("float32") * 1e-4
    v[~np.isin(reliability, [0, 1]) | (ndvi_dn < -2000) | (ndvi_dn > 10000)] = np.nan
    return v

def ndmi(nir_dn, swir_dn, scl, baseline):
    off = 1000 if float(baseline) >= 4.0 else 0      # L2A radiometric offset
    nir, swir = nir_dn.astype("float32") - off, swir_dn.astype("float32") - off
    bad = ~np.isin(scl, [4, 5]) | (nir_dn == 0) | (swir_dn == 0) | (nir <= 0) | (swir <= 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (nir - swir) / (nir + swir)
    out[bad] = np.nan
    return out

def _nanstack(layers, fn):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return fn(np.stack(layers), axis=0)

def run_ndvi(ctx, g):
    c = ctx.cfg["vegetation"]
    by_date = {}
    for it in _search("modis-13Q1-061", list(g.study.bounds), c["ndvi_start"], c["ndvi_end"]):
        day = (it.properties.get("start_datetime") or it.properties["datetime"])[:10]
        by_date.setdefault((day, it.id[:3]), []).append(it)
    rows = []
    for (day, sat), items in sorted(by_date.items()):
        acc = np.full(g.shape, np.nan, "float32")
        for it in items:
            r = _read(it.assets["250m_16_days_NDVI"].href, g)
            q = _read(it.assets["250m_16_days_pixel_reliability"].href, g)
            if r is None or q is None: continue
            part = warp(ndvi_mask(r[0], q[0]), r[1], r[2], g, "nearest")
            acc = np.where(np.isnan(acc), part, acc)
        save_tif(ctx, g, f"ndvi_{sat}_{day}", acc, value_type="satellite_derived", composite_start=day,
                 source_resolution="250 m (nearest-neighbour onto grid)")
        ok = acc[np.isfinite(acc)]
        rows.append(dict(composite_start=day, product=sat, mean_ndvi=ok.mean() if ok.size else np.nan,
                         valid_fraction=ok.size / acc.size, items=";".join(i.id for i in items)))
    pd.DataFrame(rows).to_parquet(ctx.out / "tables" / "ndvi_composites.parquet", index=False)
    if rows:
        last = rows[-1]
        from .common import read_tif
        save_tif(ctx, g, "ndvi_latest", read_tif(ctx, f"ndvi_{last['product']}_{last['composite_start']}"),
                 value_type="satellite_derived", composite_start=last["composite_start"])

def run_ndmi(ctx, g):
    c = ctx.cfg["vegetation"]
    items = _search("sentinel-2-l2a", list(g.study.bounds), c["ndmi_start"], c["ndmi_end"],
                    query={"eo:cloud_cover": {"lt": c["max_cloud_pct"]}})
    by_date = {}
    for it in items: by_date.setdefault(it.properties["datetime"][:10], []).append(it)
    days, used = [], []
    for day, its in sorted(by_date.items()):
        acc = np.full(g.shape, np.nan, "float32")
        for it in its:
            nir, swir, scl = (_read(it.assets[k].href, g) for k in ("B8A", "B11", "SCL"))
            if nir is None or swir is None or scl is None: continue
            v = ndmi(nir[0], swir[0], scl[0], it.properties["s2:processing_baseline"])
            part = warp(v, nir[1], nir[2], g, "average")
            acc = np.where(np.isnan(acc), part, acc); used.append(it.id)
        days.append(acc)
    if not days: raise RuntimeError("no Sentinel-2 scenes matched")
    tags = dict(value_type="derived_proxy", note="NDMI, not measured live fuel moisture",
                period=f"{c['ndmi_start']}..{c['ndmi_end']}", scenes=len(used))
    save_tif(ctx, g, "ndmi_median", _nanstack(days, np.nanmedian), **tags)
    save_tif(ctx, g, "ndmi_valid_days", _nanstack([np.isfinite(d) for d in days], np.sum), value_type="derived")
    pd.DataFrame({"item_id": used}).to_csv(ctx.out / "reports" / "sentinel2_scenes.csv", index=False)

def run(ctx):
    g = Grid(ctx); run_ndvi(ctx, g); run_ndmi(ctx, g)
