"""ESA WorldCover 2021 v200 -> majority class, class fractions, estimated fuel parameters."""
import math
import numpy as np, pandas as pd, rasterio
from rasterio.windows import from_bounds
from .common import Grid, ROOT, warp, save_tif

BASE = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map"
TPA_TO_KGM2, FT_TO_M = 0.224170, 0.3048

def tile_name(lat, lon):
    la, lo = 3 * math.floor(lat / 3), 3 * math.floor(lon / 3)
    return f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}"

def run(ctx):
    g = Grid(ctx)
    w, s, e, n = g.study.buffer(0.02).bounds
    names = {tile_name(la, lo) for la in np.arange(s, n + 1, 1).clip(max=n) for lo in np.arange(w, e + 1, 1).clip(max=e)}
    classes = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
    best = np.zeros(g.shape, "float32"); major = np.full(g.shape, np.nan, "float32")
    frac = {c: np.zeros(g.shape, "float32") for c in classes}
    for t in sorted(names):
        f = f"ESA_WorldCover_10m_2021_v200_{t}_Map.tif"
        path = ctx.fetch(f"{BASE}/{f}", f"worldcover/{f}")
        with rasterio.open(path) as d:
            win = from_bounds(max(w, d.bounds.left), max(s, d.bounds.bottom),
                              min(e, d.bounds.right), min(n, d.bounds.top), d.transform).round_offsets().round_lengths()
            a = d.read(1, window=win); tr = d.window_transform(win); crs = d.crs
        for c in classes:
            part = warp(np.where(a == 0, np.nan, a == c), tr, crs, g, "average")
            frac[c] = np.fmax(frac[c], np.nan_to_num(part))
    for c in classes:
        sel = frac[c] > best
        major[sel], best[sel] = c, frac[c][sel]
    tags = dict(source="ESA WorldCover 2021 v200", source_resolution="10 m", reference_year=2021)
    save_tif(ctx, g, "landcover_class", major, value_type="satellite_classification", **tags)
    for c, label in [(10, "tree"), (20, "shrub"), (30, "grass")]:
        fr = frac[c].copy(); fr[np.isnan(major)] = np.nan
        save_tif(ctx, g, f"{label}_fraction", fr, value_type="derived", **tags)
    fm = pd.read_csv(ROOT / "config" / "fuel_models.csv").set_index("worldcover_class")
    load = np.full(g.shape, np.nan, "float32"); depth = load.copy()
    for c, row in fm.iterrows():
        sel = major == c
        load[sel] = (row.load_1h_tpa + row.load_10h_tpa + row.load_100h_tpa) * TPA_TO_KGM2
        depth[sel] = row.bed_depth_ft * FT_TO_M
    note = dict(value_type="estimated", method="US standard fuel model lookup, not calibrated for India")
    save_tif(ctx, g, "fuel_load_dead_kgm2", load, **note)
    save_tif(ctx, g, "fuel_bed_depth_m", depth, **note)
