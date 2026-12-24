"""Copernicus GLO-30 -> elevation, slope, aspect. Derivatives are computed at 30 m, then aggregated."""
import math
import numpy as np, rasterio
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
from .common import Grid, warp, save_tif

BASE = "https://copernicus-dem-30m.s3.amazonaws.com"

def tile_name(lat, lon):
    ns, ew = ("N" if lat >= 0 else "S"), ("E" if lon >= 0 else "W")
    return f"Copernicus_DSM_COG_10_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM"

def slope_aspect(z, res):
    """z is north-up. Aspect = downslope azimuth, degrees clockwise from north; NaN if flat."""
    d_row, d_col = np.gradient(z, res)
    dzdx, dzdn = d_col, -d_row
    slope = np.degrees(np.arctan(np.hypot(dzdx, dzdn)))
    aspect = np.degrees(np.arctan2(-dzdx, -dzdn)) % 360
    aspect[slope < 0.5] = np.nan
    return slope, aspect

def run(ctx):
    g = Grid(ctx)
    w, s, e, n = g.study.buffer(0.02).bounds
    paths = []
    for lat in range(math.floor(s), math.floor(n) + 1):
        for lon in range(math.floor(w), math.floor(e) + 1):
            t = tile_name(lat, lon)
            paths.append(ctx.fetch(f"{BASE}/{t}/{t}.tif", f"dem/{t}.tif"))
    srcs = [rasterio.open(p) for p in paths]
    mosaic, tr = merge(srcs, bounds=(w, s, e, n), nodata=-32767, dtype="float32")
    crs = srcs[0].crs
    for d in srcs: d.close()
    # 30 m working grid nested around the common grid, with a margin for gradients
    res, pad = 30.0, 300
    x0, y0 = g.x0 - pad, g.y0 + pad
    shp = (math.ceil((g.height * g.res + 2 * pad) / res), math.ceil((g.width * g.res + 2 * pad) / res))
    z = np.full(shp, np.nan, "float32"); t30 = from_origin(x0, y0, res, res)
    reproject(mosaic[0], z, src_transform=tr, src_crs=crs, src_nodata=-32767,
              dst_transform=t30, dst_crs=g.crs, dst_nodata=np.nan, resampling=Resampling.bilinear)
    slope, aspect = slope_aspect(z, res)
    agg = lambda a: warp(a, t30, g.crs, g, "average")
    rad = np.radians(aspect)
    sn, cs = agg(np.sin(rad)), agg(np.cos(rad))
    asp = (np.degrees(np.arctan2(sn, cs)) % 360).astype("float32")
    asp[np.hypot(sn, cs) < 0.1] = np.nan   # no dominant direction
    tags = dict(source="Copernicus DEM GLO-30 (surface model)", source_resolution="~30 m", value_type="derived")
    save_tif(ctx, g, "elevation_m", agg(z), **tags)
    save_tif(ctx, g, "slope_deg", agg(slope), **tags)
    save_tif(ctx, g, "aspect_deg", asp, **tags)
