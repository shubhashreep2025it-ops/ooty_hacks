"""Shared paths, cached downloads with provenance, grid and raster helpers."""
import datetime as dt, hashlib, json, math, time
from pathlib import Path
import numpy as np, requests, yaml, rasterio, shapely
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
from shapely.geometry import shape, mapping
from pyproj import Transformer

ROOT = Path(__file__).resolve().parent.parent

class Ctx:
    def __init__(self, config, data_dir=None):
        self.cfg = yaml.safe_load(Path(config).read_text())
        base = Path(data_dir) if data_dir else ROOT / "data" / self.cfg["site"]["id"]
        self.raw, self.out = base / "raw", base / "processed"
        for p in (self.raw, self.out / "geotiff", self.out / "tables", self.out / "vector", self.out / "reports"):
            p.mkdir(parents=True, exist_ok=True)

    # ---- downloads -------------------------------------------------------
    def fetch(self, url, rel, params=None, data=None, secret=None, validate=None):
        """Download once into raw/. Originals are never modified."""
        dest = self.raw / rel
        if dest.exists():
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        hide = lambda s: s.replace(secret, "<KEY>") if secret else s
        for attempt in range(4):
            try:
                r = requests.request("POST" if data else "GET", url, params=params, data=data,
                                     timeout=600, headers={"User-Agent": "FIRELINE-pipeline/0.1"})
                if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(30 * (attempt + 1)); continue
                r.raise_for_status()
                if validate: validate(r.content)
                break
            except requests.ConnectionError:
                if attempt == 3: raise RuntimeError(hide(f"cannot connect: {url}")) from None
                time.sleep(10)
            except requests.HTTPError:
                raise RuntimeError(hide(f"HTTP {r.status_code} from {url}: {r.text[:200]}")) from None
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(r.content); tmp.replace(dest)
        with open(self.raw / "manifest.jsonl", "a") as f:
            f.write(json.dumps({"file": rel, "url": hide(url), "params": params,
                "bytes": len(r.content), "sha256": hashlib.sha256(r.content).hexdigest(),
                "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}) + "\n")
        return dest

# ---- geometry and grid ----------------------------------------------------
def utm_epsg(lon, lat):
    return (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1

def reproj_geom(g, src, dst):
    t = Transformer.from_crs(src, dst, always_xy=True)
    return shapely.transform(g, lambda c: np.column_stack(t.transform(c[:, 0], c[:, 1])))

class Grid:
    """North-up projected grid. cell_id = row * width + col."""
    def __init__(self, ctx):
        meta = json.loads((ctx.out / "vector" / "grid.json").read_text())
        self.crs, self.res = meta["crs"], meta["res"]
        self.width, self.height = meta["width"], meta["height"]
        self.transform = from_origin(meta["x0"], meta["y0"], self.res, self.res)
        self.x0, self.y0 = meta["x0"], meta["y0"]
        self.shape = (self.height, self.width)
        self.park = self._load(ctx, "boundary.geojson")
        self.study = self._load(ctx, "study_area.geojson")
    @staticmethod
    def _load(ctx, name):
        return shape(json.loads((ctx.out / "vector" / name).read_text())["features"][0]["geometry"])
    def centres(self):
        c, r = np.meshgrid(np.arange(self.width), np.arange(self.height))
        return self.x0 + (c + .5) * self.res, self.y0 - (r + .5) * self.res
    def cell_id(self, lon, lat):
        x, y = Transformer.from_crs(4326, self.crs, always_xy=True).transform(np.asarray(lon), np.asarray(lat))
        col = np.floor((x - self.x0) / self.res).astype(int)
        row = np.floor((self.y0 - y) / self.res).astype(int)
        ok = (col >= 0) & (col < self.width) & (row >= 0) & (row < self.height)
        return np.where(ok, row * self.width + col, -1)

def write_geojson(path, features):
    path.write_text(json.dumps({"type": "FeatureCollection", "features":
        [{"type": "Feature", "properties": p, "geometry": mapping(g) if g is not None else None} for g, p in features]}))

def warp(src_array, src_transform, src_crs, grid, how, src_nodata=np.nan):
    out = np.full(grid.shape, np.nan, "float32")
    reproject(src_array.astype("float32"), out, src_transform=src_transform, src_crs=src_crs,
              src_nodata=src_nodata, dst_transform=grid.transform, dst_crs=grid.crs,
              dst_nodata=np.nan, resampling=getattr(Resampling, how))
    return out

def save_tif(ctx, grid, name, arr, **tags):
    with rasterio.open(ctx.out / "geotiff" / f"{name}.tif", "w", driver="GTiff", height=grid.height,
                       width=grid.width, count=1, dtype="float32", crs=grid.crs, transform=grid.transform,
                       nodata=np.nan, compress="deflate") as d:
        d.write(arr.astype("float32"), 1)
        d.update_tags(**{k: str(v) for k, v in tags.items()})

def read_tif(ctx, name):
    p = ctx.out / "geotiff" / f"{name}.tif"
    if not p.exists(): return None
    with rasterio.open(p) as d: return d.read(1)
