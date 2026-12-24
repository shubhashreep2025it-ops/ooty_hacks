"""Offline tests. ALL INPUTS HERE ARE ARTIFICIAL and written only to a temporary folder.
They check code behaviour, not anything about Bandipur."""
import io, json, re
import numpy as np, pandas as pd, pytest, rasterio, requests, yaml
from rasterio.transform import from_origin
import run
from fireline import terrain, weather, vegetation, unify

def test_aspect_and_slope():
    ramp = np.tile(np.arange(10) * 30.0, (10, 1))          # rises to the east
    s, a = terrain.slope_aspect(ramp, 30)
    assert np.allclose(s, 45) and np.allclose(a, 270)
    s, a = terrain.slope_aspect(ramp.T[::-1], 30)          # rises to the north
    assert np.allclose(a, 180)

def test_wind_interpolation_wraps_north_and_keeps_gaps():
    t = pd.to_datetime(["2000-01-01 00:00", "2000-01-01 01:00", "2000-01-01 04:00"], utc=True)
    h = pd.DataFrame({"timestamp_utc": t, "wind_speed_ms": [2., 2, 2], "wind_from_deg": [350., 10, 10],
                      "rainfall_mm": [0, 6., 0]})
    o = weather.to_10min(h).set_index("timestamp_utc")
    mid = o.wind_from_deg.iloc[3]
    assert min(mid, 360 - mid) < 1
    assert np.isnan(o.wind_speed_ms.loc["2000-01-01 02:30+00:00"])
    assert o.rainfall_mm.iloc[1:7].sum() == pytest.approx(6)

def test_index_masks():
    assert np.isnan(vegetation.ndvi_mask(np.array([5000]), np.array([3]))[0])
    v = vegetation.ndmi(np.array([4000, 4000]), np.array([2000, 2000]), np.array([4, 9]), "05.10")
    assert v[0] == pytest.approx(0.5) and np.isnan(v[1])

def tif(dtype, arr, transform):
    with rasterio.MemoryFile() as m:
        with m.open(driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1, dtype=dtype,
                    crs="EPSG:4326", transform=transform) as d:
            d.write(arr.astype(dtype), 1)
        return m.read()

class Reply:
    def __init__(self, content): self.content, self.status_code = content, 200
    text = property(lambda self: self.content.decode())
    def raise_for_status(self): pass

def fake_request(method, url, params=None, data=None, **kw):
    """Artificial square park near 1N 1E."""
    if "overpass" in url:
        ring = [(1.0, 1.0), (1.1, 1.0), (1.1, 1.1), (1.0, 1.1), (1.0, 1.0)]
        return Reply(json.dumps({"elements": [{"type": "way", "id": 1, "tags": {"name": "TEST"},
            "geometry": [{"lon": x, "lat": y} for x, y in ring]}]}).encode())
    if "copernicus" in url:
        m = re.search(r"N(\d\d)_00_E(\d{3})", url); la, lo = int(m[1]), int(m[2])
        z = np.tile(np.linspace(100, 200, 600), (600, 1))
        return Reply(tif("float32", z, from_origin(lo, la + 1, 1 / 600, 1 / 600)))
    if "worldcover" in url:
        a = np.full((1800, 1800), 10); a[:, :640] = 30
        return Reply(tif("uint8", a, from_origin(0, 3, 1 / 600, 1 / 600)))
    if "data_availability" in url:
        return Reply(b"data_id,min_date,max_date\nVIIRS_SNPP_SP,2000-01-01,2000-01-02\n")
    if "/area/csv/" in url:
        row = "1.05,1.05,330,0.4,0.4,2000-01-01,0730,N,VIIRS,n,2,290,5.5,D,0\n"
        return Reply(("latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,"
                      "confidence,version,bright_ti5,frp,daynight,type\n" + row + row).encode())
    if "open-meteo" in url:
        t = pd.date_range(params["start_date"], params["end_date"] + " 23:00", freq="h")
        h = {"time": [x.strftime("%Y-%m-%dT%H:%M") for x in t]}
        h.update({v: [1.0] * len(t) for v in params["hourly"].split(",")})
        return Reply(json.dumps({"latitude": params["latitude"], "longitude": params["longitude"], "hourly": h}).encode())
    raise AssertionError(url)

def test_end_to_end_without_vegetation(tmp_path, monkeypatch):
    monkeypatch.setattr(requests, "request", fake_request)
    monkeypatch.setenv("FIRMS_MAP_KEY", "SECRETKEY")
    cfg = yaml.safe_load(open("config/bandipur.yaml"))
    cfg["site"].update(id="test", expected_area_km2=[123.0], buffer_km=1)
    cfg["fires"].update(start="2000-01-01", end="2000-01-02")
    cfg["weather"].update(start="2000-01-01", end="2000-01-02")
    c = tmp_path / "c.yaml"; c.write_text(yaml.safe_dump(cfg))
    for stage in ["boundary", "terrain", "landcover", "fires", "weather", "unify", "audit"]:
        run.main([stage, "--config", str(c), "--data-dir", str(tmp_path)])
    out = tmp_path / "processed"
    cells = pd.read_parquet(out / "tables" / "grid_cells.parquet")
    assert cells.cell_id.is_unique and cells.in_park.sum() == pytest.approx(12300, rel=0.03)
    assert cells.slope_deg.median() == pytest.approx(0.0516, abs=0.005)
    assert cells.ndvi_latest.isna().all()                      # not obtained -> stays empty
    assert set(cells.landcover_class.dropna()) == {10, 30}
    f = pd.read_parquet(out / "tables" / "fire_with_context.parquet")
    assert len(f) == 1 and f.temperature_c.iloc[0] == 1.0       # duplicate rejected, weather joined
    assert "SECRETKEY" not in (tmp_path / "raw" / "manifest.jsonl").read_text()
    report = (out / "reports" / "quality_report.md").read_text()
    assert "ndvi_composites" in report and "UNDOCUMENTED" not in report
    run.main(["scenario", "--config", str(c), "--data-dir", str(tmp_path), "--start", "2000-01-01T06:00Z"])
    assert len(list((out / "tables").glob("scenario_*.csv"))) == 2

def test_vegetation_stage(tmp_path, monkeypatch):
    monkeypatch.setattr(requests, "request", fake_request)
    cfg = yaml.safe_load(open("config/bandipur.yaml"))
    cfg["site"].update(id="test", expected_area_km2=[123.0], buffer_km=1)
    c = tmp_path / "c.yaml"; c.write_text(yaml.safe_dump(cfg))
    args = ["--config", str(c), "--data-dir", str(tmp_path)]
    run.main(["boundary", *args])

    class Item:
        def __init__(self, ident):
            self.id = ident
            self.properties = {"datetime": "2000-01-01T00:00:00Z", "s2:processing_baseline": "05.00"}
            self.assets = {k: type("A", (), {"href": k}) for k in
                           ["250m_16_days_NDVI", "250m_16_days_pixel_reliability", "B8A", "B11", "SCL"]}
    values = {"250m_16_days_NDVI": 6000, "250m_16_days_pixel_reliability": 0, "B8A": 4000, "B11": 2000, "SCL": 4}
    monkeypatch.setattr(vegetation, "_search", lambda coll, *a, **k: [Item("MOD13Q1.test" if "modis" in coll else "S2.test")])
    monkeypatch.setattr(vegetation, "_read", lambda href, g:
                        (np.full((200, 200), values[href]), from_origin(0.9, 1.2, 0.002, 0.002), "EPSG:4326"))
    for stage in ["vegetation", "unify", "audit"]:
        run.main([stage, *args])
    cells = pd.read_parquet(tmp_path / "processed" / "tables" / "grid_cells.parquet")
    assert cells.ndvi_latest.median() == pytest.approx(0.6)
    assert cells.ndmi_median.median() == pytest.approx(0.5)
