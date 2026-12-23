"""Study boundary (OSM or user file), projected CRS and common grid."""
import json, math
from shapely.geometry import shape, LineString
from shapely.ops import polygonize, unary_union
from .common import utm_epsg, reproj_geom, write_geojson

OVERPASS = "https://overpass-api.de/api/interpreter"

def _osm_geom(el):
    ways = [el] if el["type"] == "way" else [m for m in el.get("members", []) if m["type"] == "way"]
    def poly(role):
        lines = [LineString([(p["lon"], p["lat"]) for p in w["geometry"]]) for w in ways
                 if w.get("geometry") and (el["type"] == "way" or (w.get("role") == "inner") == (role == "inner"))]
        return unary_union(list(polygonize(unary_union(lines)))) if lines else None
    outer, inner = poly("outer"), poly("inner") if el["type"] == "relation" else None
    return outer.difference(inner) if outer is not None and inner is not None else outer

def _area_km2(g):
    c = g.centroid
    return reproj_geom(g, 4326, utm_epsg(c.x, c.y)).area / 1e6

def run(ctx):
    s = ctx.cfg["site"]
    if s.get("boundary_path"):
        gj = json.loads(open(s["boundary_path"]).read())
        park = unary_union([shape(f["geometry"]) for f in gj.get("features", [gj])])
        props = {"source": "user file", "file": s["boundary_path"]}
    else:
        q = (f'[out:json][timeout:180];(relation["name"~"{s["osm_name_regex"]}",i]["boundary"~"protected_area|national_park"];'
             f'way["name"~"{s["osm_name_regex"]}",i]["boundary"~"protected_area|national_park"];);out geom;')
        f = ctx.fetch(OVERPASS, "boundary/osm.json", data={"data": q})
        cands = []
        for el in json.loads(f.read_text())["elements"]:
            g = _osm_geom(el)
            if g is not None and not g.is_empty:
                a = _area_km2(g)
                err = min(abs(a - e) / e for e in s["expected_area_km2"])
                cands.append((err, g, {"source": "OpenStreetMap (ODbL)", "osm_type": el["type"], "osm_id": el["id"],
                                       "name": el.get("tags", {}).get("name"), "area_km2": round(a, 2)}))
        if not cands:
            raise SystemExit("No OSM boundary found. Set site.boundary_path to an official GeoJSON.")
        cands.sort(key=lambda c: c[0])
        err, park, props = cands[0]
        if err > 0.15:
            raise SystemExit("OSM boundaries differ from published area by >15%: "
                             + str([c[2] for c in cands]) + ". Set site.boundary_path.")
    props["area_km2"] = round(_area_km2(park), 2)
    props["legal_status"] = "not a legal survey boundary; verify against the state notification"

    c = park.centroid
    crs = ctx.cfg["grid"]["crs"]
    crs = f"EPSG:{utm_epsg(c.x, c.y)}" if crs == "auto" else crs
    res = ctx.cfg["grid"]["resolution_m"]
    study_p = reproj_geom(park, 4326, crs).buffer(s["buffer_km"] * 1000)
    minx, miny, maxx, maxy = study_p.bounds
    x0, y0 = math.floor(minx / res) * res, math.ceil(maxy / res) * res
    meta = {"crs": crs, "res": res, "x0": x0, "y0": y0,
            "width": math.ceil((maxx - x0) / res), "height": math.ceil((y0 - miny) / res)}
    v = ctx.out / "vector"
    write_geojson(v / "boundary.geojson", [(park, props)])
    write_geojson(v / "study_area.geojson", [(reproj_geom(study_p, crs, 4326), {"buffer_km": s["buffer_km"]})])
    (v / "grid.json").write_text(json.dumps(meta))
    print("boundary:", props, "\ngrid:", meta)
