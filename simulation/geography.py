import math


STUDY_AREA = {
    "name": "Bandipur study window",
    "park": "Bandipur Tiger Reserve",
    "state": "Karnataka",
    "country": "India",
    "center": {"latitude": 11.8, "longitude": 76.75},
    "bounds": {
        "west": 76.5,
        "south": 11.55,
        "east": 77.0,
        "north": 12.05,
    },
    "crs": "EPSG:4326",
    "extent_note": (
        "Rectangular study window for the prototype, not an official park boundary."
    ),
}


def coordinates_to_cell(latitude, longitude, rows, cols):
    bounds = STUDY_AREA["bounds"]
    if not (
        bounds["south"] <= latitude < bounds["north"]
        and bounds["west"] <= longitude < bounds["east"]
    ):
        raise ValueError("Coordinates are outside the Bandipur study window")

    row = int((bounds["north"] - latitude) / (bounds["north"] - bounds["south"]) * rows)
    col = int((longitude - bounds["west"]) / (bounds["east"] - bounds["west"]) * cols)
    return row, col


def cell_center(row, col, rows, cols):
    bounds = STUDY_AREA["bounds"]
    latitude = bounds["north"] - (row + 0.5) / rows * (
        bounds["north"] - bounds["south"]
    )
    longitude = bounds["west"] + (col + 0.5) / cols * (
        bounds["east"] - bounds["west"]
    )
    return latitude, longitude


def cell_area_km2(row, rows, cols):
    bounds = STUDY_AREA["bounds"]
    latitude_step = (bounds["north"] - bounds["south"]) / rows
    longitude_step = (bounds["east"] - bounds["west"]) / cols
    north = bounds["north"] - row * latitude_step
    south = north - latitude_step
    radius_km = 6371.0088
    return (
        radius_km**2
        * math.radians(longitude_step)
        * (math.sin(math.radians(north)) - math.sin(math.radians(south)))
    )


def perimeter_geojson(cells, rows, cols):
    occupied = {
        (cell.row, cell.col)
        for row in cells
        for cell in row
        if cell.cumulative_burned
    }
    if not occupied:
        return {"type": "FeatureCollection", "features": []}

    remaining = set(occupied)
    features = []
    bounds = STUDY_AREA["bounds"]

    def to_coordinate(point):
        col, row = point
        longitude = bounds["west"] + col / cols * (
            bounds["east"] - bounds["west"]
        )
        latitude = bounds["north"] - row / rows * (
            bounds["north"] - bounds["south"]
        )
        return [longitude, latitude]

    def signed_area(ring):
        return sum(
            ring[index][0] * ring[index + 1][1]
            - ring[index + 1][0] * ring[index][1]
            for index in range(len(ring) - 1)
        ) / 2

    def contains(point, ring):
        x, y = point
        inside = False
        for index in range(len(ring) - 1):
            x1, y1 = ring[index]
            x2, y2 = ring[index + 1]
            if (y1 > y) != (y2 > y):
                crossing_x = (x2 - x1) * (y - y1) / (y2 - y1) + x1
                if x < crossing_x:
                    inside = not inside
        return inside

    while remaining:
        seed = remaining.pop()
        component = {seed}
        stack = [seed]
        while stack:
            row, col = stack.pop()
            for neighbor in (
                (row - 1, col),
                (row + 1, col),
                (row, col - 1),
                (row, col + 1),
            ):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    component.add(neighbor)
                    stack.append(neighbor)

        edges = []
        for row, col in component:
            if (row - 1, col) not in component:
                edges.append(((col, row), (col + 1, row)))
            if (row, col + 1) not in component:
                edges.append(((col + 1, row), (col + 1, row + 1)))
            if (row + 1, col) not in component:
                edges.append(((col + 1, row + 1), (col, row + 1)))
            if (row, col - 1) not in component:
                edges.append(((col, row + 1), (col, row)))

        outgoing = {}
        for edge in edges:
            outgoing.setdefault(edge[0], []).append(edge)

        rings = []
        while edges:
            first = edges.pop()
            outgoing[first[0]].remove(first)
            ring_points = [first[0], first[1]]
            current = first[1]
            while current != ring_points[0]:
                next_edges = outgoing.get(current, [])
                if not next_edges:
                    raise ValueError("Unable to close a fire perimeter ring")
                edge = next_edges.pop()
                edges.remove(edge)
                ring_points.append(edge[1])
                current = edge[1]
            rings.append([to_coordinate(point) for point in ring_points])

        if rings:
            outer = max(rings, key=lambda ring: abs(signed_area(ring)))
            if signed_area(outer) < 0:
                outer.reverse()
            polygon_rings = [outer]
            for ring in rings:
                if ring is outer or not contains(ring[0], outer):
                    continue
                if signed_area(ring) > 0:
                    ring.reverse()
                polygon_rings.append(ring)
            features.append({
                "type": "Feature",
                "properties": {"source": "prototype raster-cell perimeter"},
                "geometry": {"type": "Polygon", "coordinates": polygon_rings},
            })

    return {"type": "FeatureCollection", "features": features}
