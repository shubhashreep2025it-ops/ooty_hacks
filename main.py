
import os

from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from simulation.engine import FireSimulation
from simulation.geography import STUDY_AREA, coordinates_to_cell


app = FastAPI(
    title="FIRELINE API",
    description="Wildfire Simulation and Decision Support Platform",
    version="1.0.0"
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "FIRELINE_ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH"],
    allow_headers=["Content-Type"],
)


@app.exception_handler(RequestValidationError)
async def handle_request_validation_error(request, error):
    details = [
        {key: value for key, value in item.items() if key != "input"}
        for item in error.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={"detail": jsonable_encoder(details)},
    )


# Simulation configuration
GRID_ROWS = 64
GRID_COLS = 64
TIME_STEP_MINUTES = 10

simulation = FireSimulation(
    rows=GRID_ROWS,
    cols=GRID_COLS,
    time_step_minutes=TIME_STEP_MINUTES
)


class IgnitionRequest(BaseModel):
    row: int = Field(ge=0, lt=GRID_ROWS)
    col: int = Field(ge=0, lt=GRID_COLS)


class IgnitionLocationRequest(BaseModel):
    latitude: float = Field(ge=-90, le=90, allow_inf_nan=False)
    longitude: float = Field(ge=-180, le=180, allow_inf_nan=False)


class EnvironmentRequest(BaseModel):
    wind_speed_mps: float = Field(ge=0, le=30, allow_inf_nan=False)
    wind_direction_deg: float = Field(ge=0, le=360, allow_inf_nan=False)
    fuel_moisture: float = Field(ge=0, le=1, allow_inf_nan=False)


@app.get("/")
def home():
    return {
        "project": "FIRELINE",
        "message": "Wildfire Simulation API is running"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/study-area")
def study_area():
    return STUDY_AREA


@app.get("/datasets")
def available_datasets():
    return {
        "datasets": [
            {
                "name": "Esri World Imagery",
                "role": "Satellite basemap",
                "source_url": (
                    "https://server.arcgisonline.com/ArcGIS/rest/services/"
                    "World_Imagery/MapServer"
                ),
                "access": "Public XYZ tiles; requires internet access",
                "resolution": "Varies by imagery contributor and location",
                "temporal_resolution": "Acquisition dates vary; not live imagery",
                "crs": "Web Mercator tiles (EPSG:3857)",
                "attribution": (
                    "Esri, Maxar, Earthstar Geographics, and GIS User Community"
                ),
                "license": "Esri service terms and underlying contributor terms apply",
                "loaded": False,
            },
            {
                "name": "NASA FIRMS",
                "role": "Satellite active-fire detections",
                "source_url": "https://firms.modaps.eosdis.nasa.gov/",
                "access": "Requires a MAP_KEY for the FIRMS API",
                "resolution": "VIIRS 375 m; MODIS 1 km",
                "temporal_resolution": "Sensor-dependent near-real-time and archive data",
                "crs": "WGS 84 (EPSG:4326)",
                "license": "NASA Earthdata data policy; cite NASA FIRMS",
                "loaded": False,
            },
            {
                "name": "Copernicus DEM GLO-30",
                "role": "Elevation",
                "source_url": (
                    "https://dataspace.copernicus.eu/explore-data/"
                    "data-collections/copernicus-contributing-missions/collections-description/COP-DEM"
                ),
                "access": "Public data access; not downloaded by this prototype",
                "resolution": "1 arc-second (approximately 30 m)",
                "temporal_resolution": "Static elevation model",
                "crs": "WGS 84 horizontal; EGM2008 vertical datum",
                "license": "Copernicus DEM licence and attribution apply",
                "loaded": False,
            },
            {
                "name": "NASA SRTM",
                "role": "Alternative elevation source",
                "source_url": "https://www.earthdata.nasa.gov/data/instruments/srtm",
                "access": "Public data access; not downloaded by this prototype",
                "resolution": "Approximately 1 arc-second (~30 m) for global products",
                "temporal_resolution": "Static elevation model",
                "crs": "WGS 84 horizontal; EGM96 vertical datum",
                "license": "Publicly available USGS/NASA data; attribution requested",
                "loaded": False,
            },
            {
                "name": "AWS Terrain Tiles (Terrarium)",
                "role": "Web elevation tiles for map terrain rendering",
                "source_url": "https://registry.opendata.aws/terrain-tiles/",
                "access": "Public tile endpoint; requires internet access",
                "resolution": "Varies by source and zoom; not a uniform local DEM",
                "crs": "Web Mercator tile grid; elevation encoded in Terrarium RGB",
                "license": (
                    "Mixed-source terms; attribution requirements listed at "
                    "https://github.com/tilezen/joerd/blob/master/docs/attribution.md"
                ),
                "loaded": False,
            },
            {
                "name": "ESA WorldCover 2021",
                "role": "Land-cover classification",
                "source_url": "https://esa-worldcover.org/en",
                "access": "Public product; not downloaded by this prototype",
                "resolution": "10 m",
                "temporal_resolution": "2021 global land-cover product",
                "crs": "EPSG:4326",
                "license": "CC BY 4.0",
                "loaded": False,
            },
            {
                "name": "ERA5 hourly single levels",
                "role": "Historical/reanalysis weather fields",
                "source_url": (
                    "https://cds.climate.copernicus.eu/datasets/"
                    "reanalysis-era5-single-levels"
                ),
                "access": "Requires Copernicus Climate Data Store account and terms",
                "resolution": "0.25 degrees (~31 km atmospheric grid)",
                "temporal_resolution": "Hourly; reanalysis updated with latency",
                "crs": "Regular latitude-longitude grid",
                "license": "Copernicus Climate Data Store terms apply",
                "loaded": False,
            },
        ],
        "note": (
            "Registry metadata only. Except for remote map tile sources, no dataset "
            "is ingested, cached, or represented as a loaded observation."
        ),
    }


@app.get("/environment")
def environment():
    return {
        "wind_speed_mps": simulation.wind_speed_mps,
        "wind_direction_deg": simulation.wind_direction_deg,
        "fuel_moisture": next(iter(simulation.terrain.values()))["fuel_moisture"],
        "temperature_c": None,
        "relative_humidity_pct": None,
        "status": "wind and fuel moisture are user-supplied prototype inputs",
    }


@app.patch("/environment")
def update_environment(request: EnvironmentRequest):
    try:
        simulation.set_environment(
            request.wind_speed_mps,
            request.wind_direction_deg,
            request.fuel_moisture,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    return environment()


@app.post("/simulation/ignite")
def ignite_fire(request: IgnitionRequest):

    try:
        simulation.ignite_cell(request.row, request.col)

        return {
            "message": "Fire ignition registered",
            "row": request.row,
            "col": request.col
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


@app.post("/simulation/ignite-location")
def ignite_at_location(request: IgnitionLocationRequest):
    try:
        row, col = coordinates_to_cell(
            request.latitude,
            request.longitude,
            GRID_ROWS,
            GRID_COLS,
        )
        simulation.ignite_cell(row, col)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    return {
        "message": "Prototype ignition registered",
        "latitude": request.latitude,
        "longitude": request.longitude,
        "row": row,
        "col": col,
        "model_status": "prototype heuristic; not scientifically validated",
    }


@app.post("/simulation/step")
def advance_simulation():

    return simulation.advance_step()


@app.post("/simulation/pause")
def pause_simulation():
    simulation.paused = True
    return simulation.get_fire_summary()


@app.post("/simulation/resume")
def resume_simulation():
    simulation.paused = False
    return simulation.get_fire_summary()


@app.get("/simulation/perimeter")
def simulation_perimeter():
    return simulation.get_fire_perimeter()


@app.get("/simulation/summary")
def simulation_summary():

    return simulation.get_fire_summary()


@app.post("/simulation/reset")
def reset_simulation():

    global simulation

    simulation = FireSimulation(
        rows=GRID_ROWS,
        cols=GRID_COLS,
        time_step_minutes=TIME_STEP_MINUTES
    )

    return {
        "message": "Simulation reset successfully",
        "simulation": simulation.get_fire_summary()
    }
