# Geographic data registry

The backend `/datasets` endpoint exposes these metadata. This table distinguishes
remote map services from data ingested by the local simulation.
`Not ingested` means the application does not download, cache, validate, or use
that source in a model calculation.

| Source | Role and resolution | CRS / time | License and attribution | Current status |
| --- | --- | --- | --- | --- |
| [Esri World Imagery](https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer) | Satellite basemap; source resolution and acquisition dates vary by location and contributor | Served as Web Mercator tiles (EPSG:3857); imagery is not live | Esri service terms and underlying contributor terms apply. Attribute Esri, Maxar, Earthstar Geographics, and the GIS User Community. | Remote tiles configured; imagery is not locally ingested |
| [AWS Terrain Tiles](https://registry.opendata.aws/terrain-tiles/) | Bare-earth terrain; resolution varies by source and zoom, so it is not a uniform 30 m DEM | Web Mercator tile matrix; Terrarium RGB elevation encoding | Mixed-source attribution requirements apply. See [Tilezen's attribution guidance](https://github.com/tilezen/joerd/blob/master/docs/attribution.md); relevant sources include USGS SRTM and Copernicus products. | Remote terrain source configured for MapLibre; no local DEM processing |
| [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) | Active-fire detections; VIIRS 375 m and MODIS 1 km products | WGS 84 (EPSG:4326); near-real-time and archive availability varies by sensor | NASA Earthdata policies apply; cite NASA FIRMS and the selected sensor product. API access requires a user-provided `MAP_KEY`. | Not ingested; no key configured |
| [Copernicus DEM GLO-30](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM) | Global elevation model; 1 arc-second posting (approximately 30 m) | WGS 84 horizontal; EGM2008 vertical datum; static product | Copernicus DEM license and attribution terms apply. Verify current product terms before redistribution. | Not ingested |
| [ESA WorldCover 2021](https://esa-worldcover.org/en) | Global land-cover classification at 10 m | EPSG:4326; 2021 product | CC BY 4.0 attribution required | Not ingested |
| [ERA5 hourly single levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) | Atmospheric reanalysis; 0.25° grid (about 31 km for the atmospheric fields) | Regular latitude-longitude grid; hourly estimates with update latency | Copernicus Climate Data Store terms apply; account and data selection required | Not ingested |
| [NASA SRTM](https://www.earthdata.nasa.gov/data/instruments/srtm) | Elevation; approximately 1 arc-second (~30 m) for global SRTM products | WGS 84 horizontal; EGM96 vertical datum; static product | Publicly available USGS/NASA data; credit USGS/NASA as appropriate | Not separately ingested; may contribute to the mixed-source terrain tiles |

## Data classification

- **Observed or imagery data:** Esri source imagery has varying acquisition
  dates; it is not a live feed. No NASA FIRMS detections are loaded.
- **Derived data:** the web terrain service serves elevation tiles from multiple
  source datasets. FIRELINE does not run local reprojection or terrain
  preprocessing.
- **Estimated data:** the simulation's terrain slope, fuel load, and fuel
  moisture defaults are temporary assumptions, not measurements. No tree points
  are generated or represented as surveyed.
- **Simulated predictions:** current fire cells and the displayed perimeter
  come from the grid prototype's heuristic propagation. They are not validated
  forecasts or actual incident boundaries.

Before ingesting an external dataset, validate its product version, temporal
coverage, datum, spatial coverage, missing-data behavior, licensing, and
attribution for the exact Bandipur query. Keep source metadata with any derived
artifact. Do not use the organizer-provided dataset.
