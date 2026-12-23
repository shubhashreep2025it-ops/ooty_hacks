# Data sources

Checked by web search/fetch in December 2026. Nothing has been downloaded from these yet; the pipeline does that.
"Coverage" is the provider's product coverage; the pipeline clips to the study area.

| Data | Official link | Resolution | Time coverage used | Coverage | Licence / terms | Format | Access |
|---|---|---|---|---|---|---|---|
| Active and historical fire, FRP (MODIS, VIIRS) | https://firms.modaps.eosdis.nasa.gov/api/area/csv | ~1 km MODIS, 375 m VIIRS | MODIS from 2000, VIIRS from 2012; config picks range | Global | NASA open data; cite LANCE/FIRMS | CSV | Free MAP_KEY |
| Elevation: Copernicus DEM GLO-30 Public | https://registry.opendata.aws/copernicus-dem/ | ~30 m | Static | Global, few tiles withheld | Copernicus DEM licence (free; attribution and modification notice required) | COG GeoTIFF | None |
| Land cover: ESA WorldCover 2021 v200 | https://worldcover2021.esa.int/download | 10 m | 2021 | Global | CC BY 4.0 | COG GeoTIFF | None |
| NDVI: MODIS 13Q1 v061 | https://planetarycomputer.microsoft.com/api/stac/v1/collections/modis-13Q1-061 | 250 m, 16-day | Config range | Global | LP DAAC: no restrictions on use | COG GeoTIFF | None |
| Vegetation moisture proxy: Sentinel-2 L2A (NDMI) | https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a | 20 m bands | Config range | Global land | Copernicus Sentinel terms (free, attribution) | COG GeoTIFF | None |
| Temperature, RH, soil moisture: ERA5-Land | https://open-meteo.com/en/docs/historical-weather-api | ~11 km, hourly | Config range (from 1950) | Global land | CC BY 4.0; free API is non-commercial, call limits | JSON | None |
| Wind, rainfall: ERA5 | same | ~25 km, hourly | Config range (from 1940) | Global | same | JSON | None |
| Boundary: OpenStreetMap | https://overpass-api.de/api/interpreter | vector | Current at download | Global | ODbL (attribution, share-alike) | JSON to GeoJSON | None |
| Fuel parameters: Scott & Burgan models | https://www.fs.usda.gov/sites/default/files/fsveg-userguide-apdx-n-fuel-model.pdf | lookup table | 2005 models | US-derived | US Forest Service publication | PDF, transcribed to config/fuel_models.csv | None |

## Citations
- NASA FIRMS, LANCE / EOSDIS. Cite the specific product IDs recorded in the download manifest.
- Copernicus DEM, accessed from https://registry.opendata.aws/copernicus-dem.
- Zanaga et al., ESA WorldCover 10 m 2021 v200, https://doi.org/10.5281/zenodo.7254221
- Zippenfenig, P. (2023). Open-Meteo.com Weather API, https://doi.org/10.5281/zenodo.7970649. Contains modified Copernicus Climate Change Service information.
- MODIS MOD13Q1 / MYD13Q1 v061, NASA LP DAAC.
- Contains modified Copernicus Sentinel data.
- Boundary (c) OpenStreetMap contributors.
- Scott, J.H.; Burgan, R.E. (2005). RMRS-GTR-153.

## Official area figures used to check the boundary
- Critical tiger habitat 872.24 km2: https://mee-tr.wii.gov.in/Home/Geospatial/bandipur-tiger-reserve (reserve total 1,469.69 km2)
- National park 912.04 km2 as quoted by secondary sources. Sources also quote 868.63 and 874.20 km2.

## Not available or not included
| Need | Status | Legitimate route |
|---|---|---|
| Official legal boundary as GIS | No open download identified | Request from Karnataka Forest Department; set `boundary_path` |
| Forest type (moist/dry deciduous, scrub) | WorldCover only says "tree cover" | FSI forest type maps (request), or classify Sentinel-2 with field labels |
| Measured fuel load / fuel moisture | None identified for the park | Field plots; calibrate fuel_models.csv |
| Canopy height, base height, bulk density (crown fire) | Not included | Global canopy height products, field data |
| Tree inventory | Not available; do not infer from land cover | Any procedural trees in the 3D view must be labelled SIMULATED |
| Station weather | Not included | India Meteorological Department data request |
| Fire perimeters / burned area for validation | Not included | MODIS MCD64A1, Sentinel-2 dNBR, Forest Department records; FSI alerts at https://fsiforestfire.gov.in |
| Ignition causes, roads, settlements | Not included; matter for ignition risk | OSM roads and villages as distance layers |
