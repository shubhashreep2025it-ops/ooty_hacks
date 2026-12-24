# Data dictionary

Empty means not observed or not obtained. Nothing is gap-filled.

| Column | Unit | Value type | Source | Description |
|---|---|---|---|---|
| cell_id | - | derived | pipeline | row*width+col on the projected grid |
| x_m | m | derived | pipeline | Cell centre easting (UTM) |
| y_m | m | derived | pipeline | Cell centre northing (UTM) |
| latitude | deg WGS84 | derived/measured | grid or FIRMS | Cell centre, or detection pixel centre |
| longitude | deg WGS84 | derived/measured | grid or FIRMS | Cell centre, or detection pixel centre |
| in_park | bool | derived | boundary | Inside the park boundary (false = buffer) |
| elevation_m | m (EGM2008) | derived (resampled) | Copernicus GLO-30 | Mean surface height, includes canopy |
| slope_deg | deg | derived | Copernicus GLO-30 | Mean of 30 m slope |
| aspect_deg | deg from N | derived | Copernicus GLO-30 | Downslope direction; empty if flat or mixed |
| landcover_class | code | satellite classification | WorldCover 2021 | Majority class; this is the vegetation type available |
| tree_fraction | 0-1 | derived | WorldCover 2021 | Share of cell mapped as tree cover (not a tree count) |
| shrub_fraction | 0-1 | derived | WorldCover 2021 | Share mapped as shrubland |
| grass_fraction | 0-1 | derived | WorldCover 2021 | Share mapped as grassland |
| fuel_load_dead_kgm2 | kg/m2 | ESTIMATED | fuel_models.csv | Dead surface fuel from US model lookup |
| fuel_bed_depth_m | m | ESTIMATED | fuel_models.csv | Fuel bed depth from US model lookup |
| ndvi_latest | - | satellite derived | MODIS 13Q1 v061 | Latest 16-day composite in range |
| ndmi_median | - | derived PROXY | Sentinel-2 L2A | Vegetation moisture index, not fuel moisture % |
| ndmi_valid_days | days | derived | Sentinel-2 L2A | Clear observations behind the median |
| fire_days_history | days | derived | FIRMS | Distinct days with a detection centred in the cell |
| era5_land_node_id | - | derived | pipeline | Nearest ERA5-Land node |
| era5_node_id | - | derived | pipeline | Nearest ERA5 node |
| node_id | - | derived | pipeline | Weather node identifier |
| node_lat | deg | derived | pipeline | Requested node latitude |
| node_lon | deg | derived | pipeline | Requested node longitude |
| returned_lat | deg | source metadata | Open-Meteo | Grid latitude returned by the API |
| returned_lon | deg | source metadata | Open-Meteo | Grid longitude returned by the API |
| timestamp_utc | UTC | measured/model time | FIRMS or ERA5 | Date and time (IST = UTC+05:30) |
| temperature_c | degC | modelled reanalysis | ERA5-Land | 2 m air temperature |
| relative_humidity_pct | % | modelled reanalysis | ERA5-Land | 2 m relative humidity |
| soil_moisture_m3m3 | m3/m3 | modelled reanalysis | ERA5-Land | Volumetric water, 0-7 cm |
| wind_speed_ms | m/s | modelled reanalysis | ERA5 | 10 m open-terrain wind speed |
| wind_from_deg | deg | modelled reanalysis | ERA5 | Direction wind blows FROM; spread heads +180 |
| rainfall_mm | mm/h | modelled reanalysis | ERA5 | Precipitation in the preceding hour |
| value_type | - | label | pipeline | How the row was produced |
| frp | MW | satellite retrieval | FIRMS | Fire radiative power |
| confidence | l/n/h or 0-100 | source metadata | FIRMS | VIIRS letters; MODIS percent |
| acq_date | date | measured | FIRMS | Acquisition date (UTC) |
| acq_time | HHMM | measured | FIRMS | Acquisition time (UTC) |
| satellite | - | source metadata | FIRMS | Platform |
| instrument | - | source metadata | FIRMS | Sensor |
| version | - | source metadata | FIRMS | Collection / processing version |
| daynight | D/N | source metadata | FIRMS | Day or night overpass |
| bright_ti4 | K | measured | FIRMS VIIRS | I-4 brightness temperature |
| bright_ti5 | K | measured | FIRMS VIIRS | I-5 brightness temperature |
| brightness | K | measured | FIRMS MODIS | Channel 21/22 brightness temperature |
| bright_t31 | K | measured | FIRMS MODIS | Channel 31 brightness temperature |
| scan | km | source metadata | FIRMS | Pixel size across scan |
| track | km | source metadata | FIRMS | Pixel size along track |
| type | code | source metadata | FIRMS SP | 0 vegetation fire,1 volcano,2 static,3 offshore; empty in NRT |
| source | - | label | pipeline | FIRMS product |
| in_study_area | bool | derived | boundary | Inside buffered study area |
| weather_hour_utc | UTC | derived | pipeline | Hour used to join weather |
| composite_start | date | source metadata | MODIS | Start of 16-day composite |
| product | - | source metadata | MODIS | MOD (Terra) or MYD (Aqua) |
| mean_ndvi | - | derived | MODIS | Mean over valid grid cells |
| valid_fraction | 0-1 | derived | pipeline | Grid cells passing quality mask |
| items | - | source metadata | MODIS | STAC item ids |

## Simulator outputs (NOT part of this dataset; produced later by the spread model)

| Output | Unit |
|---|---|
| ignition_probability | 0-1 |
| burn_probability_t10/t30/t60 | 0-1 |
| cell_state | unburned/burning/burned |
| newly_affected_area_ha | ha |
| cumulative_burned_area_ha | ha |
