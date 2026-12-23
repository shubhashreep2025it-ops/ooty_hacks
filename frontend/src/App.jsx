import { useCallback, useEffect, useRef, useState } from 'react'
import {
  Map as MapLibreMap,
  Marker,
  NavigationControl,
  ScaleControl,
  setWorkerUrl
} from 'maplibre-gl'
import maplibreWorkerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?url'
import 'maplibre-gl/dist/maplibre-gl.css'
import './App.css'

const BANDIPUR = [76.75, 11.8]
const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
const EMPTY_FEATURE_COLLECTION = { type: 'FeatureCollection', features: [] }

setWorkerUrl(maplibreWorkerUrl)

async function requestApi(path, options) {
  const response = await fetch(`${API_BASE_URL}${path}`, options)
  const result = await response.json()
  if (!response.ok) {
    throw new Error(result.detail || `API request failed (${response.status})`)
  }
  return result
}

function App() {
  const mapContainer = useRef(null)
  const mapRef = useRef(null)
  const markerRef = useRef(null)
  const perimeterRef = useRef(EMPTY_FEATURE_COLLECTION)
  const [mapStatus, setMapStatus] = useState('Loading satellite imagery...')
  const [mapError, setMapError] = useState('')
  const [apiStatus, setApiStatus] = useState('Connecting...')
  const [apiError, setApiError] = useState('')
  const [studyArea, setStudyArea] = useState(null)
  const [datasets, setDatasets] = useState([])
  const [environment, setEnvironment] = useState({
    wind_speed_mps: 3,
    wind_direction_deg: 90,
    fuel_moisture: 0.2
  })
  const [selectedLocation, setSelectedLocation] = useState({
    longitude: BANDIPUR[0],
    latitude: BANDIPUR[1]
  })
  const [summary, setSummary] = useState(null)
  const [firePerimeter, setFirePerimeter] = useState(
    EMPTY_FEATURE_COLLECTION
  )
  const [actionError, setActionError] = useState('')
  const [isRunning, setIsRunning] = useState(false)
  const [simulationSpeed, setSimulationSpeed] = useState(1)
  const [isBusy, setIsBusy] = useState(false)

  const refreshState = useCallback(async () => {
    try {
      const [nextSummary, nextPerimeter, nextEnvironment] = await Promise.all([
        requestApi('/simulation/summary'),
        requestApi('/simulation/perimeter'),
        requestApi('/environment')
      ])
      perimeterRef.current = nextPerimeter
      setSummary(nextSummary)
      setFirePerimeter(nextPerimeter)
      setEnvironment(nextEnvironment)
      setApiStatus('Connected')
      setApiError('')
    } catch (error) {
      setApiStatus('Offline')
      setApiError(error.message)
      throw error
    }
  }, [])

  const runStep = useCallback(async () => {
    if (isBusy) return
    setIsBusy(true)
    setActionError('')
    try {
      await requestApi('/simulation/step', { method: 'POST' })
      await refreshState()
    } catch (error) {
      setActionError(error.message)
      setIsRunning(false)
    } finally {
      setIsBusy(false)
    }
  }, [isBusy, refreshState])

  useEffect(() => {
    let active = true
    async function loadInitialState() {
      try {
        const [area, datasetResult] = await Promise.all([
          requestApi('/study-area'),
          requestApi('/datasets')
        ])
        if (!active) return
        setStudyArea(area)
        setDatasets(datasetResult.datasets)
        await refreshState()
      } catch (error) {
        if (!active) return
        console.error('Unable to connect to the FIRELINE API:', error)
        setApiStatus('Offline')
        setApiError(error.message)
      }
    }
    loadInitialState()
    return () => {
      active = false
    }
  }, [refreshState])

  useEffect(() => {
    if (!isRunning || !summary || summary.paused) return undefined
    const timer = window.setInterval(
      runStep,
      Math.max(750, 3000 / simulationSpeed)
    )
    return () => window.clearInterval(timer)
  }, [isRunning, runStep, simulationSpeed, summary])

  useEffect(() => {
    const source = mapRef.current?.getSource('fire-perimeter')
    if (source) source.setData(firePerimeter)
  }, [firePerimeter])

  useEffect(() => {
    if (!mapContainer.current || mapRef.current) return undefined

    let map
    let hasMapError = false

    try {
      map = new MapLibreMap({
        container: mapContainer.current,
        center: BANDIPUR,
        zoom: 10,
        pitch: 45,
        bearing: 0,
        maxZoom: 19,
        style: {
          version: 8,
          sources: {
            satellite: {
              type: 'raster',
              tiles: [
                'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'
              ],
              tileSize: 256,
              attribution:
                'Imagery: Esri, Maxar, Earthstar Geographics, and GIS User Community'
            },
            elevation: {
              type: 'raster-dem',
              tiles: [
                'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png'
              ],
              tileSize: 256,
              maxzoom: 15,
              encoding: 'terrarium',
              attribution:
                'Elevation: AWS Terrain Tiles / Mapzen; SRTM courtesy of USGS; Copernicus data and information funded by the European Union'
            }
          },
          layers: [
            {
              id: 'satellite-layer',
              type: 'raster',
              source: 'satellite'
            }
          ]
        },
        attributionControl: true
      })

      mapRef.current = map
      map.addControl(new NavigationControl(), 'top-right')
      map.addControl(new ScaleControl(), 'bottom-left')
      markerRef.current = new Marker({ color: '#e98258' })
        .setLngLat(BANDIPUR)
        .addTo(map)

      map.on('load', () => {
        map.addSource('fire-perimeter', {
          type: 'geojson',
          data: perimeterRef.current
        })
        map.addLayer({
          id: 'fire-perimeter-fill',
          type: 'fill',
          source: 'fire-perimeter',
          paint: {
            'fill-color': '#f2764c',
            'fill-opacity': 0.2
          }
        })
        map.addLayer({
          id: 'fire-perimeter-outline',
          type: 'line',
          source: 'fire-perimeter',
          paint: {
            'line-color': '#ff9a68',
            'line-width': 2.5
          }
        })

        try {
          map.setTerrain({ source: 'elevation', exaggeration: 1.15 })
          setMapStatus('Satellite imagery loaded; terrain enabled')
        } catch (error) {
          console.error('Unable to enable terrain:', error)
          setMapStatus('Satellite imagery loaded; terrain unavailable')
        }
      })

      map.on('click', (event) => {
        const location = {
          longitude: event.lngLat.lng,
          latitude: event.lngLat.lat
        }
        setSelectedLocation(location)
        markerRef.current?.setLngLat([
          location.longitude,
          location.latitude
        ])
      })

      map.on('error', () => {
        if (hasMapError) return
        hasMapError = true
        setMapStatus('Map resource unavailable')
        setMapError(
          'A map resource could not be loaded. The dashboard remains available; map interaction or imagery may be unavailable.'
        )
      })
    } catch (error) {
      console.error('Unable to initialize the map:', error)
      window.setTimeout(() => {
        setMapStatus('Map initialization failed')
        setMapError(
          'The interactive map could not be initialized. Reload the page or check browser graphics support.'
        )
      }, 0)
    }

    return () => {
      markerRef.current?.remove()
      map?.remove()
      mapRef.current = null
      markerRef.current = null
    }
  }, [])

  const locateBandipur = () => {
    mapRef.current?.flyTo({
      center: BANDIPUR,
      zoom: 11,
      pitch: 45,
      duration: 1500
    })
  }

  const igniteSelectedLocation = async () => {
    setIsBusy(true)
    setActionError('')
    try {
      await requestApi('/simulation/ignite-location', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(selectedLocation)
      })
      await refreshState()
    } catch (error) {
      setActionError(error.message)
    } finally {
      setIsBusy(false)
    }
  }

  const applyEnvironment = async (event) => {
    event.preventDefault()
    setIsBusy(true)
    setActionError('')
    try {
      const updatedEnvironment = await requestApi('/environment', {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          wind_speed_mps: Number(environment.wind_speed_mps),
          wind_direction_deg: Number(environment.wind_direction_deg),
          fuel_moisture: Number(environment.fuel_moisture)
        })
      })
      setEnvironment(updatedEnvironment)
    } catch (error) {
      setActionError(error.message)
    } finally {
      setIsBusy(false)
    }
  }

  const pauseSimulation = async () => {
    setIsBusy(true)
    setActionError('')
    try {
      await requestApi('/simulation/pause', { method: 'POST' })
      setIsRunning(false)
      await refreshState()
    } catch (error) {
      setActionError(error.message)
    } finally {
      setIsBusy(false)
    }
  }

  const resumeSimulation = async () => {
    setIsBusy(true)
    setActionError('')
    try {
      await requestApi('/simulation/resume', { method: 'POST' })
      setIsRunning(true)
      await refreshState()
    } catch (error) {
      setActionError(error.message)
    } finally {
      setIsBusy(false)
    }
  }

  const resetSimulation = async () => {
    setIsBusy(true)
    setActionError('')
    try {
      await requestApi('/simulation/reset', { method: 'POST' })
      setIsRunning(false)
      await refreshState()
    } catch (error) {
      setActionError(error.message)
    } finally {
      setIsBusy(false)
    }
  }

  const hasFire = Boolean(summary?.cumulative_affected_cells)
  const simulationLabel = summary?.paused
    ? 'Paused'
    : hasFire
      ? isRunning
        ? 'Running prototype'
        : 'Ready to advance'
      : 'Not started'

  return (
    <main className="fireline">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">F</div>
          <div>
            <h1>FIRELINE</h1>
            <span>WILDFIRE INTELLIGENCE SYSTEM</span>
          </div>
        </div>

        <div className="system-status">
          <span
            className={`status-dot ${apiStatus === 'Offline' ? 'offline' : ''}`}
          />
          API {apiStatus.toUpperCase()}
        </div>
      </header>

      <section className="dashboard">
        <aside className="sidebar">
          <div className="section-heading">
            <span>STUDY AREA</span>
            <span className="live-label">REGION 01</span>
          </div>

          <h2>Bandipur</h2>
          <p className="location">Karnataka, India</p>

          <div className="info-card">
            <span>SELECTED COORDINATES · WGS 84</span>
            <strong>{selectedLocation.latitude.toFixed(4)}° N</strong>
            <strong>{selectedLocation.longitude.toFixed(4)}° E</strong>
            <small>{studyArea?.extent_note}</small>
          </div>

          <button className="locate-button" onClick={locateBandipur}>
            Locate Bandipur
          </button>

          <div className="divider" />

          <div className="section-heading">
            <span>ENVIRONMENT INPUTS</span>
          </div>
          <p className="field-note">
            User-supplied values; wind and fuel moisture affect the prototype.
          </p>
          <form className="control-form" onSubmit={applyEnvironment}>
            <label>
              <span>Wind speed <b>{environment.wind_speed_mps} m/s</b></span>
              <input
                type="range"
                min="0"
                max="20"
                step="0.5"
                value={environment.wind_speed_mps}
                onChange={(event) =>
                  setEnvironment({
                    ...environment,
                    wind_speed_mps: event.target.value
                  })
                }
              />
            </label>
            <label>
              <span>
                Wind direction <b>{environment.wind_direction_deg}°</b>
              </span>
              <input
                type="range"
                min="0"
                max="360"
                step="5"
                value={environment.wind_direction_deg}
                onChange={(event) =>
                  setEnvironment({
                    ...environment,
                    wind_direction_deg: event.target.value
                  })
                }
              />
            </label>
            <label>
              <span>
                Fuel moisture <b>{Math.round(environment.fuel_moisture * 100)}%</b>
              </span>
              <input
                type="range"
                min="0"
                max="1"
                step="0.01"
                value={environment.fuel_moisture}
                onChange={(event) =>
                  setEnvironment({
                    ...environment,
                    fuel_moisture: event.target.value
                  })
                }
              />
            </label>
            <button className="secondary-button" type="submit" disabled={isBusy}>
              Apply environment
            </button>
          </form>

          <div className="divider" />

          <div className="section-heading">
            <span>IGNITION LOCATION</span>
          </div>
          <p className="field-note">Click the map to select a location.</p>
          <button
            className="secondary-button"
            onClick={igniteSelectedLocation}
            disabled={isBusy || apiStatus !== 'Connected'}
          >
            Ignite at selected location
          </button>

          <div className="divider" />

          <div className="section-heading">
            <span>SIMULATION CONTROLS</span>
          </div>
          <div className="status-card">
            <span className="status-indicator" />
            <div>
              <strong>{simulationLabel}</strong>
              <small>
                {summary
                  ? `Model time ${summary.simulation_time_minutes} min`
                  : 'Waiting for backend'}
              </small>
            </div>
          </div>
          <div className="simulation-actions">
            <button
              className="secondary-button"
              onClick={() => setIsRunning(true)}
              disabled={!hasFire || isBusy || isRunning || summary?.paused}
            >
              Start
            </button>
            {summary?.paused ? (
              <button
                className="secondary-button"
                onClick={resumeSimulation}
                disabled={isBusy}
              >
                Resume
              </button>
            ) : (
              <button
                className="secondary-button"
                onClick={pauseSimulation}
                disabled={!isRunning || isBusy}
              >
                Pause
              </button>
            )}
            <button
              className="secondary-button"
              onClick={runStep}
              disabled={!hasFire || isRunning || isBusy || summary?.paused}
            >
              Advance 10 min
            </button>
            <button
              className="secondary-button"
              onClick={resetSimulation}
              disabled={isBusy || apiStatus !== 'Connected'}
            >
              Reset
            </button>
          </div>
          <label className="speed-control">
            <span>Simulation speed <b>{simulationSpeed}×</b></span>
            <input
              type="range"
              min="1"
              max="3"
              step="1"
              value={simulationSpeed}
              onChange={(event) =>
                setSimulationSpeed(Number(event.target.value))
              }
            />
          </label>

          <div className="divider" />

          <div className="section-heading">
            <span>MODEL OUTPUTS · ESTIMATES</span>
          </div>
          <div className="metrics">
            <div>
              <span>Currently burning</span>
              <strong>{summary?.burning_area_km2 ?? '—'} km²</strong>
            </div>
            <div>
              <span>Cumulative affected</span>
              <strong>{summary?.cumulative_affected_area_km2 ?? '—'} km²</strong>
            </div>
          </div>
          <p className="model-warning">
            Prototype grid heuristics only. Not a validated forecast or response
            recommendation.
          </p>

          <div className="divider" />
          <div className="section-heading">
            <span>DATA REGISTRY</span>
          </div>
          <div className="dataset-list">
            {datasets.map((dataset) => (
              <div className="dataset-item" key={dataset.name}>
                <strong>{dataset.name}</strong>
                <small>
                  {dataset.loaded ? 'Loaded' : dataset.access}
                </small>
              </div>
            ))}
          </div>

          {(apiError || actionError) && (
            <div className="error-message" role="alert">
              {actionError || `Backend connection: ${apiError}`}
            </div>
          )}

          <div className="sidebar-footer">
            <span>FIRELINE</span>
            <span>PROTOTYPE · NOT OPERATIONAL</span>
          </div>
        </aside>

        <section className="map-section">
          <div className="map-toolbar">
            <div>
              <span className="map-eyebrow">GEOSPATIAL VIEW</span>
              <h2>Forest Monitoring Map</h2>
            </div>
            <span className="map-status">{mapStatus}</span>
          </div>

          <div className="map-container" ref={mapContainer}>
            {mapError && (
              <div className="map-fallback" role="status">
                <strong>Map fallback</strong>
                <span>{mapError}</span>
              </div>
            )}
          </div>

          <div className="map-footer">
            <span>Bandipur Tiger Reserve · Karnataka</span>
            <span>Satellite imagery · Terrain DEM · Not live video</span>
          </div>
        </section>
      </section>
    </main>
  )
}

export default App
