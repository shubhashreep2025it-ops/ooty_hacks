import { useEffect, useMemo, useState } from 'react'
import type { Dispatch, ReactNode, SetStateAction } from 'react'
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BarChart3,
  CheckCircle2,
  Flame,
  Gauge,
  Layers3,
  Menu,
  Radio,
  Satellite,
  ShieldCheck,
  TreePine,
  X,
  XCircle,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

type Section = 'overview' | 'satellite' | 'sensor' | 'unified' | 'analytics' | 'about'
type SourceResult = { prediction: string; confidence: number } | null
type DetectionResult = {
  satellite: SourceResult
  sensor: SourceResult
  fusion: {
    status: string
    message?: string
    satellite_detected_fire?: boolean
    sensor_detected_fire?: boolean
  }
}
type Field = { key: string; label: string; unit?: string; defaultValue: number | string }
type Values = Record<string, number | string>

const satelliteFields: Field[] = [
  { key: 'satellite', label: 'Satellite', defaultValue: 'Suomi-NPP' },
  { key: 'instrument', label: 'Instrument', defaultValue: 'VIIRS' },
  { key: 'brightness_temperature_k', label: 'Brightness temperature', unit: 'K', defaultValue: 349.58 },
  { key: 'brightness_ti4_k', label: 'TI4 brightness', unit: 'K', defaultValue: 372.4 },
  { key: 'brightness_ti5_k', label: 'TI5 brightness', unit: 'K', defaultValue: 308.41 },
  { key: 'confidence', label: 'Data confidence', defaultValue: 'high' },
  { key: 'daynight', label: 'Day / night', defaultValue: 'D' },
  { key: 'cloud_fraction', label: 'Cloud fraction', unit: '%', defaultValue: 0.155 },
  { key: 'view_zenith_angle_deg', label: 'View zenith angle', unit: 'deg', defaultValue: 50.28 },
  { key: 'land_cover', label: 'Land cover', defaultValue: 'Forest' },
  { key: 'vegetation_density', label: 'Vegetation density', defaultValue: 0.568 },
  { key: 'temperature_c', label: 'Surface temperature', unit: 'C', defaultValue: 34.32 },
  { key: 'relative_humidity_pct', label: 'Relative humidity', unit: '%', defaultValue: 63.64 },
  { key: 'hotspot_persistence', label: 'Hotspot persistence', defaultValue: 0 },
  { key: 'observation_month', label: 'Observation month', defaultValue: 3 },
  { key: 'observation_hour_utc', label: 'Observation hour', unit: 'UTC', defaultValue: 7 },
]

const sensorFields: Field[] = [
  { key: 'ambient_temperature_c', label: 'Ambient temperature', unit: 'C', defaultValue: 39.05 },
  { key: 'ground_temperature_c', label: 'Ground temperature', unit: 'C', defaultValue: 42.85 },
  { key: 'temperature_change_rate_c_per_hour', label: 'Temperature change', unit: 'C/h', defaultValue: 9.25 },
  { key: 'relative_humidity_percent', label: 'Relative humidity', unit: '%', defaultValue: 62.53 },
  { key: 'humidity_change_rate_percent_per_hour', label: 'Humidity change', unit: '%/h', defaultValue: 0.98 },
  { key: 'dew_point_c', label: 'Dew point', unit: 'C', defaultValue: 30.58 },
  { key: 'wind_speed_kmh', label: 'Wind speed', unit: 'km/h', defaultValue: 13.27 },
  { key: 'wind_direction_degrees', label: 'Wind direction', unit: 'deg', defaultValue: 345 },
  { key: 'wind_gust_speed_kmh', label: 'Wind gust', unit: 'km/h', defaultValue: 17.84 },
  { key: 'rainfall_mm', label: 'Rainfall', unit: 'mm', defaultValue: 0 },
  { key: 'rainfall_last_24h_mm', label: 'Rainfall, 24h', unit: 'mm', defaultValue: 0 },
  { key: 'atmospheric_pressure_hpa', label: 'Atmospheric pressure', unit: 'hPa', defaultValue: 896.26 },
  { key: 'solar_radiation_w_m2', label: 'Solar radiation', unit: 'W/m2', defaultValue: 769.5 },
  { key: 'smoke_concentration_ppm', label: 'Smoke concentration', unit: 'ppm', defaultValue: 78.77 },
  { key: 'pm25_ug_m3', label: 'PM2.5', unit: 'ug/m3', defaultValue: 252.92 },
  { key: 'pm10_ug_m3', label: 'PM10', unit: 'ug/m3', defaultValue: 334.2 },
  { key: 'carbon_monoxide_ppm', label: 'Carbon monoxide', unit: 'ppm', defaultValue: 12.68 },
  { key: 'carbon_dioxide_ppm', label: 'Carbon dioxide', unit: 'ppm', defaultValue: 690 },
  { key: 'vegetation_density_percent', label: 'Vegetation density', unit: '%', defaultValue: 85.93 },
  { key: 'ndvi', label: 'NDVI', defaultValue: 0.569 },
  { key: 'vegetation_moisture_percent', label: 'Vegetation moisture', unit: '%', defaultValue: 13.8 },
  { key: 'soil_moisture_percent', label: 'Soil moisture', unit: '%', defaultValue: 19.67 },
  { key: 'fuel_moisture_percent', label: 'Fuel moisture', unit: '%', defaultValue: 7.13 },
  { key: 'vegetation_dryness_index', label: 'Vegetation dryness', unit: 'index', defaultValue: 75.17 },
  { key: 'forest_density_percent', label: 'Forest density', unit: '%', defaultValue: 77.23 },
]

function initialValues(fields: Field[]): Values {
  return Object.fromEntries(fields.map((field) => [field.key, field.defaultValue]))
}

function formatStatus(status: string) {
  return status.replaceAll('_', ' ').replace(/\b\w/g, (letter) => letter.toUpperCase())
}

function App() {
  const [section, setSection] = useState<Section>('overview')
  const [mobileNavOpen, setMobileNavOpen] = useState(false)
  const [satelliteValues, setSatelliteValues] = useState(initialValues(satelliteFields))
  const [sensorValues, setSensorValues] = useState(initialValues(sensorFields))
  const [satelliteEnabled, setSatelliteEnabled] = useState(true)
  const [sensorEnabled, setSensorEnabled] = useState(true)
  const [loading, setLoading] = useState(false)
  const [apiOnline, setApiOnline] = useState<boolean | null>(null)
  const [error, setError] = useState('')
  const [result, setResult] = useState<DetectionResult | null>(null)
  const [history, setHistory] = useState<DetectionResult[]>([])

  useEffect(() => {
    fetch('/api/')
      .then((response) => setApiOnline(response.ok))
      .catch(() => setApiOnline(false))
  }, [])

  const chartData = useMemo(
    () => history.slice(-8).map((item, index) => ({
      run: `R${index + 1}`,
      Satellite: item.satellite ? Math.round(item.satellite.confidence * 100) : 0,
      Sensor: item.sensor ? Math.round(item.sensor.confidence * 100) : 0,
    })),
    [history],
  )

  function navigate(next: Section) {
    setSection(next)
    setMobileNavOpen(false)
  }

  function runDetection() {
    setLoading(true)
    setError('')
    fetch('/api/detect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        satellite: satelliteEnabled ? satelliteValues : null,
        sensor: sensorEnabled ? sensorValues : null,
      }),
    })
      .then(async (response) => {
        const data = await response.json()
        if (!response.ok) throw new Error(data.detail ?? 'Detection request failed')
        setResult(data)
        setHistory((current) => [...current, data])
      })
      .catch((caught: unknown) => {
        setError(caught instanceof Error ? caught.message : 'Unable to reach the detection API')
      })
      .finally(() => setLoading(false))
  }

  function updateField(
    setter: Dispatch<SetStateAction<Values>>,
    key: string,
    value: string,
  ) {
    const numeric = Number(value)
    setter((current) => ({
      ...current,
      [key]: value !== '' && Number.isFinite(numeric) ? numeric : value,
    }))
  }

  const navItems: { id: Section; label: string; icon: typeof Activity }[] = [
    { id: 'overview', label: 'Overview', icon: Activity },
    { id: 'satellite', label: 'Satellite', icon: Satellite },
    { id: 'sensor', label: 'Sensors', icon: Radio },
    { id: 'unified', label: 'Unified assessment', icon: Layers3 },
    { id: 'analytics', label: 'Analytics', icon: BarChart3 },
    { id: 'about', label: 'About Fireline', icon: ShieldCheck },
  ]

  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobileNavOpen ? 'sidebar-open' : ''}`}>
        <button className="brand" onClick={() => navigate('overview')} aria-label="Go to overview">
          <span className="brand-mark"><Flame size={22} /></span>
          <span><strong>FIRELINE</strong><small>Intelligence Grid</small></span>
        </button>
        <nav className="nav-list" aria-label="Primary navigation">
          {navItems.map((item) => {
            const Icon = item.icon
            return (
              <button
                key={item.id}
                className={section === item.id ? 'nav-item active' : 'nav-item'}
                onClick={() => navigate(item.id)}
              >
                <Icon size={18} /><span>{item.label}</span>
              </button>
            )
          })}
        </nav>
        <div className="system-card">
          <div className="system-card-title">
            <span className={`status-dot ${apiOnline ? 'online' : 'offline'}`} />
            <span>Detection API</span>
          </div>
          <strong>{apiOnline === null ? 'Checking...' : apiOnline ? 'Operational' : 'Unavailable'}</strong>
          <small>127.0.0.1:8000</small>
        </div>
      </aside>

      <div className="mobile-header">
        <button className="brand compact" onClick={() => navigate('overview')}>
          <span className="brand-mark"><Flame size={20} /></span><strong>FIRELINE</strong>
        </button>
        <button className="icon-button" onClick={() => setMobileNavOpen((open) => !open)} aria-label="Toggle navigation">
          {mobileNavOpen ? <X size={22} /> : <Menu size={22} />}
        </button>
      </div>

      <main className="main-content">
        {section === 'overview' && (
          <Overview result={result} apiOnline={apiOnline} onNavigate={navigate} />
        )}
        {section === 'satellite' && (
          <SourcePage
            eyebrow="ORBITAL OBSERVATION"
            title="Satellite monitoring"
            icon={<Satellite size={24} />}
            fields={satelliteFields}
            values={satelliteValues}
            enabled={satelliteEnabled}
            onEnabled={setSatelliteEnabled}
            onUpdate={(key, value) => updateField(setSatelliteValues, key, value)}
            result={result?.satellite}
            onRun={() => navigate('unified')}
          />
        )}
        {section === 'sensor' && (
          <SourcePage
            eyebrow="GROUND TELEMETRY"
            title="Environmental sensors"
            icon={<Radio size={24} />}
            fields={sensorFields}
            values={sensorValues}
            enabled={sensorEnabled}
            onEnabled={setSensorEnabled}
            onUpdate={(key, value) => updateField(setSensorValues, key, value)}
            result={result?.sensor}
            onRun={() => navigate('unified')}
          />
        )}
        {section === 'unified' && (
          <UnifiedPage
            result={result}
            loading={loading}
            error={error}
            satelliteEnabled={satelliteEnabled}
            sensorEnabled={sensorEnabled}
            onSatelliteEnabled={setSatelliteEnabled}
            onSensorEnabled={setSensorEnabled}
            onRun={runDetection}
          />
        )}
        {section === 'analytics' && (
          <AnalyticsPage history={history} chartData={chartData} />
        )}
        {section === 'about' && <AboutPage />}
      </main>
    </div>
  )
}

function PageHeader({ eyebrow, title, description }: { eyebrow: string; title: string; description?: string }) {
  return (
    <header className="page-header">
      <div>
        <span className="eyebrow">{eyebrow}</span>
        <h1>{title}</h1>
        {description && <p>{description}</p>}
      </div>
    </header>
  )
}

function Overview({
  result,
  apiOnline,
  onNavigate,
}: {
  result: DetectionResult | null
  apiOnline: boolean | null
  onNavigate: (section: Section) => void
}) {
  return (
    <>
      <section className="hero-panel">
        <div className="hero-grid" />
        <div className="hero-content">
          <span className="eyebrow">FOREST INTELLIGENCE PLATFORM</span>
          <h1>Detect fire risks.<br /><em>Protect ecosystems.</em></h1>
          <p>Unified monitoring intelligence combining orbital thermal observations with environmental sensor evidence.</p>
          <div className="hero-actions">
            <button className="primary-button" onClick={() => onNavigate('unified')}>
              Open detection console <ArrowRight size={17} />
            </button>
            <button className="secondary-button" onClick={() => onNavigate('analytics')}>View analytics</button>
          </div>
        </div>
        <div className="hero-visual" aria-hidden="true">
          <div className="orbital-ring ring-one" />
          <div className="orbital-ring ring-two" />
          <div className="globe-core"><TreePine size={54} /></div>
          <span className="orbit-node node-one" />
          <span className="orbit-node node-two" />
        </div>
      </section>

      <section className="metric-grid">
        <MetricCard icon={<Satellite size={20} />} label="Satellite model" value="200" detail="decision trees · 16 features" tone="green" />
        <MetricCard icon={<Radio size={20} />} label="Sensor model" value="200" detail="decision trees · 25 features" tone="blue" />
        <MetricCard
          icon={<Layers3 size={20} />}
          label="Unified engine"
          value={result ? formatStatus(result.fusion.status) : 'Standby'}
          detail={apiOnline ? 'API operational' : 'API status unavailable'}
          tone="amber"
        />
      </section>

      <section className="overview-grid">
        <div className="panel source-summary">
          <PanelHeading kicker="SOURCE STATUS" title="Detection sources" live />
          <SourceRow icon={<Satellite size={20} />} title="Satellite intelligence" detail="Thermal and orbital anomalies" result={result?.satellite} />
          <SourceRow icon={<Radio size={20} />} title="Environmental sensors" detail="Atmospheric and fuel conditions" result={result?.sensor} />
        </div>
        <div className="panel assessment-summary">
          <PanelHeading kicker="LATEST ASSESSMENT" title="Unified evidence" />
          {result ? <EvidenceSummary result={result} /> : (
            <div className="empty-assessment">
              <ShieldCheck size={38} />
              <strong>No assessment yet</strong>
              <span>Run the unified detector to evaluate both evidence sources.</span>
            </div>
          )}
        </div>
      </section>
    </>
  )
}

function MetricCard({
  icon,
  label,
  value,
  detail,
  tone,
}: {
  icon: ReactNode
  label: string
  value: string
  detail: string
  tone: 'green' | 'blue' | 'amber'
}) {
  return (
    <article className={`metric-card ${tone}`}>
      <div className="metric-icon">{icon}</div>
      <div><span>{label}</span><strong>{value}</strong><small>{detail}</small></div>
    </article>
  )
}

function PanelHeading({ kicker, title, live = false }: { kicker: string; title: string; live?: boolean }) {
  return (
    <div className="panel-heading">
      <div><span className="panel-kicker">{kicker}</span><h2>{title}</h2></div>
      {live && <span className="live-label"><span /> LIVE</span>}
    </div>
  )
}

function SourceRow({
  icon,
  title,
  detail,
  result,
}: {
  icon: ReactNode
  title: string
  detail: string
  result: SourceResult | undefined
}) {
  return (
    <div className="source-row">
      <div className="source-icon">{icon}</div>
      <div><strong>{title}</strong><small>{detail}</small></div>
      {result ? (
        <span className={`result-pill ${result.prediction === 'fire' || result.prediction === '1' ? 'danger' : 'safe'}`}>
          {formatPrediction(result)}
        </span>
      ) : <span className="result-pill neutral">No result</span>}
    </div>
  )
}

function formatPrediction(result: SourceResult) {
  if (!result) return 'No result'
  if (result.prediction === '1') return 'Fire'
  if (result.prediction === '0') return 'No fire'
  return formatStatus(result.prediction)
}

function SourcePage({
  eyebrow,
  title,
  icon,
  fields,
  values,
  enabled,
  onEnabled,
  onUpdate,
  result,
  onRun,
}: {
  eyebrow: string
  title: string
  icon: ReactNode
  fields: Field[]
  values: Values
  enabled: boolean
  onEnabled: (enabled: boolean) => void
  onUpdate: (key: string, value: string) => void
  result: SourceResult | undefined
  onRun: () => void
}) {
  return (
    <>
      <PageHeader eyebrow={eyebrow} title={title} description="Review and submit source observations to the detection engine." />
      <div className="source-toolbar">
        <div className="source-toolbar-title">
          <div className="source-icon">{icon}</div>
          <div><strong>{fields.length} model features</strong><small>Validated by the trained pipeline</small></div>
        </div>
        <label className="toggle">
          <input type="checkbox" checked={enabled} onChange={(event) => onEnabled(event.target.checked)} />
          <span />
          <b>Include source</b>
        </label>
      </div>
      <div className={`source-layout ${!enabled ? 'disabled' : ''}`}>
        <form className="feature-grid" onSubmit={(event) => { event.preventDefault(); onRun() }}>
          {fields.map((field) => (
            <label className="field" key={field.key}>
              <span>{field.label}</span>
              <div className="input-wrap">
                <input
                  type={typeof field.defaultValue === 'number' ? 'number' : 'text'}
                  step="any"
                  value={values[field.key]}
                  disabled={!enabled}
                  onChange={(event) => onUpdate(field.key, event.target.value)}
                />
                {field.unit && <small>{field.unit}</small>}
              </div>
            </label>
          ))}
        </form>
        <aside className="panel prediction-panel">
          <PanelHeading kicker="LATEST PREDICTION" title="Source result" />
          {result ? (
            <>
              <div className={`prediction-mark ${result.prediction === 'fire' || result.prediction === '1' ? 'danger' : 'safe'}`}>
                {result.prediction === 'fire' || result.prediction === '1' ? <Flame size={34} /> : <CheckCircle2 size={34} />}
              </div>
              <strong className="prediction-title">{formatPrediction(result)}</strong>
              <div className="confidence-block">
                <div><span>Model confidence</span><b>{Math.round(result.confidence * 100)}%</b></div>
                <div className="confidence-track"><span style={{ width: `${result.confidence * 100}%` }} /></div>
              </div>
            </>
          ) : (
            <div className="empty-assessment">
              <Gauge size={38} /><strong>Awaiting detection</strong><span>Configure the source and run the unified assessment.</span>
            </div>
          )}
          <button className="primary-button full" disabled={!enabled} onClick={onRun}>Review in unified console <ArrowRight size={17} /></button>
        </aside>
      </div>
    </>
  )
}

function EvidenceSummary({ result }: { result: DetectionResult }) {
  const fire = result.fusion.status.includes('fire_agreement')
  const conflict = result.fusion.status === 'conflicting_evidence'
  const uncertain = result.fusion.status === 'uncertain'
  const tone = conflict ? 'conflict' : uncertain ? 'uncertain' : fire ? 'danger' : 'safe'
  return (
    <div className={`evidence-summary ${tone}`}>
      <div className="evidence-icon">
        {conflict ? <AlertTriangle size={30} /> : uncertain ? <Gauge size={30} /> : fire ? <Flame size={30} /> : <CheckCircle2 size={30} />}
      </div>
      <strong>{formatStatus(result.fusion.status)}</strong>
      <span>{result.fusion.message ?? 'Evidence has been evaluated across available sources.'}</span>
      <div className="evidence-sources">
        <span><b>Satellite</b>{result.fusion.satellite_detected_fire ? 'Fire detected' : result.satellite ? 'No fire signal' : 'Not provided'}</span>
        <span><b>Sensor</b>{result.fusion.sensor_detected_fire ? 'Fire detected' : result.sensor ? 'No fire signal' : 'Not provided'}</span>
      </div>
    </div>
  )
}

function UnifiedPage({
  result,
  loading,
  error,
  satelliteEnabled,
  sensorEnabled,
  onSatelliteEnabled,
  onSensorEnabled,
  onRun,
}: {
  result: DetectionResult | null
  loading: boolean
  error: string
  satelliteEnabled: boolean
  sensorEnabled: boolean
  onSatelliteEnabled: (enabled: boolean) => void
  onSensorEnabled: (enabled: boolean) => void
  onRun: () => void
}) {
  return (
    <>
      <PageHeader eyebrow="EVIDENCE FUSION" title="Unified fire assessment" description="Compare independent model outputs before issuing a final risk assessment." />
      <div className="unified-layout">
        <section className="panel unified-controls">
          <PanelHeading kicker="EVIDENCE SOURCES" title="Available observations" />
          <SourceToggle
            icon={<Satellite size={20} />}
            title="Satellite detection"
            detail="16 orbital and thermal features"
            enabled={satelliteEnabled}
            onEnabled={onSatelliteEnabled}
          />
          <SourceToggle
            icon={<Radio size={20} />}
            title="Sensor detection"
            detail="25 environmental features"
            enabled={sensorEnabled}
            onEnabled={onSensorEnabled}
          />
          <button className="primary-button full run-button" onClick={onRun} disabled={loading || (!satelliteEnabled && !sensorEnabled)}>
            {loading ? <><span className="spinner" /> Running inference</> : <>Run unified detection <ArrowRight size={17} /></>}
          </button>
          {error && <div className="error-message"><XCircle size={18} /><span>{error}</span></div>}
        </section>

        <section className="panel unified-result">
          <PanelHeading kicker="ASSESSMENT OUTPUT" title="Combined evidence" />
          {result ? <EvidenceSummary result={result} /> : (
            <div className="empty-assessment large">
              <Layers3 size={44} />
              <strong>Ready for analysis</strong>
              <span>Select one or both sources, then run detection.</span>
            </div>
          )}
        </section>

        <section className="panel source-results">
          <PanelHeading kicker="MODEL OUTPUTS" title="Independent predictions" />
          <div className="result-card-grid">
            <PredictionCard
              icon={<Satellite size={22} />}
              title="Satellite"
              result={result?.satellite}
            />
            <PredictionCard
              icon={<Radio size={22} />}
              title="Environmental sensor"
              result={result?.sensor}
            />
          </div>
        </section>
      </div>
    </>
  )
}

function SourceToggle({
  icon,
  title,
  detail,
  enabled,
  onEnabled,
}: {
  icon: ReactNode
  title: string
  detail: string
  enabled: boolean
  onEnabled: (enabled: boolean) => void
}) {
  return (
    <div className="source-toggle">
      <div className="source-icon">{icon}</div>
      <div className="source-toggle-copy"><strong>{title}</strong><small>{detail}</small></div>
      <label className="toggle">
        <input type="checkbox" checked={enabled} onChange={(event) => onEnabled(event.target.checked)} />
        <span />
      </label>
    </div>
  )
}

function PredictionCard({ icon, title, result }: { icon: ReactNode; title: string; result: SourceResult | undefined }) {
  return (
    <article className="prediction-card">
      <div className="prediction-card-head"><div className="source-icon">{icon}</div><strong>{title}</strong></div>
      {result ? (
        <>
          <span className={`result-pill ${result.prediction === 'fire' || result.prediction === '1' ? 'danger' : 'safe'}`}>
            {formatPrediction(result)}
          </span>
          <div className="confidence-block">
            <div><span>Confidence</span><b>{Math.round(result.confidence * 100)}%</b></div>
            <div className="confidence-track"><span style={{ width: `${result.confidence * 100}%` }} /></div>
          </div>
        </>
      ) : <span className="result-pill neutral">No result</span>}
    </article>
  )
}

function AnalyticsPage({
  history,
  chartData,
}: {
  history: DetectionResult[]
  chartData: { run: string; Satellite: number; Sensor: number }[]
}) {
  return (
    <>
      <PageHeader eyebrow="MODEL INTELLIGENCE" title="Analytics" description="Track recent confidence signals and model architecture." />
      <section className="metric-grid analytics-metrics">
        <MetricCard icon={<Satellite size={20} />} label="Satellite features" value="16" detail="Random Forest · 200 trees" tone="green" />
        <MetricCard icon={<Radio size={20} />} label="Sensor features" value="25" detail="Random Forest · 200 trees" tone="blue" />
        <MetricCard icon={<Activity size={20} />} label="Detection runs" value={String(history.length)} detail="Current browser session" tone="amber" />
      </section>
      <section className="panel chart-panel">
        <PanelHeading kicker="RECENT RESULTS" title="Source confidence" />
        {chartData.length ? (
          <div className="chart-wrap">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 18, right: 12, left: -18, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(177,192,168,.10)" />
                <XAxis dataKey="run" stroke="#7f9180" tickLine={false} axisLine={false} />
                <YAxis domain={[0, 100]} stroke="#7f9180" tickLine={false} axisLine={false} />
                <Tooltip
                  cursor={{ fill: 'rgba(255,255,255,.03)' }}
                  contentStyle={{ background: '#172119', border: '1px solid #304134', borderRadius: 10 }}
                />
                <Bar dataKey="Satellite" fill="#62a36f" radius={[5, 5, 0, 0]} />
                <Bar dataKey="Sensor" fill="#cf8a3c" radius={[5, 5, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <div className="empty-assessment large">
            <BarChart3 size={44} /><strong>No run history</strong><span>Detection results will appear here after an API request.</span>
          </div>
        )}
      </section>
    </>
  )
}

function AboutPage() {
  const architecture = [
    { icon: <Satellite size={22} />, title: 'Satellite model', text: 'Random Forest classifier using orbital thermal and environmental observations.' },
    { icon: <Radio size={22} />, title: 'Sensor model', text: 'Random Forest classifier using 25 atmospheric, vegetation, and fuel measurements.' },
    { icon: <Layers3 size={22} />, title: 'Evidence fusion', text: 'Rule-based assessment identifies agreement, conflict, uncertainty, or insufficient data.' },
  ]
  return (
    <>
      <PageHeader eyebrow="SYSTEM OVERVIEW" title="About Fireline" description="An intelligent forest-fire detection and monitoring platform." />
      <section className="about-hero panel">
        <div className="about-mark"><Flame size={38} /></div>
        <div><span className="eyebrow">MISSION</span><h2>Earlier detection. Faster response. Protected forests.</h2><p>Fireline combines independently trained machine-learning models to improve confidence in environmental risk decisions.</p></div>
      </section>
      <section className="architecture-grid">
        {architecture.map((item) => (
          <article className="panel architecture-card" key={item.title}>
            <div className="metric-icon">{item.icon}</div>
            <h3>{item.title}</h3>
            <p>{item.text}</p>
          </article>
        ))}
      </section>
      <section className="panel stack-panel">
        <PanelHeading kicker="TECHNOLOGY" title="Project stack" />
        <div className="stack-list">
          <span><b>Frontend</b> React · TypeScript · Vite</span>
          <span><b>API</b> FastAPI · Pydantic · Uvicorn</span>
          <span><b>ML</b> scikit-learn · Random Forest · Joblib</span>
          <span><b>Data</b> pandas · NumPy</span>
        </div>
      </section>
    </>
  )
}

export default App
