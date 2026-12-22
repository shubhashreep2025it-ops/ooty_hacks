
import { useEffect, useState } from "react";

import {
  Flame,
  Trees,
  LayoutDashboard,
  Map,
  Activity,
  CloudSun,
  Shield,
  Settings,
  Bell,
  Wind,
  Thermometer,
  Droplets,
  ArrowUpRight,
  Play,
  Pause,
  RotateCcw,
  Radio,
} from "lucide-react";

import "./App.css";

function App() {
  const [simulation, setSimulation] = useState(null);
  const [isRunning, setIsRunning] = useState(false);
  const [apiStatus, setApiStatus] = useState("Connecting...");

  // Load initial simulation data
  useEffect(() => {
    fetch("http://127.0.0.1:8000/simulation")
      .then((response) => {
        if (!response.ok) throw new Error("API error");
        return response.json();
      })
      .then((data) => {
        setSimulation(data);
        setApiStatus("Connected");
      })
      .catch(() => {
        setApiStatus("Backend offline");
      });
  }, []);

  // Run simulation
  useEffect(() => {
    if (!isRunning) return;

    const timer = setInterval(async () => {
      try {
        const response = await fetch(
          "http://127.0.0.1:8000/simulation/step",
          { method: "POST" }
        );

        if (!response.ok) throw new Error("Simulation error");

        const data = await response.json();
        setSimulation(data);

        if (data.active_fires === 0) {
          setIsRunning(false);
        }
      } catch {
        setIsRunning(false);
        setApiStatus("Connection error");
      }
    }, 1000);

    return () => clearInterval(timer);
  }, [isRunning]);

  // Reset simulation
  async function resetSimulation() {
    setIsRunning(false);

    try {
      const response = await fetch(
        "http://127.0.0.1:8000/simulation/reset",
        { method: "POST" }
      );

      if (!response.ok) throw new Error("Reset error");

      const data = await response.json();
      setSimulation(data);
      setApiStatus("Connected");
    } catch {
      setApiStatus("Connection error");
    }
  }

  return (
    <div className="dashboard">

      {/* SIDEBAR */}
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <Trees size={25} />
          </div>
          <div>
            <h2>NILGIRIS</h2>
            <span>FOREST INTELLIGENCE</span>
          </div>
        </div>

        <p className="menu-label">MAIN MENU</p>

        <nav>
          <a className="active"><LayoutDashboard /> Overview</a>
          <a><Map /> Forest Map</a>
          <a><Flame /> Fire Simulation</a>
          <a><Activity /> Risk Analysis</a>
          <a><Shield /> Wildlife Protection</a>
          <a><CloudSun /> Weather Monitor</a>
        </nav>

        <div className="sidebar-bottom">
          <a><Settings /> Settings</a>
          <div className="system-status">
            <span className="status-dot"></span>
            All Systems Operational
          </div>
        </div>
      </aside>

      {/* MAIN CONTENT */}
      <main className="main-content">

        <header className="topbar">
          <div>
            <p className="breadcrumb">FOREST MANAGEMENT / OVERVIEW</p>
            <h1>Command Center</h1>
          </div>

          <div className="top-actions">
            <span className="live-badge">
              <span className="status-dot"></span>
              LIVE MONITORING
            </span>
            <button className="icon-btn"><Bell /></button>
            <div className="profile">NI</div>
          </div>
        </header>

        <section className="welcome">
          <div>
            <p className="eyebrow">TAMIL NADU • INDIA</p>
            <h2>
              Protecting the wild.<br />
              <span>Predicting the fire.</span>
            </h2>
            <p className="welcome-text">
              Intelligent forest monitoring and wildfire simulation
              for the Nilgiris landscape.
            </p>
          </div>
          <div className="welcome-icon"><Trees size={100} /></div>
        </section>

        {/* STAT CARDS */}
        <section className="stats-grid">

          <div className="stat-card">
            <div className="stat-top">
              <span>ACTIVE FIRE ZONES</span>
              <Flame className="orange" />
            </div>
            <h2>{simulation?.active_fires ?? "--"}</h2>
            <p>Current simulation fire cells</p>
          </div>

          <div className="stat-card">
            <div className="stat-top">
              <span>FOREST IMPACT</span>
              <Activity className="yellow" />
            </div>
            <h2>{simulation?.burned_cells ?? "--"}</h2>
            <p>Burned simulation cells</p>
          </div>

          <div className="stat-card">
            <div className="stat-top">
              <span>SIMULATION STEP</span>
              <Thermometer className="orange" />
            </div>
            <h2>{simulation?.step ?? "--"}</h2>
            <p>Current simulation progress</p>
          </div>

          <div className="stat-card">
            <div className="stat-top">
              <span>REMAINING TREES</span>
              <Droplets className="blue" />
            </div>
            <h2>{simulation?.remaining_trees ?? "--"}</h2>
            <p>Trees remaining in simulation</p>
          </div>

        </section>

        {/* MAP AND WEATHER */}
        <section className="content-grid">

          <div className="panel map-panel">
            <div className="panel-heading">
              <div>
                <p className="eyebrow">GEOGRAPHICAL INTELLIGENCE</p>
                <h3>Forest Monitoring Map</h3>
              </div>
              <button className="outline-btn">
                View map <ArrowUpRight size={16} />
              </button>
            </div>

            <div className="map-placeholder">
              <div className="map-overlay">
                <Map size={45} />
                <h3>Nilgiris Forest Region</h3>
                <p>Interactive satellite map will appear here</p>
              </div>
              <span className="map-tag">NILGIRIS • TAMIL NADU</span>
            </div>

            <div className="map-legend">
              <span><i className="legend-dot green"></i> Safe zone</span>
              <span><i className="legend-dot orange-bg"></i> Fire zone</span>
              <span><i className="legend-dot red"></i> High risk</span>
            </div>
          </div>

          <div className="panel weather-panel">
            <div className="panel-heading">
              <div>
                <p className="eyebrow">ENVIRONMENTAL DATA</p>
                <h3>Weather Conditions</h3>
              </div>
              <CloudSun size={23} />
            </div>

            <div className="weather-empty">
              <CloudSun size={48} />
              <h3>Weather intelligence</h3>
              <p>
                Connect weather data to monitor environmental conditions.
              </p>
            </div>

            <div className="weather-item">
              <span><Wind size={17} /> Wind speed</span>
              <strong>-- km/h</strong>
            </div>
            <div className="weather-item">
              <span><Droplets size={17} /> Humidity</span>
              <strong>-- %</strong>
            </div>
            <div className="weather-item">
              <span><Thermometer size={17} /> Temperature</span>
              <strong>-- °C</strong>
            </div>
          </div>

        </section>

        {/* FIRE SIMULATION */}
        <section className="panel simulation-panel">
          <div className="panel-heading">
            <div>
              <p className="eyebrow">PREDICTIVE ENGINE</p>
              <h3>Fire Spread Simulation</h3>
            </div>

            <span className="simulation-status">
              <Radio size={15} /> {apiStatus.toUpperCase()}
            </span>
          </div>

          <div className="simulation-content live-simulation">

            <div className="simulation-info">
              <Flame size={35} className="orange" />

              <h3>Understand how fire moves.</h3>

              <p>
                Observe how fire spreads across the simulated forest grid.
                Start, pause and reset the simulation.
              </p>

              <h2>Step: {simulation?.step ?? 0}</h2>

              <div className="simulation-controls">
                <button
                  className="primary-btn"
                  onClick={() => setIsRunning(true)}
                  disabled={isRunning || !simulation || apiStatus !== "Connected"}
                >
                  <Play size={17} /> Start
                </button>

                <button
                  className="outline-btn"
                  onClick={() => setIsRunning(false)}
                  disabled={!isRunning}
                >
                  <Pause size={17} /> Pause
                </button>

                <button
                  className="outline-btn"
                  onClick={resetSimulation}
                >
                  <RotateCcw size={17} /> Reset
                </button>
              </div>
            </div>

            <div className="forest-visual">

              <div className="forest-grid">
                {simulation?.forest?.map((row, rowIndex) =>
                  row.map((cell, colIndex) => (
                    <div
                      key={`${rowIndex}-${colIndex}`}
                      className={`forest-cell ${
                        cell === 1
                          ? "tree-cell"
                          : cell === 2
                          ? "fire-cell"
                          : "burned-cell"
                      }`}
                      title={
                        cell === 1
                          ? "Tree"
                          : cell === 2
                          ? "Active Fire"
                          : "Burned"
                      }
                    >
                      {cell === 1 ? "🌳" : cell === 2 ? "🔥" : "⬛"}
                    </div>
                  ))
                )}
              </div>

              <div className="forest-stats">
                <span>🔥 {simulation?.active_fires ?? 0} Fires</span>
                <span>⬛ {simulation?.burned_cells ?? 0} Burned</span>
                <span>🌳 {simulation?.remaining_trees ?? 0} Trees</span>
              </div>

            </div>
          </div>
        </section>

        <footer>
          NILGIRIS FOREST INTELLIGENCE SYSTEM
          <span>Built for forest protection 🌿</span>
        </footer>

      </main>
    </div>
  );
}

export default App;
