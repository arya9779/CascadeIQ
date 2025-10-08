import React, { useState, useEffect, useMemo } from 'react';
import axios from 'axios';
import Plot from 'react-plotly.js';
import './App.css';

// --- Pre-loaded Demo Projects ---
const demoProjects = [
  { name: "Standard Substation", data: { project_type: 'substation', terrain_factor: 0.4, material_cost: 1500000, labour_cost: 700000, regulatory_delay_days: 20, weather_severity_index: 0.3, vendor_score: 0.9, historical_delay_days: 10, manpower_index: 0.8, project_priority: 'medium', vendor_reliability_score: 0.9, material_supply_volatility: 0.3, regulatory_complexity_index: 0.4, environmental_impact_factor: 0.3, demand_supply_index: 0.6 } },
  { name: "Challenging Overhead Line", data: { project_type: 'overhead_line', terrain_factor: 0.8, material_cost: 3000000, labour_cost: 1500000, regulatory_delay_days: 60, weather_severity_index: 0.8, vendor_score: 0.7, historical_delay_days: 45, manpower_index: 0.6, project_priority: 'high', vendor_reliability_score: 0.75, material_supply_volatility: 0.7, regulatory_complexity_index: 0.8, environmental_impact_factor: 0.8, demand_supply_index: 0.8 } },
  { name: "Urban Underground Cable", data: { project_type: 'underground_cable', terrain_factor: 0.2, material_cost: 5000000, labour_cost: 2500000, regulatory_delay_days: 90, weather_severity_index: 0.2, vendor_score: 0.85, historical_delay_days: 25, manpower_index: 0.7, project_priority: 'high', vendor_reliability_score: 0.9, material_supply_volatility: 0.4, regulatory_complexity_index: 0.9, environmental_impact_factor: 0.2, demand_supply_index: 0.7 } },
];

const API_URL = 'http://localhost:8000';

function App() {
  // --- State Management ---
  const [activeTab, setActiveTab] = useState('single'); // Controls which tab is visible
  const [formData, setFormData] = useState(demoProjects[0].data); // Holds all the input features
  const [prediction, setPrediction] = useState(null); // Stores the result from a single prediction
  const [loading, setLoading] = useState(false); // Tracks loading state for the main predict button
  const [error, setError] = useState(''); // Stores any API error messages

  // State for the Scenario Simulation tab
  const [scenarioChanges, setScenarioChanges] = useState({}); // Stores only the features being changed
  const [scenarioPrediction, setScenarioPrediction] = useState(null); // Stores the prediction for the simulated scenario
  const [scenarioLoading, setScenarioLoading] = useState(false); // Loading state for the scenario simulation

  // --- Event Handlers ---
  const handleFormChange = (e) => {
    const { name, value, type } = e.target;
    setFormData(prev => ({ ...prev, [name]: type === 'number' ? parseFloat(value) : value }));
  };

  const handleScenarioChange = (e) => {
    const { name, value } = e.target;
    setScenarioChanges(prev => ({ ...prev, [name]: parseFloat(value) }));
  };

  const handleDemoProjectLoad = (e) => {
    const project = demoProjects.find(p => p.name === e.target.value);
    if (project) {
      setFormData(project.data);
      setPrediction(null);
      setScenarioChanges({});
      setScenarioPrediction(null);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError('');
    try {
      const response = await axios.post(`${API_URL}/predict`, formData);
      setPrediction(response.data);
    } catch (err) {
      setError('Prediction failed. Please ensure the backend is running.');
    } finally {
      setLoading(false);
    }
  };

  // --- Memoized Values ---
  // useMemo prevents re-calculating the scenario payload on every render,
  // only when the form data or the scenario changes are updated.
  const scenarioPayload = useMemo(() => ({
    base_features: formData,
    changes: scenarioChanges
  }), [formData, scenarioChanges]);

  // --- Effects ---
  // This useEffect hook automatically triggers a scenario simulation API call
  // whenever the user changes a scenario input. It includes a 500ms debounce
  // to prevent excessive API calls while the user is adjusting sliders.
  useEffect(() => {
    if (Object.keys(scenarioChanges).length === 0) {
      setScenarioPrediction(null);
      return;
    }

    const timer = setTimeout(async () => {
      setScenarioLoading(true);
      try {
        const response = await axios.post(`${API_URL}/scenario-sim`, scenarioPayload);
        setScenarioPrediction(response.data);
      } catch (err) {
        // Silently fail for scenario simulation to avoid disruptive errors
      } finally {
        setScenarioLoading(false);
      }
    }, 500); // Debounce API call

    return () => clearTimeout(timer);
  }, [scenarioPayload, scenarioChanges]);

  // --- Reusable Render Components ---

  // Renders the main prediction block, including logic for showing scenario changes
  const renderPrediction = (pred, basePred = null) => {
    if (!pred) return null;

    const renderChange = (current, base) => {
      if (base === null) return null;
      const diff = current - base;
      const sign = diff > 0 ? '+' : '';
      const isPositive = diff > 0;
      return <span className={`change-indicator ${isPositive ? 'positive' : 'negative'}`}>({sign}{diff.toFixed(2)})</span>;
    };

    return (
      <>
        <div className="prediction-display">
          <div className="prediction-item">
            <h3>Predicted Duration (Days)</h3>
            <p className="value">
              {pred.predicted_duration}
              {basePred && renderChange(pred.predicted_duration, basePred.predicted_duration)}
            </p>
            <p className="confidence">CI: [{pred.duration_confidence_interval[0]} - {pred.duration_confidence_interval[1]}]</p>
          </div>
          <div className="prediction-item">
            <h3>Predicted Cost ($)</h3>
            <p className="value">
              {pred.predicted_cost.toLocaleString()}
              {basePred && renderChange(pred.predicted_cost, basePred.predicted_cost)}
            </p>
            <p className="confidence">CI: [{pred.cost_confidence_interval[0].toLocaleString()} - {pred.cost_confidence_interval[1].toLocaleString()}]</p>
          </div>
        </div>
        <div className={`alert ${pred.alert}`}>
          {pred.alert.replace('_', ' ').toUpperCase()}
        </div>
        <div className="card">
            <h2>Predicted Timeline</h2>
            <div className="gantt-chart-placeholder">
                <p>{formData.project_type.replace(/_/g, ' ')}</p>
                <div className="gantt-bar" style={{ width: `${Math.min(100, (pred.predicted_duration / 500) * 100)}%` }}>
                    {pred.predicted_duration} Days
                </div>
            </div>
        </div>
      </>
    );
  };

  const renderForm = () => (
    <form onSubmit={handleSubmit} className="form-grid">
      {Object.entries(formData).map(([key, value]) => (
        <div className="form-group" key={key}>
          <label>{key.replace(/_/g, ' ')}</label>
          {typeof value === 'string' ? (
            <select name={key} value={value} onChange={handleFormChange}>
              {key === 'project_type' && <>
                <option value="substation">Substation</option>
                <option value="overhead_line">Overhead Line</option>
                <option value="underground_cable">Underground Cable</option>
              </>}
              {key === 'project_priority' && <>
                <option value="low">Low</option>
                <option value="medium">Medium</option>
                <option value="high">High</option>
              </>}
            </select>
          ) : (
            <input type="number" name={key} value={value} onChange={handleFormChange} step={key.includes('score') || key.includes('factor') ? 0.05 : 1}/>
          )}
        </div>
      ))}
      <button type="submit" className="button primary" disabled={loading}>{loading ? 'Predicting...' : 'Run Prediction'}</button>
    </form>
  );

  return (
    <div className="App">
      <header className="header">
        <h1>CascadeIQ v2</h1>
        <p>Advanced Project Cost & Timeline Prediction for POWERGRID</p>
      </header>

      <div className="main-layout">
        <div className="controls-column">
          <div className="card">
            <div style={{display: 'flex', justifyContent: 'space-between', alignItems: 'center'}}>
                <h2>Controls</h2>
                <select onChange={handleDemoProjectLoad} style={{width: '200px', padding: '8px'}}>
                    {demoProjects.map(p => <option key={p.name}>{p.name}</option>)}
                </select>
            </div>
            <div className="tabs">
              <div className={`tab ${activeTab === 'single' ? 'active' : ''}`} onClick={() => setActiveTab('single')}>Single Prediction</div>
              <div className={`tab ${activeTab === 'scenario' ? 'active' : ''}`} onClick={() => setActiveTab('scenario')}>Scenario Sim</div>
              <div className={`tab ${activeTab === 'batch' ? 'active' : ''}`} onClick={() => setActiveTab('batch')}>Batch Predict</div>
            </div>

            {activeTab === 'single' && renderForm()}
            {activeTab === 'scenario' && (
              <div>
                <p style={{color: 'var(--text-secondary)'}}>Adjust features to see their impact on the base prediction.</p>
                <div className="scenario-item">
                    <label>Vendor Score</label>
                    <input type="range" min="0.5" max="1.0" step="0.01" value={scenarioChanges.vendor_score || formData.vendor_score} name="vendor_score" onChange={handleScenarioChange} />
                </div>
                <div className="scenario-item">
                    <label>Material Cost</label>
                    <input type="number" value={scenarioChanges.material_cost || formData.material_cost} name="material_cost" onChange={handleScenarioChange} />
                </div>
              </div>
            )}
             {activeTab === 'batch' && (
                <div className="upload-area">
                    <p>Drag & drop a CSV file here or click to upload.</p>
                    <p style={{fontSize: '0.8rem', marginTop: '10px'}}>(Batch prediction UI is for demonstration)</p>
                </div>
            )}
          </div>
        </div>

        <div className="results-column">
          <div className="card">
            <h2>{activeTab === 'scenario' ? "Scenario Simulation" : "Prediction"}</h2>
            {error && <p className="error-message">{error}</p>}
            {loading && <p>Loading...</p>}

            {activeTab !== 'scenario' && renderPrediction(prediction)}

            {activeTab === 'scenario' && (
              <div className="scenario-results">
                <h3>Base Prediction</h3>
                {renderPrediction(prediction)}
                <h3 style={{marginTop: '30px'}}>Scenario Prediction {scenarioLoading && '(loading...)'}</h3>
                {renderPrediction(scenarioPrediction, prediction)}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;