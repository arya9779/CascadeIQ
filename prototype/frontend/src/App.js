import React, { useState, useEffect } from 'react';
import axios from 'axios';
import Plot from 'react-plotly.js';
import './App.css';

// --- Default initial state for the form ---
const initialFormData = {
  project_type: 'substation',
  terrain_factor: 0.5,
  material_cost: 1200000,
  labour_cost: 600000,
  regulatory_delay_days: 25,
  weather_severity_index: 0.5,
  vendor_score: 0.85,
  historical_delay_days: 15,
  manpower_index: 0.75,
};

function App() {
  // --- State Management ---
  const [formData, setFormData] = useState(initialFormData);
  const [prediction, setPrediction] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [chartData, setChartData] = useState([]);

  // --- Handle form input changes ---
  const handleChange = (e) => {
    const { name, value, type } = e.target;
    setFormData({
      ...formData,
      // Convert to number if the input type is number
      [name]: type === 'number' ? parseFloat(value) : value,
    });
  };

  // --- Handle form submission ---
  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError('');
    setPrediction(null);

    try {
      const response = await axios.post('http://localhost:8000/predict', formData);
      setPrediction(response.data);
    } catch (err) {
      setError('Failed to get prediction. Please ensure the backend is running.');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  // --- Generate data for the Plotly chart ---
  // This simulates how vendor score might affect project delays.
  useEffect(() => {
    const generateChartData = () => {
      const vendorScores = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
      // Simulated delays - higher score leads to lower delays
      const simulatedDelays = [80, 65, 50, 35, 25, 15];
      setChartData({
        x: vendorScores,
        y: simulatedDelays,
        type: 'scatter',
        mode: 'lines+markers',
        marker: { color: '#3f51b5' },
        name: 'Trend',
      });
    };
    generateChartData();
  }, []);

  return (
    <div className="App">
      <header className="header">
        <h1>POWERGRID Project Predictor</h1>
        <p>Predicting Project Costs and Timelines for SIH 2025</p>
      </header>

      <div className="main-content">
        {/* --- Input Form Section --- */}
        <div className="form-section">
          <h2>Project Input Features</h2>
          <form onSubmit={handleSubmit} className="form-grid">
            {/* Project Type */}
            <div className="form-group">
              <label>Project Type</label>
              <select name="project_type" value={formData.project_type} onChange={handleChange}>
                <option value="substation">Substation</option>
                <option value="overhead_line">Overhead Line</option>
                <option value="underground_cable">Underground Cable</option>
              </select>
            </div>
            {/* Terrain Factor */}
            <div className="form-group">
              <label>Terrain Factor (0.1-1.0)</label>
              <input type="number" name="terrain_factor" value={formData.terrain_factor} onChange={handleChange} step="0.05" min="0.1" max="1.0" />
            </div>
            {/* Material Cost */}
            <div className="form-group">
              <label>Material Cost ($)</label>
              <input type="number" name="material_cost" value={formData.material_cost} onChange={handleChange} step="50000" />
            </div>
            {/* Labour Cost */}
            <div className="form-group">
              <label>Labour Cost ($)</label>
              <input type="number" name="labour_cost" value={formData.labour_cost} onChange={handleChange} step="50000" />
            </div>
            {/* Regulatory Delay */}
            <div className="form-group">
              <label>Regulatory Delay (days)</label>
              <input type="number" name="regulatory_delay_days" value={formData.regulatory_delay_days} onChange={handleChange} />
            </div>
            {/* Weather Index */}
            <div className="form-group">
              <label>Weather Severity (0-1)</label>
              <input type="number" name="weather_severity_index" value={formData.weather_severity_index} onChange={handleChange} step="0.1" min="0" max="1" />
            </div>
            {/* Vendor Score */}
            <div className="form-group">
              <label>Vendor Score (0-1)</label>
              <input type="number" name="vendor_score" value={formData.vendor_score} onChange={handleChange} step="0.05" min="0" max="1" />
            </div>
            {/* Historical Delay */}
            <div className="form-group">
              <label>Historical Delay (days)</label>
              <input type="number" name="historical_delay_days" value={formData.historical_delay_days} onChange={handleChange} />
            </div>
            {/* Manpower Index */}
            <div className="form-group">
              <label>Manpower Index (0-1)</label>
              <input type="number" name="manpower_index" value={formData.manpower_index} onChange={handleChange} step="0.05" min="0" max="1" />
            </div>

            <button type="submit" className="predict-button" disabled={loading}>
              {loading ? 'Predicting...' : 'Predict'}
            </button>
          </form>
        </div>

        {/* --- Results and Chart Section --- */}
        <div className="output-section">
          <div className="results-display">
            <h2>Prediction Results</h2>
            {loading && <p>Loading...</p>}
            {error && <p className="error-message">{error}</p>}
            {prediction && (
              <div className="prediction">
                <div className="prediction-item">
                  Predicted Duration: <span>{prediction.predicted_duration}</span> days
                </div>
                <div className="prediction-item">
                  Predicted Cost: <span>${prediction.predicted_cost.toLocaleString()}</span>
                </div>
              </div>
            )}
          </div>
          <div className="chart-container">
            <Plot
              data={[chartData]}
              layout={{
                title: 'Vendor Score vs. Predicted Delay Trend',
                xaxis: { title: 'Vendor Score' },
                yaxis: { title: 'Simulated Delay (Days)' },
                autosize: true,
              }}
              useResizeHandler={true}
              style={{ width: '100%', height: '100%' }}
            />
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;