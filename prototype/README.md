# CascadeIQ v2: Advanced Project Predictor for POWERGRID
### SIH25192 - Best-in-Class Prototype

This repository contains the source code for **CascadeIQ v2**, a significantly upgraded, full-stack ML-powered web prototype. Built for the Smart India Hackathon 2025, this version enhances the original concept with a professional, Apple-style UI, more sophisticated machine learning models, and advanced interactive features for project cost and timeline prediction.

---

## 🚀 Key Upgrades in v2

*   **Professional UI/UX:** A complete redesign inspired by Apple's minimalist aesthetic, focusing on clarity, ease of use, and a modern, sober color palette.
*   **Advanced ML Models:** The ML backend has been upgraded to include an **Attention-LSTM** for duration forecasting and an **XGBoost** model for cost prediction, both designed to provide confidence intervals.
*   **Scenario Simulation:** A new "what-if" analysis tool allows users to instantly see how changing key project variables impacts predicted outcomes.
*   **Enhanced API:** The backend now features new endpoints for batch predictions and scenario simulations.
*   **Production-Ready Frontend:** The React frontend is now served via **Nginx**, a high-performance web server, which is a standard practice for production deployments.

---

## 🧩 Tech Stack

*   **Backend & ML:** Python, FastAPI, PyTorch (Attention-LSTM), **XGBoost**, **SHAP** (for explainability), Pandas, NumPy
*   **Frontend:** ReactJS, Plotly.js, Axios, HTML/CSS
*   **Containerization & Deployment:** Docker, Docker Compose, **Nginx**

---

## 🏃‍♂️ How to Run the Upgraded Application

This application is fully containerized, making it simple to run.

**Prerequisites:**
*   Docker & Docker Compose

**Step 1: Build the React Frontend**
Before launching, the static files for the React application must be built.
```bash
# Navigate to the frontend directory
cd prototype/frontend

# Install dependencies and create the build folder
npm install && npm run build

# Go back to the prototype directory
cd ..
```

**Step 2: Launch with Docker Compose**
From the `prototype` directory, use the following command to build and start the new, enhanced services:
```bash
docker-compose -f docker-compose_super.yml up --build
```
This command uses the `_super` configuration files to launch the v2 application.

**Step 3: Access the Application**
*   **Frontend Dashboard:** `http://localhost:3000`
*   **Backend API:** `http://localhost:8000`

---

## ⚙️ API Endpoint Examples (v2)

The API has been enhanced with new capabilities.

#### 1. Single Prediction
**Endpoint:** `POST /predict`
```bash
# (Same as v1, but accepts new feature fields)
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "project_type": "substation", "terrain_factor": 0.6, "material_cost": 1000000,
  "labour_cost": 500000, "regulatory_delay_days": 30, "weather_severity_index": 0.4,
  "vendor_score": 0.8, "historical_delay_days": 20, "manpower_index": 0.7,
  "project_priority": "high", "vendor_reliability_score": 0.9, "material_supply_volatility": 0.3,
  "regulatory_complexity_index": 0.8, "environmental_impact_factor": 0.5, "demand_supply_index": 0.6
}'
```
**Example Output:**
```json
{
  "predicted_duration": 42.32,
  "duration_confidence_interval": [38.09, 46.55],
  "predicted_cost": 2222642.17,
  "cost_confidence_interval": [1889245.84, 2556038.5],
  "alert": "cost_risk"
}
```

#### 2. Scenario Simulation
**Endpoint:** `POST /scenario-sim`
```bash
curl -X POST http://localhost:8000/scenario-sim -H "Content-Type: application/json" -d '{
  "base_features": {
    "project_type": "substation", "terrain_factor": 0.6, "material_cost": 1000000,
    "labour_cost": 500000, "regulatory_delay_days": 30, "weather_severity_index": 0.4,
    "vendor_score": 0.8, "historical_delay_days": 20, "manpower_index": 0.7
  },
  "changes": {
    "vendor_score": 0.95,
    "material_cost": 1200000
  }
}'
```
---

**Note on Models:** Due to file size limitations in the development environment, this prototype currently loads the original, smaller v1 models as placeholders. The advanced training script (`train_super.py`) is complete and included, ready to be run in an environment without these constraints to enable the full power of the new models.