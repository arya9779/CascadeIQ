# SIH 2025: Predicting Project Costs and Timelines for POWERGRID

This repository contains the source code for a full-stack ML-powered web prototype developed for the Smart India Hackathon 2025, problem statement **SIH25192**. The application predicts the total cost and duration of power infrastructure projects based on various input factors.

---

## 🎯 Problem Statement Summary

The objective is to create a predictive tool for POWERGRID to forecast project costs and timelines. By analyzing key factors such as project type, terrain, labor availability, weather conditions, and vendor performance, the tool aims to provide accurate estimates, helping in better planning, resource allocation, and risk management for future projects.

---

## 🧩 Tech Stack

This prototype is built using a modern, end-to-end tech stack:

*   **Backend & ML:** Python, FastAPI, PyTorch (for LSTM model), Scikit-learn (for Gradient Boosting model), Pandas, NumPy
*   **Frontend:** ReactJS, Plotly.js (for data visualization), Axios
*   **Containerization:** Docker, Docker Compose

---

## 🚀 How to Run the Application

There are two ways to run this prototype: using Docker (recommended) or running the services manually.

### 1. Using Docker (Recommended)

This is the simplest way to get the entire application running.

**Prerequisites:**
*   Docker
*   Docker Compose

**Steps:**
1.  Navigate to the `prototype` directory.
2.  Run the following command to build and start the services:
    ```bash
    docker-compose up --build
    ```
3.  Once the services are up:
    *   The **React Frontend** will be available at `http://localhost:3000`.
    *   The **FastAPI Backend** will be available at `http://localhost:8000`.

### 2. Running Manually

If you prefer to run the backend and frontend services separately without Docker.

**Prerequisites:**
*   Python 3.9+ and Pip
*   Node.js and npm

**A. Run the Backend (FastAPI):**
1.  Navigate to the `prototype` directory.
2.  Install Python dependencies:
    ```bash
    pip install -r backend/requirements.txt
    ```
3.  Start the Uvicorn server:
    ```bash
    uvicorn backend.main:app --host 0.0.0.0 --port 8000
    ```
    The backend API will be running on `http://localhost:8000`.

**B. Run the Frontend (React):**
1.  In a new terminal, navigate to the frontend directory:
    ```bash
    cd prototype/frontend
    ```
2.  Install Node.js dependencies:
    ```bash
    npm install
    ```
3.  Start the React development server:
    ```bash
    npm start
    ```
    The frontend application will open automatically in your browser at `http://localhost:3000`.

---

## ⚙️ API Endpoint Example

You can test the backend's prediction endpoint directly using `curl` or any API client.

**Endpoint:** `POST /predict`

**Example `curl` command:**
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "project_type": "substation",
  "terrain_factor": 0.6,
  "material_cost": 1000000,
  "labour_cost": 500000,
  "regulatory_delay_days": 30,
  "weather_severity_index": 0.4,
  "vendor_score": 0.8,
  "historical_delay_days": 20,
  "manpower_index": 0.7
}'
```

**Example JSON Output:**
```json
{
  "predicted_duration": 42.32,
  "predicted_cost": 2222642.17
}
```
*(Note: The exact values may vary slightly due to model retraining or randomness in data generation.)*