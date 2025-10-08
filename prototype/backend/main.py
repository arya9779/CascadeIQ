import sys
import sys
import os
import joblib
import pandas as pd
import numpy as np
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

# The Dockerfile sets the WORKDIR to /app/prototype, so we can import directly
from model_def import LSTMRegressor

# --- 1. App and Model Loading ---

# Initialize FastAPI app
app = FastAPI(title="Project Cost and Timeline Prediction API")

# Add CORS middleware to allow frontend to communicate with backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)


# Load models and preprocessor using relative paths from the WORKDIR
try:
    preprocessor = joblib.load("models/preprocessor.pkl")
    duration_model = joblib.load("models/model_duration.pkl")
    cost_model = joblib.load("models/model_cost.pkl")
    print("Models and preprocessor loaded successfully.")
except FileNotFoundError as e:
    print(f"Error loading models: {e}")
    print(f"Ensure models are in the 'models' directory relative to the WORKDIR.")
    sys.exit(1)


# --- 2. Pydantic Model for Input Validation ---

class ProjectFeatures(BaseModel):
    project_type: str  # e.g., "substation"
    terrain_factor: float
    material_cost: float
    labour_cost: float
    regulatory_delay_days: int
    weather_severity_index: float
    vendor_score: float
    historical_delay_days: int
    manpower_index: float

    class Config:
        schema_extra = {
            "example": {
                "project_type": "substation",
                "terrain_factor": 0.6,
                "material_cost": 1000000,
                "labour_cost": 500000,
                "regulatory_delay_days": 30,
                "weather_severity_index": 0.4,
                "vendor_score": 0.8,
                "historical_delay_days": 20,
                "manpower_index": 0.7
            }
        }

# --- 3. API Endpoints ---

@app.get("/health")
def health_check():
    """
    Health check endpoint to ensure the service is running.
    """
    return {"status": "ok"}

@app.post("/predict")
def predict(features: ProjectFeatures):
    """
    Predicts project duration and cost based on input features.
    """
    # Convert input data to a pandas DataFrame
    input_df = pd.DataFrame([features.dict()])

    # Preprocess the input data using the loaded preprocessor
    processed_features = preprocessor.transform(input_df)

    # --- Duration Prediction (PyTorch LSTM) ---
    # Convert to dense array if it's sparse, then to tensor
    if hasattr(processed_features, "toarray"):
        processed_features_dense = processed_features.toarray()
    else:
        processed_features_dense = processed_features

    features_tensor = torch.tensor(processed_features_dense, dtype=torch.float32)

    # Set model to evaluation mode and predict
    duration_model.eval()
    with torch.no_grad():
        predicted_duration_tensor = duration_model(features_tensor)
        predicted_duration = predicted_duration_tensor.numpy().flatten()[0]

    # --- Cost Prediction (Scikit-learn Gradient Boosting) ---
    predicted_cost = cost_model.predict(processed_features)[0]

    return {
        "predicted_duration": round(float(predicted_duration), 2),
        "predicted_cost": round(float(predicted_cost), 2)
    }

# --- To run the app from the project root: ---
# uvicorn backend.main:app --reload --app-dir prototype
# This ensures the relative paths for models work correctly.