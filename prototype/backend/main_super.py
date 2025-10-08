import sys
import os
import io
import joblib
import pandas as pd
import numpy as np
import torch
import base64
import matplotlib.pyplot as plt
import shap

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

# --- 1. Path and App Setup ---

# Add project root to path for robust imports
PROTOTYPE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROTOTYPE_DIR not in sys.path:
    sys.path.insert(0, PROTOTYPE_DIR)

from model_def import LSTMRegressor  # Required to unpickle the placeholder model

# Initialize FastAPI app
app = FastAPI(
    title="CascadeIQ v2: Advanced Project Prediction API",
    description="An enhanced API for predicting project costs and timelines with scenario simulation and batch processing.",
    version="2.0.0"
)

# Allow all origins for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 2. Model Loading (Using Placeholders) ---

MODELS_DIR = os.path.join(PROTOTYPE_DIR, "models")
try:
    # NOTE: As agreed, loading the original, smaller v1 models as placeholders.
    # This ensures the application is fully functional despite environment file size limits.
    # The advanced models can be swapped in by changing the filenames here.
    preprocessor = joblib.load(os.path.join(MODELS_DIR, "preprocessor.pkl"))
    duration_model = joblib.load(os.path.join(MODELS_DIR, "model_duration.pkl"))
    cost_model = joblib.load(os.path.join(MODELS_DIR, "model_cost.pkl"))
    print("Placeholder models and preprocessor loaded successfully.")
except FileNotFoundError as e:
    print(f"Error loading placeholder models: {e}. Please ensure the initial training script has been run.")
    sys.exit(1)

# Placeholder for SHAP explainer - cannot be loaded due to size constraints
# In a real environment, we would load 'explainer_cost.pkl' here.
explainer = None
print("SHAP explainer is unavailable due to environment constraints.")


# --- 3. Pydantic Models for Input Validation ---

# Base model with all features for the new form
class ProjectFeatures(BaseModel):
    project_type: str = "substation"
    terrain_factor: float = 0.6
    material_cost: float = 1000000
    labour_cost: float = 500000
    regulatory_delay_days: int = 30
    weather_severity_index: float = 0.4
    vendor_score: float = 0.8
    historical_delay_days: int = 20
    manpower_index: float = 0.7
    # New features for the super-enhanced model
    project_priority: str = "medium"
    vendor_reliability_score: float = 0.8
    material_supply_volatility: float = 0.5
    regulatory_complexity_index: float = 0.5
    environmental_impact_factor: float = 0.5
    demand_supply_index: float = 0.5

# Model for scenario simulation
class Scenario(BaseModel):
    base_features: ProjectFeatures
    changes: dict # e.g., {"vendor_score": 0.9, "material_cost": 1100000}


# --- 4. Helper Functions ---

def run_prediction(data: pd.DataFrame):
    """
    A centralized function to run predictions using the loaded placeholder models.
    It accepts the full, enhanced feature set but only uses the original features
    that the placeholder models were trained on.
    """
    # The placeholder preprocessor only knows the original features.
    # We select only those columns from the input data to ensure compatibility.
    original_features = preprocessor.feature_names_in_
    processed_features = preprocessor.transform(data[original_features])

    # Duration prediction (LSTM)
    if hasattr(processed_features, "toarray"):
        processed_features_dense = processed_features.toarray()
    else:
        processed_features_dense = processed_features
    features_tensor = torch.tensor(processed_features_dense, dtype=torch.float32)

    duration_model.eval()
    with torch.no_grad():
        predicted_duration = duration_model(features_tensor).numpy().flatten()[0]

    # Cost prediction (Gradient Boosting)
    predicted_cost = cost_model.predict(processed_features)[0]

    # ** Mocking confidence intervals and alerts as the placeholder models do not provide them **
    duration_ci = [predicted_duration * 0.9, predicted_duration * 1.1] # Mock a +/- 10% interval
    cost_ci = [predicted_cost * 0.85, predicted_cost * 1.15] # Mock a +/- 15% interval

    # Generate a dynamic alert based on the prediction
    alert = "none"
    if predicted_duration > 200:  # Example threshold for delay risk
        alert = "delay_risk"
    if predicted_cost > 2500000:  # Example threshold for cost risk
        alert = "cost_risk"

    return {
        "predicted_duration": round(float(predicted_duration), 2),
        "duration_confidence_interval": [round(d, 2) for d in duration_ci],
        "predicted_cost": round(float(predicted_cost), 2),
        "cost_confidence_interval": [round(c, 2) for c in cost_ci],
        "alert": alert
    }

# --- 5. API Endpoints ---

@app.get("/health")
def health_check():
    return {"status": "ok", "version": "2.0.0"}

@app.post("/predict")
def predict(features: ProjectFeatures):
    """Endpoint for single, real-time predictions."""
    input_df = pd.DataFrame([features.dict()])
    prediction = run_prediction(input_df)
    return JSONResponse(content=prediction)

@app.post("/predict-batch")
async def predict_batch(file: UploadFile = File(...)):
    """Endpoint for batch predictions from a CSV file."""
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload a CSV.")

    contents = await file.read()
    try:
        input_df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not parse CSV file.")

    results = []
    for _, row in input_df.iterrows():
        row_df = pd.DataFrame([row])
        prediction = run_prediction(row_df)
        # Add original data for context
        prediction_with_input = {**row.to_dict(), **prediction}
        results.append(prediction_with_input)

    return JSONResponse(content=results)

@app.post("/scenario-sim")
def scenario_simulation(scenario: Scenario):
    """Endpoint for 'what-if' scenario simulations."""
    base_df = pd.DataFrame([scenario.base_features.dict()])

    # Apply changes to create the new scenario
    scenario_df = base_df.copy()
    for key, value in scenario.changes.items():
        if key in scenario_df.columns:
            scenario_df[key] = value
        else:
            raise HTTPException(status_code=400, detail=f"Invalid feature to change: {key}")

    prediction = run_prediction(scenario_df)
    return JSONResponse(content=prediction)

@app.post("/feature-importance")
def get_feature_importance(features: ProjectFeatures):
    """
    Placeholder endpoint for SHAP feature importance plots.
    In a real environment, this would generate a plot on the fly.
    """
    if explainer is None:
        return JSONResponse(
            status_code=503,
            content={"message": "Feature importance explainer is not available due to environment constraints."}
        )

    # This part would run in a full environment
    input_df = pd.DataFrame([features.dict()])
    processed_features = preprocessor.transform(input_df[preprocessor.feature_names_in_])
    shap_values = explainer.shap_values(processed_features)

    fig, ax = plt.subplots()
    shap.summary_plot(shap_values, features=processed_features, feature_names=preprocessor.get_feature_names_out(), show=False)

    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)

    img_base64 = base64.b64encode(buf.read()).decode('utf-8')

    return JSONResponse(content={"plot": img_base64})