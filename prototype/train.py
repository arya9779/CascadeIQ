import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import pandas as pd
import numpy as np
import joblib

# --- 1. Import Preprocessed Data & Model Definition ---
from preprocessing import get_processed_data, get_feature_names
from model_def import LSTMRegressor # Import the model class

X_train_processed, X_test_processed, y_duration_train, y_duration_test, y_cost_train, y_cost_test = get_processed_data()
feature_names = get_feature_names()

# Convert sparse matrix to dense for PyTorch
if hasattr(X_train_processed, "toarray"):
    X_train_processed = X_train_processed.toarray()
    X_test_processed = X_test_processed.toarray()

print("Data loaded and ready for training.")

# --- 2. Model A: LSTM Regressor for Duration Prediction (PyTorch) ---

# The LSTMRegressor class is now imported from model_def.py

# --- Hyperparameters ---
INPUT_SIZE = X_train_processed.shape[1]
HIDDEN_SIZE = 64
NUM_LAYERS = 2
OUTPUT_SIZE = 1
LEARNING_RATE = 0.001
NUM_EPOCHS = 50
BATCH_SIZE = 32

# --- DataLoaders ---
# Convert data to PyTorch Tensors
X_train_tensor = torch.tensor(X_train_processed, dtype=torch.float32)
y_duration_train_tensor = torch.tensor(y_duration_train.values, dtype=torch.float32).view(-1, 1)
X_test_tensor = torch.tensor(X_test_processed, dtype=torch.float32)
y_duration_test_tensor = torch.tensor(y_duration_test.values, dtype=torch.float32).view(-1, 1)

# Create datasets and dataloaders
train_dataset = TensorDataset(X_train_tensor, y_duration_train_tensor)
train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)

# --- Training Loop ---
print("\n--- Training Duration Model (LSTM) ---")
duration_model = LSTMRegressor(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, OUTPUT_SIZE)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(duration_model.parameters(), lr=LEARNING_RATE)

for epoch in range(NUM_EPOCHS):
    for i, (features, labels) in enumerate(train_loader):
        # Forward pass
        outputs = duration_model(features)
        loss = criterion(outputs, labels)

        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch+1}/{NUM_EPOCHS}], Loss: {loss.item():.4f}')

print("Duration model training complete.")

# --- Evaluation (Duration Model) ---
duration_model.eval()
with torch.no_grad():
    y_pred_tensor = duration_model(X_test_tensor)
    y_pred_duration = y_pred_tensor.numpy().flatten()

mae_duration = mean_absolute_error(y_duration_test, y_pred_duration)
r2_duration = r2_score(y_duration_test, y_pred_duration)

print(f"\nDuration Model Evaluation:")
print(f"  Mean Absolute Error (MAE): {mae_duration:.2f}")
print(f"  R-squared (R²): {r2_duration:.2f}")


# --- 3. Model B: Gradient Boosting Regressor for Cost Prediction (Scikit-learn) ---
print("\n--- Training Cost Model (Gradient Boosting) ---")

# --- Model Definition & Training ---
cost_model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)
cost_model.fit(X_train_processed, y_cost_train)
print("Cost model training complete.")

# --- Evaluation (Cost Model) ---
y_pred_cost = cost_model.predict(X_test_processed)
mae_cost = mean_absolute_error(y_cost_test, y_pred_cost)
r2_cost = r2_score(y_cost_test, y_pred_cost)

print(f"\nCost Model Evaluation:")
print(f"  Mean Absolute Error (MAE): {mae_cost:.2f}")
print(f"  R-squared (R²): {r2_cost:.2f}")


# --- 4. Save Models ---
# Save the PyTorch model's state_dict
torch.save(duration_model.state_dict(), 'prototype/models/model_duration_statedict.pt')

# For simplicity in the FastAPI app, we'll save the whole model.
# NOTE: This is not the recommended way for PyTorch deployment but works for this prototype.
joblib.dump(duration_model, 'prototype/models/model_duration.pkl')
joblib.dump(cost_model, 'prototype/models/model_cost.pkl')

print("\nModels saved successfully:")
print("  - prototype/models/model_duration.pkl")
print("  - prototype/models/model_cost.pkl")