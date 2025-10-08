import pandas as pd
import numpy as np
import joblib
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb
import shap
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from tqdm import tqdm

# --- 1. Configuration & Setup ---
print("--- Starting Super-Training Script ---")

# Define file paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "data/projects_data_super.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# --- 2. Model Definitions ---

# a) Attention-LSTM for Duration Prediction
class AttentionLSTMRegressor(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, n_heads=4):
        super(AttentionLSTMRegressor, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, bidirectional=True)
        self.attention = nn.MultiheadAttention(embed_dim=hidden_size * 2, num_heads=n_heads, batch_first=True)
        self.fc = nn.Linear(hidden_size * 2, output_size)

    def forward(self, x):
        x = x.unsqueeze(1) # Add sequence dimension
        lstm_out, _ = self.lstm(x)
        attn_output, _ = self.attention(lstm_out, lstm_out, lstm_out)
        out = self.fc(attn_output.squeeze(1))
        return out

# b) Quantile Loss for PyTorch models
class QuantileLoss(nn.Module):
    def __init__(self, quantiles):
        super().__init__()
        self.quantiles = quantiles

    def forward(self, preds, target):
        loss = 0.
        for i, q in enumerate(self.quantiles):
            errors = target - preds[:, i]
            loss += torch.mean(torch.max((q - 1) * errors, q * errors))
        return loss

# --- 3. Data Loading and Preprocessing ---
print("\n--- Loading and Preprocessing Data ---")
df = pd.read_csv(DATA_FILE)

# Define features and targets
TARGET_DURATION = 'total_duration_days'
TARGET_COST = 'total_cost'
FEATURES = [col for col in df.columns if col not in ['project_id', TARGET_DURATION, TARGET_COST]]

X = df[FEATURES]
y_duration = df[TARGET_DURATION]
y_cost = df[TARGET_COST]

# Define categorical and numerical features
categorical_features = ['project_type', 'project_priority']
numerical_features = [col for col in FEATURES if col not in categorical_features]

# Create the preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ],
    remainder='passthrough'
)

# Split data
X_train, X_test, y_duration_train, y_duration_test, y_cost_train, y_cost_test = train_test_split(
    X, y_duration, y_cost, test_size=0.2, random_state=42
)

# Fit and transform data
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)
print("Data preprocessed successfully.")

# --- 4. Duration Model Training (Attention-LSTM with Quantiles) ---
print("\n--- Training Duration Model (Attention-LSTM) ---")
QUANTILES = [0.1, 0.5, 0.9] # Lower, Median, Upper bounds

# Hyperparameters
INPUT_SIZE = X_train_processed.shape[1]
HIDDEN_SIZE = 128
NUM_LAYERS = 2
OUTPUT_SIZE = len(QUANTILES) # Predict all 3 quantiles at once
LEARNING_RATE = 0.001
NUM_EPOCHS = 100 # Increased for a more complex model
BATCH_SIZE = 32

# Create Tensors and DataLoader
# Convert to dense array only if it's a sparse matrix
if hasattr(X_train_processed, "toarray"):
    X_train_dense = X_train_processed.toarray()
else:
    X_train_dense = X_train_processed

X_train_tensor = torch.tensor(X_train_dense, dtype=torch.float32)
y_duration_train_tensor = torch.tensor(y_duration_train.values, dtype=torch.float32).view(-1, 1)
train_dataset = TensorDataset(X_train_tensor, y_duration_train_tensor)
train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)

# Initialize model, loss, and optimizer
duration_model = AttentionLSTMRegressor(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, OUTPUT_SIZE)
criterion_duration = QuantileLoss(QUANTILES)
optimizer_duration = torch.optim.Adam(duration_model.parameters(), lr=LEARNING_RATE)

# Training loop
for epoch in tqdm(range(NUM_EPOCHS), desc="Training Duration Model"):
    for features, labels in train_loader:
        outputs = duration_model(features)
        loss = criterion_duration(outputs, labels)
        optimizer_duration.zero_grad()
        loss.backward()
        optimizer_duration.step()

print("Duration model training complete.")

# --- 5. Cost Model Training (XGBoost with Quantiles) ---
print("\n--- Training Cost Model (XGBoost) ---")
cost_models = {}
for q in QUANTILES:
    print(f"Training XGBoost for quantile: {q}")
    model = xgb.XGBRegressor(
        objective='reg:quantileerror',
        quantile_alpha=q,
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=7,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    # Note: Early stopping seems to have compatibility issues with the quantile objective
    # in this version. Proceeding with a fixed number of estimators.
    model.fit(X_train_processed, y_cost_train, verbose=False)
    cost_models[q] = model
print("Cost models training complete.")

# --- 6. SHAP Explainer Creation ---
print("\n--- Creating SHAP Explainer ---")
# Use the median prediction model for explanations
median_cost_model = cost_models[0.5]
explainer = shap.TreeExplainer(median_cost_model, X_train_processed)
print("SHAP explainer created successfully.")

# --- 7. Save All Artifacts ---
print("\n--- Saving all model artifacts ---")
joblib.dump(preprocessor, os.path.join(MODELS_DIR, "preprocessor_super.pkl"))
joblib.dump(duration_model, os.path.join(MODELS_DIR, "model_duration_super.pkl"))
joblib.dump(cost_models, os.path.join(MODELS_DIR, "model_cost_super.pkl"))
joblib.dump(explainer, os.path.join(MODELS_DIR, "explainer_cost.pkl"))

print("All artifacts saved successfully:")
print(f"  - {MODELS_DIR}/preprocessor_super.pkl")
print(f"  - {MODELS_DIR}/model_duration_super.pkl")
print(f"  - {MODELS_DIR}/model_cost_super.pkl")
print(f"  - {MODELS_DIR}/explainer_cost.pkl")

print("\n--- Super-Training Script Finished ---")