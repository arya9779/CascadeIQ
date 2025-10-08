import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

# --- 1. Load Data ---
FILE_PATH = "data/projects_data.csv"
df = pd.read_csv(f"prototype/{FILE_PATH}")

# --- 2. Define Features and Targets ---
TARGET_DURATION = 'total_duration_days'
TARGET_COST = 'total_cost'

# Exclude IDs and targets from features
FEATURES = [col for col in df.columns if col not in [
    'project_id', TARGET_DURATION, TARGET_COST
]]

# Separate features and targets
X = df[FEATURES]
y_duration = df[TARGET_DURATION]
y_cost = df[TARGET_COST]

# --- 3. Preprocessing Steps ---

# Identify categorical and numerical features
categorical_features = ['project_type']
numerical_features = [col for col in FEATURES if col not in categorical_features]

# Create preprocessing pipelines for numerical and categorical features
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown='ignore')

# Create a preprocessor object using ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ],
    remainder='passthrough' # Keep other columns (if any)
)

# --- 4. Split Data ---
X_train, X_test, y_duration_train, y_duration_test, y_cost_train, y_cost_test = train_test_split(
    X, y_duration, y_cost, test_size=0.2, random_state=42
)

print("Data split into 80% train and 20% test sets.")

# --- 5. Fit and Transform Data ---

# Fit the preprocessor on the training data
preprocessor.fit(X_train)

# Save the fitted preprocessor
joblib.dump(preprocessor, 'prototype/models/preprocessor.pkl')
print("Preprocessor saved to prototype/models/preprocessor.pkl")

# Transform the training and testing data
X_train_processed = preprocessor.transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("Data preprocessing complete.")

# To be used by the training script
def get_processed_data():
    return X_train_processed, X_test_processed, y_duration_train, y_duration_test, y_cost_train, y_cost_test

def get_preprocessor():
    return preprocessor

def get_feature_names():
    # Get feature names after one-hot encoding
    cat_feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features)
    all_feature_names = numerical_features + list(cat_feature_names)
    return all_feature_names