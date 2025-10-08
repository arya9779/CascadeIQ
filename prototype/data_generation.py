import pandas as pd
import numpy as np

# --- 1. Configuration ---
NUM_PROJECTS = 500
FILE_PATH = "data/projects_data.csv"

# --- 2. Data Generation ---
def generate_synthetic_data():
    """
    Generates a synthetic dataset for predicting project costs and timelines.
    """
    print("Generating synthetic project data...")

    # Define project types
    project_types = ['substation', 'overhead_line', 'underground_cable']

    # Generate base data
    data = {
        'project_id': range(1, NUM_PROJECTS + 1),
        'project_type': np.random.choice(project_types, NUM_PROJECTS),
        'terrain_factor': np.random.uniform(0.1, 1.0, NUM_PROJECTS).round(2),
        'material_cost': np.random.uniform(500000, 5000000, NUM_PROJECTS).round(2),
        'labour_cost': np.random.uniform(200000, 2000000, NUM_PROJECTS).round(2),
        'regulatory_delay_days': np.random.randint(0, 90, NUM_PROJECTS),
        'weather_severity_index': np.random.uniform(0, 1, NUM_PROJECTS).round(2),
        'vendor_score': np.random.uniform(0.5, 1.0, NUM_PROJECTS).round(2),
        'historical_delay_days': np.random.randint(0, 60, NUM_PROJECTS),
        'manpower_index': np.random.uniform(0.5, 1.0, NUM_PROJECTS).round(2),
    }

    df = pd.DataFrame(data)

    # --- 3. Introduce Realistic Relationships (Simulations) ---

    # Base cost and duration
    base_cost = df['material_cost'] + df['labour_cost']
    base_duration = (df['material_cost'] / 10000 + df['labour_cost'] / 5000).astype(int)

    # Influence of project type
    type_cost_multiplier = df['project_type'].map({
        'substation': 1.2,
        'overhead_line': 1.0,
        'underground_cable': 1.8
    })
    type_duration_multiplier = df['project_type'].map({
        'substation': 1.1,
        'overhead_line': 1.0,
        'underground_cable': 1.5
    })

    # Calculate total cost with influencing factors
    df['total_cost'] = (
        base_cost * type_cost_multiplier *
        (1 + df['terrain_factor'] * 0.5) *
        (1 - (1 - df['vendor_score']) * 0.2) # Better vendor -> lower cost
    ).round(2)

    # Calculate total duration with influencing factors
    df['total_duration_days'] = (
        base_duration * type_duration_multiplier +
        df['regulatory_delay_days'] +
        df['historical_delay_days'] +
        (df['weather_severity_index'] * 100) + # Severe weather adds up to 100 days
        (df['terrain_factor'] * 50) - # Difficult terrain adds up to 50 days
        (df['manpower_index'] * 30) # High manpower reduces time
    ).astype(int)

    # Ensure no negative durations
    df['total_duration_days'] = df['total_duration_days'].apply(lambda x: max(x, 30))

    print(f"Generated {len(df)} project records.")
    return df

import os

if __name__ == "__main__":
    dataset = generate_synthetic_data()

    # --- Build path relative to the script's location for robustness ---
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(script_dir, FILE_PATH)

    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Save to CSV
    dataset.to_csv(output_path, index=False)
    print(f"Data successfully saved to {output_path}")