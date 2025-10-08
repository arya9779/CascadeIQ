import pandas as pd
import numpy as np
import os

# --- 1. Configuration ---
ORIGINAL_FILE_NAME = "data/projects_data.csv"
NEW_FILE_NAME = "data/projects_data_super.csv"

# --- 2. Data Enhancement ---
def enhance_dataset(base_path):
    """
    Loads the original synthetic dataset from an absolute path and enriches it
    with new features and more complex, realistic correlations.
    """
    input_path = os.path.join(base_path, ORIGINAL_FILE_NAME)
    print(f"Loading original dataset from: {input_path}")
    try:
        df = pd.read_csv(input_path)
    except FileNotFoundError:
        print(f"Error: The original dataset was not found at '{input_path}'.")
        print("Please ensure you have run the initial data generation step first.")
        return None

    print("Enhancing dataset with new features...")

    # --- 3. Add New Features ---
    num_projects = len(df)
    priorities = ['low', 'medium', 'high']
    df['project_priority'] = np.random.choice(priorities, num_projects, p=[0.2, 0.5, 0.3])
    df['vendor_reliability_score'] = (df['vendor_score'] * np.random.uniform(0.8, 1.2)).clip(0, 1).round(2)
    df['material_supply_volatility'] = np.random.uniform(0, 1, num_projects).round(2)
    df['regulatory_complexity_index'] = np.random.uniform(0, 1, num_projects).round(2)
    df['environmental_impact_factor'] = (df['terrain_factor'] * np.random.uniform(0.7, 1.3)).clip(0, 1).round(2)
    df['demand_supply_index'] = np.random.uniform(0, 1, num_projects).round(2)

    # --- 4. Introduce More Realistic Correlations ---
    print("Simulating advanced correlations...")
    cost_multiplier = (
        1 + (df['regulatory_complexity_index'] * 0.15) +
        (df['material_supply_volatility'] * 0.10) -
        ((df['vendor_reliability_score'] - 0.5) * 0.1) -
        ((df['demand_supply_index'] - 0.5) * 0.05)
    )
    df['total_cost'] = (df['total_cost'] * cost_multiplier).round(2)

    duration_adder = (
        (df['regulatory_complexity_index'] * 60) +
        (df['environmental_impact_factor'] * 45) -
        ((df['project_priority'].map({'low': -1, 'medium': 0, 'high': 1})) * 20)
    )
    df['total_duration_days'] = (df['total_duration_days'] + duration_adder).astype(int)
    df['total_duration_days'] = df['total_duration_days'].apply(lambda x: max(x, 30))

    print(f"Dataset enhanced successfully. New shape: {df.shape}")
    return df

if __name__ == "__main__":
    # Build path relative to the script's location for robustness
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Pass the script's directory to the function
    enhanced_df = enhance_dataset(script_dir)

    if enhanced_df is not None:
        # Construct the absolute output path
        output_path = os.path.join(script_dir, NEW_FILE_NAME)

        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Save the new super-enhanced dataset
        enhanced_df.to_csv(output_path, index=False)
        print(f"Super-enhanced data saved to {output_path}")