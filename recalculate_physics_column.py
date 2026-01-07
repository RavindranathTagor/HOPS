"""
Recalculate Physics Predictions
===============================
Updates the 'Physics_Lifetime_Pred' column in the dataset using the 
fixed ImprovedPhysicsPredictor. This is necessary because the previous
physics model was producing unrealistically short lifetimes (1 day).

Author: GitHub Copilot
Date: November 24, 2025
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent))
from improved_physics_model import ImprovedPhysicsPredictor

def recalculate_dataset():
    print("Loading dataset...")
    # Update BOTH datasets to ensure consistency
    files_to_update = [
        Path('data/processed/historical_tle_dataset_FULL.csv'),
        Path('data/tle_decay_dataset.csv')
    ]
    
    predictor = ImprovedPhysicsPredictor()
    
    for data_path in files_to_update:
        if not data_path.exists():
            print(f"Skipping {data_path} (not found)")
            continue
            
        print(f"\nProcessing {data_path}...")
        df = pd.read_csv(data_path)
        print(f"Loaded {len(df)} rows.")
        
        print("Recalculating Physics Predictions...")
        
        # Vectorized calculation would be faster, but let's use apply for safety with the class methods
        # First, ensure BC is correct
        def calculate_row(row):
            mean_alt = (row['Altitude_Perigee'] + row['Altitude_Apogee']) / 2
            
            # Re-compute BC with the NEW formula
            bc = predictor.compute_ballistic_coefficient_corrected(row['BSTAR'], mean_alt)
            
            # Re-compute Lifetime
            # Use calibrated model with default params (or we could re-calibrate, but defaults are safer for now)
            # We use the default params from the class: A=0.01, B=0.02, etc.
            # Actually, let's use the simple model first as a baseline, or the calibrated one if we trust the params.
            # The class has a 'calibrated_lifetime_model' method.
            
            pred = predictor.calibrated_lifetime_model(
                mean_alt, 
                bc, 
                row['Eccentricity'], 
                row['F10.7']
            )
            return pd.Series([bc, pred])
    
        # Apply
        results = df.apply(calculate_row, axis=1)
        df['BC_Corrected'] = results[0]
        df['Physics_Lifetime_Pred'] = results[1]
        
        print("Recalculation complete.")
        print(f"New Mean Physics Prediction: {df['Physics_Lifetime_Pred'].mean():.1f} days")
        print(f"New Mean BC: {df['BC_Corrected'].mean():.6f}")
        
        # Save
        df.to_csv(data_path, index=False)
        print(f"Saved updated dataset to {data_path}")

if __name__ == "__main__":
    recalculate_dataset()
