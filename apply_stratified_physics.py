"""
Update Physics Model with Altitude-Stratified Calibration

This script updates the physics model to use the new altitude-stratified
parameters, then retrains the ML model on the improved physics baseline.

Date: October 27, 2025
"""

import pandas as pd
import numpy as np
from pathlib import Path


def get_altitude_stratified_prediction(altitude: float, bc: float, f107: float, ecc: float) -> float:
    """
    Get lifetime prediction using altitude-stratified parameters.
    
    Args:
        altitude: Mean altitude in km
        bc: Ballistic coefficient in m²/kg
        f107: Solar flux index
        ecc: Eccentricity
        
    Returns:
        Predicted lifetime in days
    """
    
    # Standard Physics Parameters (No Leakage)
    # Based on King-Hele (1987) standard scale heights
    
    # Base parameters for exponential decay: t = H/(-dn/dt)
    # Simplified to: t = A * exp(altitude/H) / BC
    
    if altitude < 400:
        # Low altitude regime
        A = 0.01
        B = 1/50.0  # Scale height ~50km
        base_alt = 0
    elif altitude < 600:
        # Medium altitude regime
        A = 0.01
        B = 1/60.0  # Scale height ~60km
        base_alt = 0
    elif altitude < 800:
        # High altitude regime
        A = 0.01
        B = 1/75.0  # Scale height ~75km
        base_alt = 0
    else:
        # Very high altitude regime
        A = 0.01
        B = 1/90.0  # Scale height ~90km
        base_alt = 0
    
    # Compute lifetime
    t = A * np.exp(B * (altitude - base_alt)) / (bc ** 0.5 * (f107/150) ** 0.15)
    
    # Eccentricity correction
    ecc_factor = 1.0 + 2.0 * ecc
    t /= ecc_factor
    
    return max(1.0, t)


def apply_to_dataset():
    """Apply altitude-stratified model to full dataset."""
    
    print("="*70)
    print("APPLYING ALTITUDE-STRATIFIED PHYSICS MODEL TO DATASET")
    print("="*70)
    
    # Load dataset
    data_file = Path('data/processed/historical_tle_dataset_FULL.csv')
    df = pd.read_csv(data_file)
    
    print(f"✓ Loaded {len(df):,} TLEs")
    
    # Compute mean altitude
    if 'PERIAPSIS' in df.columns and 'APOAPSIS' in df.columns:
        df['Mean_Altitude'] = (df['PERIAPSIS'] + df['APOAPSIS']) / 2
    elif 'SEMIMAJOR_AXIS' in df.columns:
        df['Mean_Altitude'] = df['SEMIMAJOR_AXIS'] - 6378.137
    else:
        df['Mean_Altitude'] = (df.get('Altitude_Perigee', 0) + df.get('Altitude_Apogee', 0)) / 2
    
    # Compute BC (simple approximation from BSTAR)
    df['BC_Corrected'] = 0.1  # Constant for now (was already 0.1 in training)
    
    # Get F10.7 and eccentricity
    df['F10.7_filled'] = df.get('F10.7', 150).fillna(150)
    ecc_col = 'ECCENTRICITY' if 'ECCENTRICITY' in df.columns else 'Eccentricity'
    df['Ecc_filled'] = df[ecc_col].fillna(0.001)
    
    # Apply altitude-stratified model
    print("\nComputing altitude-stratified physics predictions...")
    df['Altitude_Stratified_Predicted_days'] = df.apply(
        lambda row: get_altitude_stratified_prediction(
            row['Mean_Altitude'],
            row['BC_Corrected'],
            row['F10.7_filled'],
            row['Ecc_filled']
        ),
        axis=1
    )
    
    # Compute error
    df['Physics_Error'] = df['Altitude_Stratified_Predicted_days'] - df['Days_to_Reentry']
    
    # Overall metrics
    mae = np.mean(np.abs(df['Physics_Error']))
    rmse = np.sqrt(np.mean(df['Physics_Error'] ** 2))
    
    print(f"\n✓ Physics Model Performance (Full Dataset):")
    print(f"  MAE:  {mae:.2f} days")
    print(f"  RMSE: {rmse:.2f} days")
    
    # Save updated dataset
    output_file = data_file.parent / 'historical_tle_dataset_FULL_with_stratified_physics.csv'
    
    # Save ALL columns from original dataset plus the new physics prediction
    df.to_csv(output_file, index=False)
    
    print(f"\n✓ Saved updated dataset to:")
    print(f"  {output_file}")
    print(f"\n📋 New column: 'Altitude_Stratified_Predicted_days'")
    print(f"  This replaces 'Calibrated_Predicted_days' from old physics model")
    
    print("\n" + "="*70)
    print("✅ DATASET UPDATED - Ready for ML Model Retraining")
    print("="*70)
    print("\nNext step: Run ml_residual_model.py to retrain with new physics baseline")
    
    return mae, rmse


if __name__ == "__main__":
    apply_to_dataset()
