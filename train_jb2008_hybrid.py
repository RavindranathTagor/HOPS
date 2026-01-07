"""
Train Hybrid Model with JB2008 Baseline

This script trains a Machine Learning residual model (Random Forest)
to correct the errors of the JB2008 physics-based lifetime predictor.

The hybrid model predicts:
    Actual_Lifetime = JB2008_Prediction + ML_Residual

Author: Claude 4.5
Date: November 23, 2025
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

# Import physics model for BC correction
from improved_physics_model import ImprovedPhysicsPredictor

def train_hybrid_model():
    print("="*70)
    print("TRAINING HYBRID MODEL (JB2008 BASELINE)")
    print("="*70)
    
    # 1. Load Dataset
    data_file = Path('data/tle_decay_dataset.csv')
    if not data_file.exists():
        print("❌ Dataset not found! Run dataset_builder.py first.")
        return
    
    df = pd.read_csv(data_file)
    print(f"✓ Loaded {len(df)} records")
    
    # 2. Filter Valid Data
    # We need rows with known Actual_Lifetime and valid Physics_Lifetime_Pred
    mask = (
        (df['Actual_Lifetime'].notna()) & 
        (df['Actual_Lifetime'] > 0) &
        (df['Physics_Lifetime_Pred'].notna()) &
        (df['Physics_Lifetime_Pred'] < 1e5)  # Filter out infinite/huge predictions
    )
    
    train_df = df[mask].copy()
    print(f"✓ Filtered to {len(train_df)} valid training samples")
    
    if len(train_df) < 100:
        print("❌ Not enough training data!")
        return

    # 3. Feature Engineering
    # Calculate BC_Corrected to match inference time logic
    print("Computing corrected Ballistic Coefficients...")
    physics = ImprovedPhysicsPredictor()
    
    # Ensure Mean_Altitude exists
    if 'Mean_Altitude' not in train_df.columns:
        train_df['Mean_Altitude'] = (train_df['Altitude_Perigee'] + train_df['Altitude_Apogee']) / 2
        
    train_df['BC_Corrected'] = train_df.apply(
        lambda row: physics.compute_ballistic_coefficient_corrected(
            row['BSTAR'], 
            row['Mean_Altitude']
        ), axis=1
    )
    
    # Define Features (Must match predict_orbital_lifetime.py order!)
    feature_cols = [
        'Altitude_Perigee',     # PERIAPSIS
        'Altitude_Apogee',      # APOAPSIS
        'Semi_major_axis',      # SEMIMAJOR_AXIS
        'Inclination',          # INCLINATION
        'RAAN',                 # RA_OF_ASC_NODE
        'Eccentricity',         # ECCENTRICITY
        'Argument_of_Perigee',  # ARG_OF_PERICENTER
        'Mean_Anomaly',         # MEAN_ANOMALY
        'Mean_Motion',          # MEAN_MOTION
        'BSTAR',                # BSTAR
        'BC_Corrected',         # BC_Corrected
        'dn_dt',                # MEAN_MOTION_DOT
        'F10.7',                # F10.7
        'Ap',                   # Ap
        'Physics_Lifetime_Pred' # Calibrated_Predicted_days (JB2008)
    ]
    
    X = train_df[feature_cols].values
    
    # Target: Residual (Actual - Physics)
    # We want: Hybrid = Physics + Residual
    # So: Residual = Actual - Physics
    y = train_df['Actual_Lifetime'].values - train_df['Physics_Lifetime_Pred'].values
    
    print(f"✓ Features prepared. Shape: {X.shape}")
    print(f"  Target mean residual: {np.mean(y):.2f} days")
    
    # 4. Train/Calibration/Test Split (Conformal Prediction)
    # Split: 80% Train, 10% Calibration, 10% Test
    X_train_full, X_test, y_train_full, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
    X_train, X_cal, y_train, y_cal = train_test_split(X_train_full, y_train_full, test_size=0.1111, random_state=42) # 0.1111 of 0.9 is ~0.1
    
    print(f"✓ Data Split: Train={len(X_train)}, Calibration={len(X_cal)}, Test={len(X_test)}")

    # 5. Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_cal_scaled = scaler.transform(X_cal)
    X_test_scaled = scaler.transform(X_test)
    
    # 6. Model Training
    print("Training Random Forest Regressor...")
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train_scaled, y_train)
    
    # 7. Conformal Prediction Calibration
    print("Calibrating Conformal Prediction Intervals...")
    y_pred_cal = model.predict(X_cal_scaled)
    cal_residuals = np.abs(y_cal - y_pred_cal)
    
    # Calculate q-hat (95% confidence)
    alpha = 0.05
    n = len(X_cal)
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q_level = min(1.0, max(0.0, q_level)) # Clip to [0, 1]
    q_hat = np.quantile(cal_residuals, q_level, method='higher')
    
    print(f"✓ Conformal q-hat (95%): {q_hat:.2f} days")

    # 8. Evaluation
    y_pred_test = model.predict(X_test_scaled)
    
    mae_test = mean_absolute_error(y_test, y_pred_test)
    r2_test = r2_score(y_test, y_pred_test)
    
    # Check coverage on test set
    test_residuals = np.abs(y_test - y_pred_test)
    coverage = np.mean(test_residuals <= q_hat)
    
    print("\n" + "="*70)
    print("MODEL PERFORMANCE")
    print("="*70)
    print(f"Test MAE:  {mae_test:.2f} days")
    print(f"Test R²:   {r2_test:.4f}")
    print(f"Conformal Coverage (Target 95%): {coverage*100:.1f}%")
    
    # Physics-only performance on test set
    # Reconstruct physics predictions from scaled features (last column is physics pred)
    # But scaling messes it up, so we need to grab from original X_test
    # X_test is numpy array, last column is index 14
    physics_preds_test = X_test[:, 14]
    actual_test = physics_preds_test + y_test
    
    physics_mae = mean_absolute_error(actual_test, physics_preds_test)
    print(f"Baseline (JB2008) MAE: {physics_mae:.2f} days")
    
    improvement = (physics_mae - mae_test) / physics_mae * 100
    print(f"Improvement: {improvement:.1f}%")
    
    # 9. Save Model & Conformal Params
    output_dir = Path('outputs')
    output_dir.mkdir(exist_ok=True)
    models_dir = Path('models')
    models_dir.mkdir(exist_ok=True)
    
    joblib.dump(model, output_dir / 'hybrid_model.pkl')
    joblib.dump(scaler, models_dir / 'scaler.pkl')
    
    # Save conformal parameters
    conformal_params = {'q_hat': q_hat, 'alpha': alpha, 'coverage': coverage}
    joblib.dump(conformal_params, models_dir / 'conformal_params.pkl')
    
    print(f"\n✓ Saved model to outputs/hybrid_model.pkl")
    print(f"✓ Saved scaler to models/scaler.pkl")
    print(f"✓ Saved conformal params to models/conformal_params.pkl")
    
    # 10. Feature Importance
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("\nFeature Importance:")
    for f in range(X.shape[1]):
        print(f"{f+1}. {feature_cols[indices[f]]}: {importances[indices[f]]:.4f}")

    # 10. Update References
    update_references(mae_test, physics_mae)

def update_references(mae_hybrid: float, mae_physics: float):
    try:
        ref_file = Path('references.md')
        with open(ref_file, 'a', encoding='utf-8') as f:
            f.write(f"\n\n## 🤖 Hybrid Model Training (JB2008 Baseline) (Auto-updated)\n")
            f.write(f"**Date:** {pd.Timestamp.now().strftime('%Y-%m-%d')}\n\n")
            f.write(f"**Summary:** Retrained hybrid ML model using JB2008 physics baseline. ")
            f.write(f"Baseline JB2008 MAE: {mae_physics:.1f} days. ")
            f.write(f"Hybrid (JB2008 + RF) MAE: {mae_hybrid:.1f} days. ")
            f.write(f"Model: Random Forest Regressor (100 trees). ")
            f.write(f"Features: 15 orbital and space weather parameters including JB2008 prediction.\n")
        print(f"\n✓ Updated references.md")
    except Exception as e:
        print(f"✗ Failed to update references.md: {e}")

if __name__ == "__main__":
    train_hybrid_model()
