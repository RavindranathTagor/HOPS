"""
Novelty Claims Validation Script
================================
Explicitly validates the three key novelty claims of the project:
1. Conformal Prediction Coverage (Trustworthy AI)
2. Operational Solar Pipeline (Real-to-Sim)
3. Hybrid Architecture Superiority

Author: GitHub Copilot
Date: November 24, 2025
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import datetime, timedelta
import sys

# Import project modules
from predict_orbital_lifetime import HybridLifetimePredictor
from solar_cycle import SolarCycleModel
from improved_physics_model import ImprovedPhysicsPredictor

def validate_novelty():
    print("="*80)
    print("🧪 NOVELTY CLAIMS VALIDATION PROTOCOL")
    print("="*80)
    
    # -------------------------------------------------------------------------
    # CLAIM 1: Conformal Prediction (Trustworthy AI)
    # -------------------------------------------------------------------------
    print("\n[CLAIM 1] Validating Conformal Prediction Coverage...")
    print("   Hypothesis: The prediction interval contains the true value ~95% of the time.")
    
    # Load dataset
    df = pd.read_csv('data/tle_decay_dataset.csv')
    
    # Filter valid data
    valid_df = df[
        (df['Actual_Lifetime'].notna()) & 
        (df['Physics_Lifetime_Pred'].notna()) &
        (df['Physics_Lifetime_Pred'] < 1e5)
    ].sample(n=1000, random_state=42) # Test on random 1000 samples
    
    print(f"   Testing on random sample of {len(valid_df)} satellites...")
    
    # Initialize predictor
    predictor = HybridLifetimePredictor()
    q_hat = predictor.q_hat
    print(f"   Loaded Calibrated Interval (q_hat): ±{q_hat:.2f} days")
    
    # Prepare features (manual extraction to match training)
    # We need to reconstruct the feature vector for the model
    feature_cols = [
        'Altitude_Perigee', 'Altitude_Apogee', 'Semi_major_axis', 'Inclination',
        'RAAN', 'Eccentricity', 'Argument_of_Perigee', 'Mean_Anomaly',
        'Mean_Motion', 'BSTAR', 'BC_Corrected', 'dn_dt', 'F10.7', 'Ap',
        'Physics_Lifetime_Pred'
    ]
    
    # Ensure BC_Corrected exists
    physics_helper = ImprovedPhysicsPredictor()
    if 'BC_Corrected' not in valid_df.columns:
        valid_df['Mean_Altitude'] = (valid_df['Altitude_Perigee'] + valid_df['Altitude_Apogee']) / 2
        valid_df['BC_Corrected'] = valid_df.apply(
            lambda r: physics_helper.compute_ballistic_coefficient_corrected(r['BSTAR'], r['Mean_Altitude']), 
            axis=1
        )
    
    X = valid_df[feature_cols].values
    y_actual = valid_df['Actual_Lifetime'].values
    y_physics = valid_df['Physics_Lifetime_Pred'].values
    
    # Scale
    X_scaled = predictor.scaler.transform(X)
    
    # Predict Residuals
    y_residual_pred = predictor.model.predict(X_scaled)
    y_hybrid_pred = y_physics + y_residual_pred
    
    # Check Coverage
    # Interval is [pred - q_hat, pred + q_hat]
    lower_bound = y_hybrid_pred - q_hat
    upper_bound = y_hybrid_pred + q_hat
    
    in_interval = (y_actual >= lower_bound) & (y_actual <= upper_bound)
    coverage = np.mean(in_interval)
    
    print(f"   ✓ Empirical Coverage: {coverage*100:.1f}%")
    if coverage >= 0.90:
        print("   ✅ CLAIM VERIFIED: Coverage is close to target (95%)")
    else:
        print("   ⚠️ CLAIM WARNING: Coverage is lower than expected (Distribution Shift?)")

    # -------------------------------------------------------------------------
    # CLAIM 2: Operational Solar Pipeline (Real-to-Sim)
    # -------------------------------------------------------------------------
    print("\n[CLAIM 2] Validating Operational Solar Pipeline...")
    print("   Hypothesis: System loads NOAA JSON data and interpolates correctly.")
    
    solar_model = SolarCycleModel()
    
    # Check if data loaded
    if solar_model.data:
        print("   ✓ NOAA Data Loaded: Yes")
        print(f"   ✓ Data Points: {len(solar_model.data)}")
        
        # Test specific date (e.g., 2025-05-15)
        # From JSON: 2025-05 predicted_f10.7 is 162.9
        test_date = datetime(2025, 5, 15)
        f107_pred = solar_model.get_f107(test_date)
        
        print(f"   Test Date: {test_date.strftime('%Y-%m-%d')}")
        print(f"   Predicted F10.7: {f107_pred:.2f} SFU")
        
        # Verify against known value (approx 162.9)
        if 160 < f107_pred < 166:
            print("   ✅ CLAIM VERIFIED: Prediction matches NOAA official forecast")
        else:
            print(f"   ⚠️ CLAIM WARNING: Prediction {f107_pred} deviates from expected ~162.9")
            
    else:
        print("   ❌ NOAA Data NOT Loaded (Using Fallback)")
        print("   ⚠️ CLAIM FAILED: System is running in simulation mode")

    # -------------------------------------------------------------------------
    # CLAIM 3: Hybrid Architecture Superiority
    # -------------------------------------------------------------------------
    print("\n[CLAIM 3] Validating Hybrid Architecture Superiority...")
    print("   Hypothesis: Hybrid model significantly outperforms Physics baseline.")
    
    mae_physics = np.mean(np.abs(y_actual - y_physics))
    mae_hybrid = np.mean(np.abs(y_actual - y_hybrid_pred))
    
    print(f"   Physics Baseline MAE: {mae_physics:.2f} days")
    print(f"   Hybrid Model MAE:     {mae_hybrid:.2f} days")
    
    improvement = (mae_physics - mae_hybrid) / mae_physics * 100
    print(f"   Improvement: {improvement:.1f}%")
    
    if improvement > 50:
        print("   ✅ CLAIM VERIFIED: Hybrid model provides massive accuracy gain")
    else:
        print("   ⚠️ CLAIM WARNING: Improvement is marginal")

    print("\n" + "="*80)
    print("🏁 VALIDATION COMPLETE")
    print("="*80)

if __name__ == "__main__":
    validate_novelty()
