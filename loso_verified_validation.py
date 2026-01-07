"""
Leave-One-Satellite-Out Cross-Validation (VERIFIED SATELLITES ONLY)

This script performs rigorous LOSO-CV using ONLY satellites with 
VERIFIED reentry dates from authoritative sources (Wikipedia, NASA, ESA).

This is the TRUE test of model generalization to unseen objects.

Author: GitHub Copilot
Date: November 30, 2025
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# VERIFIED SATELLITES WITH CONFIRMED REENTRY DATES
# Sources: Wikipedia, NASA, ESA, Roscosmos, CNSA
# ============================================================================

VERIFIED_SATELLITES = {
    # NORAD_ID: (Name, Reentry Date, Source)
    20625: ('UARS', '2011-09-24', 'NASA/Wikipedia'),
    21088: ('ROSAT', '2011-10-23', 'ESA/Wikipedia'),
    23560: ('Compton GRO', '2000-06-04', 'NASA/Wikipedia'),
    37362: ('Phobos-Grunt', '2012-01-15', 'Roscosmos/Wikipedia'),
    37820: ('Tiangong-1', '2018-04-02', 'CNSA/Wikipedia'),
    41765: ('Tiangong-2', '2019-07-19', 'CNSA/Wikipedia'),
}

# Satellites EXCLUDED (with reasons)
EXCLUDED_SATELLITES = {
    22675: ('COSMOS 2251', 'Collision debris - fragmented 2009, did not reenter as single object'),
    24946: ('IRIDIUM 33', 'Collision debris - fragmented 2009, did not reenter as single object'),
    25730: ('FENGYUN 1C', 'ASAT test debris - destroyed 2007, did not reenter as single object'),
    27597: ('ADEOS-2', 'Still in orbit as of 2025 - no reentry'),
    29228: ('RESURS DK-1', 'Still in orbit as of 2025 - no reentry'),
    33773: ('IRIDIUM 33 DEB', 'Debris fragments - no single reentry date'),
}


def load_verified_data():
    """Load dataset and filter to verified satellites only."""
    
    print("Loading dataset...")
    df = pd.read_csv('data/tle_decay_dataset.csv')
    print(f"  Original records: {len(df):,}")
    
    # Filter to verified satellites only
    verified_ids = list(VERIFIED_SATELLITES.keys())
    df_verified = df[df['NORAD_ID'].isin(verified_ids)].copy()
    print(f"  Verified satellite records: {len(df_verified):,}")
    
    # Recalculate Actual_Lifetime using verified reentry dates
    df_verified['EPOCH'] = pd.to_datetime(df_verified['Epoch_DateTime'])
    
    for norad_id, (name, reentry_str, source) in VERIFIED_SATELLITES.items():
        reentry_date = pd.to_datetime(reentry_str)
        mask = df_verified['NORAD_ID'] == norad_id
        df_verified.loc[mask, 'Verified_Reentry'] = reentry_date
        df_verified.loc[mask, 'Actual_Lifetime'] = (reentry_date - df_verified.loc[mask, 'EPOCH']).dt.total_seconds() / 86400
    
    # Remove invalid records (negative lifetime = TLE after reentry)
    df_verified = df_verified[df_verified['Actual_Lifetime'] > 0]
    
    # Ensure required columns exist
    if 'Mean_Altitude' not in df_verified.columns:
        df_verified['Mean_Altitude'] = (df_verified['Altitude_Perigee'] + df_verified['Altitude_Apogee']) / 2
    
    print(f"  Valid records (Lifetime > 0): {len(df_verified):,}")
    
    return df_verified


def run_loso_validation():
    """Run Leave-One-Satellite-Out Cross-Validation."""
    
    print("=" * 80)
    print("LEAVE-ONE-SATELLITE-OUT (LOSO) CROSS-VALIDATION")
    print("VERIFIED SATELLITES ONLY")
    print("=" * 80)
    print()
    print("This is the TRUE test of generalization to UNSEEN satellites.")
    print("We train on N-1 satellites and test on 1 completely held-out satellite.")
    print()
    
    # Load verified data
    df = load_verified_data()
    
    # Feature columns (must match training)
    feature_cols = [
        'Altitude_Perigee', 'Altitude_Apogee', 'Semi_major_axis',
        'Inclination', 'RAAN', 'Eccentricity', 'Argument_of_Perigee',
        'Mean_Anomaly', 'Mean_Motion', 'BSTAR', 'BC_Corrected',
        'dn_dt', 'F10.7', 'Ap', 'Physics_Lifetime_Pred'
    ]
    
    # Verify all features exist
    missing = [f for f in feature_cols if f not in df.columns]
    if missing:
        print(f"⚠ Missing features: {missing}")
        # Try to compute BC_Corrected if missing
        if 'BC_Corrected' in missing:
            from improved_physics_model import ImprovedPhysicsPredictor
            physics = ImprovedPhysicsPredictor()
            df['BC_Corrected'] = df.apply(
                lambda row: physics.compute_ballistic_coefficient_corrected(
                    row['BSTAR'], row['Mean_Altitude']
                ), axis=1
            )
            missing.remove('BC_Corrected')
            print("  ✓ Computed BC_Corrected")
    
    # Get unique satellites
    satellites = df['NORAD_ID'].unique()
    
    print()
    print("-" * 80)
    print("VERIFIED SATELLITES IN DATASET")
    print("-" * 80)
    for norad_id in satellites:
        name, reentry, source = VERIFIED_SATELLITES.get(norad_id, ('Unknown', 'Unknown', 'Unknown'))
        count = len(df[df['NORAD_ID'] == norad_id])
        print(f"  {norad_id}: {name:<20} | Reentry: {reentry} | Records: {count:,} | Source: {source}")
    
    print()
    print("-" * 80)
    print("EXCLUDED SATELLITES (NOT USED)")
    print("-" * 80)
    for norad_id, (name, reason) in EXCLUDED_SATELLITES.items():
        print(f"  ❌ {norad_id}: {name:<20} | Reason: {reason}")
    
    # Run LOSO
    print()
    print("=" * 80)
    print("RUNNING LOSO CROSS-VALIDATION...")
    print("=" * 80)
    
    results = []
    all_predictions = []
    
    for test_norad in satellites:
        test_name = VERIFIED_SATELLITES[test_norad][0]
        
        # Split: train on all except test satellite
        train_df = df[df['NORAD_ID'] != test_norad].copy()
        test_df = df[df['NORAD_ID'] == test_norad].copy()
        
        if len(test_df) < 10:
            print(f"⚠ Skipping {test_name}: only {len(test_df)} samples")
            continue
        
        # Prepare features
        X_train = train_df[feature_cols].values
        X_test = test_df[feature_cols].values
        
        # Target: actual lifetime
        y_train_actual = train_df['Actual_Lifetime'].values
        y_test_actual = test_df['Actual_Lifetime'].values
        
        # Physics baseline
        physics_train = train_df['Physics_Lifetime_Pred'].values
        physics_test = test_df['Physics_Lifetime_Pred'].values
        
        # ML learns residual (Actual - Physics)
        residual_train = y_train_actual - physics_train
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train Random Forest
        rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X_train_scaled, residual_train)
        
        # Predict residual and compute hybrid
        residual_pred = rf.predict(X_test_scaled)
        hybrid_pred = physics_test + residual_pred
        
        # Metrics
        mae_physics = mean_absolute_error(y_test_actual, physics_test)
        mae_hybrid = mean_absolute_error(y_test_actual, hybrid_pred)
        rmse_physics = np.sqrt(mean_squared_error(y_test_actual, physics_test))
        rmse_hybrid = np.sqrt(mean_squared_error(y_test_actual, hybrid_pred))
        
        # Handle edge case where physics might have negative predictions
        mae_physics = max(mae_physics, 0.001)
        
        improvement = (mae_physics - mae_hybrid) / mae_physics * 100
        
        # R² score
        try:
            r2 = r2_score(y_test_actual, hybrid_pred)
        except:
            r2 = 0.0
        
        results.append({
            'NORAD_ID': test_norad,
            'Satellite': test_name,
            'N_Train': len(train_df),
            'N_Test': len(test_df),
            'Physics_MAE': mae_physics,
            'Hybrid_MAE': mae_hybrid,
            'Physics_RMSE': rmse_physics,
            'Hybrid_RMSE': rmse_hybrid,
            'Improvement_%': improvement,
            'R2': r2,
            'Mean_Actual_Lifetime': np.mean(y_test_actual)
        })
        
        # Store individual predictions for analysis
        for i in range(len(test_df)):
            all_predictions.append({
                'NORAD_ID': test_norad,
                'Satellite': test_name,
                'Actual_Lifetime': y_test_actual[i],
                'Physics_Pred': physics_test[i],
                'Hybrid_Pred': hybrid_pred[i],
                'Residual_Pred': residual_pred[i],
                'Error_Physics': abs(y_test_actual[i] - physics_test[i]),
                'Error_Hybrid': abs(y_test_actual[i] - hybrid_pred[i])
            })
        
        # Print result
        status = "✅" if improvement > 50 else ("⚠️" if improvement > 0 else "❌")
        print(f"{status} {test_name:<18} | Train: {len(train_df):>6,} | Test: {len(test_df):>5,} | "
              f"Physics MAE: {mae_physics:>8.1f} d | Hybrid MAE: {mae_hybrid:>8.1f} d | Improv: {improvement:>+7.1f}%")
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    predictions_df = pd.DataFrame(all_predictions)
    
    # Calculate aggregate metrics
    print()
    print("=" * 80)
    print("LOSO CROSS-VALIDATION RESULTS")
    print("=" * 80)
    
    # Weighted average (by sample size)
    total_samples = results_df['N_Test'].sum()
    weighted_physics_mae = (results_df['Physics_MAE'] * results_df['N_Test']).sum() / total_samples
    weighted_hybrid_mae = (results_df['Hybrid_MAE'] * results_df['N_Test']).sum() / total_samples
    weighted_improvement = (weighted_physics_mae - weighted_hybrid_mae) / weighted_physics_mae * 100
    
    # Overall R² from all predictions
    overall_r2 = r2_score(predictions_df['Actual_Lifetime'], predictions_df['Hybrid_Pred'])
    
    # Simple average
    mean_physics_mae = results_df['Physics_MAE'].mean()
    mean_hybrid_mae = results_df['Hybrid_MAE'].mean()
    mean_improvement = results_df['Improvement_%'].mean()
    std_improvement = results_df['Improvement_%'].std()
    
    print()
    print("AGGREGATE PERFORMANCE (Weighted by sample size)")
    print("-" * 60)
    print(f"  Physics Baseline MAE:  {weighted_physics_mae:>10.2f} days")
    print(f"  Hybrid Model MAE:      {weighted_hybrid_mae:>10.2f} days")
    print(f"  Overall Improvement:   {weighted_improvement:>10.1f}%")
    print(f"  Overall R²:            {overall_r2:>10.4f}")
    
    print()
    print("AGGREGATE PERFORMANCE (Simple average across satellites)")
    print("-" * 60)
    print(f"  Mean Physics MAE:      {mean_physics_mae:>10.2f} days")
    print(f"  Mean Hybrid MAE:       {mean_hybrid_mae:>10.2f} days")
    print(f"  Mean Improvement:      {mean_improvement:>10.1f}% ± {std_improvement:.1f}%")
    
    print()
    print("PER-SATELLITE BREAKDOWN")
    print("-" * 100)
    print(f"{'Satellite':<18} {'N_Test':>8} {'Physics MAE':>14} {'Hybrid MAE':>14} {'Improvement':>12} {'R²':>10}")
    print("-" * 100)
    for _, row in results_df.iterrows():
        print(f"{row['Satellite']:<18} {row['N_Test']:>8,} {row['Physics_MAE']:>14.1f} {row['Hybrid_MAE']:>14.1f} {row['Improvement_%']:>+11.1f}% {row['R2']:>10.4f}")
    print("-" * 100)
    print(f"{'WEIGHTED AVG':<18} {total_samples:>8,} {weighted_physics_mae:>14.1f} {weighted_hybrid_mae:>14.1f} {weighted_improvement:>+11.1f}% {overall_r2:>10.4f}")
    
    # Compare to in-sample claims
    print()
    print("=" * 80)
    print("COMPARISON: LOSO vs IN-SAMPLE (Paper Claims)")
    print("=" * 80)
    print()
    print(f"  {'Metric':<25} {'In-Sample (Paper)':<25} {'LOSO (True Generalization)':<25}")
    print(f"  {'-'*23}   {'-'*23}   {'-'*23}")
    print(f"  {'Hybrid MAE':<25} {'11.65 days':<25} {f'{weighted_hybrid_mae:.2f} days':<25}")
    print(f"  {'Physics MAE':<25} {'2,433 days':<25} {f'{weighted_physics_mae:.2f} days':<25}")
    print(f"  {'Improvement':<25} {'99.5%':<25} {f'{weighted_improvement:.1f}%':<25}")
    print(f"  {'R²':<25} {'0.9995':<25} {f'{overall_r2:.4f}':<25}")
    
    # Interpretation
    print()
    print("=" * 80)
    print("INTERPRETATION")
    print("=" * 80)
    
    if weighted_improvement > 80:
        print("✅ EXCELLENT: Model generalizes very well to unseen satellites!")
    elif weighted_improvement > 50:
        print("⚠️  GOOD: Model shows moderate generalization, but performance varies by satellite.")
    elif weighted_improvement > 0:
        print("⚠️  FAIR: Model provides some improvement, but generalization is limited.")
    else:
        print("❌ POOR: Model does not generalize to unseen satellites.")
    
    if weighted_hybrid_mae > 100:
        print(f"\n⚠️  The LOSO MAE ({weighted_hybrid_mae:.1f} days) is significantly higher than the")
        print(f"    in-sample MAE (11.65 days), indicating the model learned satellite-specific patterns")
        print(f"    rather than generalizable physics corrections.")
    
    # Save results
    results_df.to_csv('outputs/loso_cv_results.csv', index=False)
    predictions_df.to_csv('outputs/loso_cv_predictions.csv', index=False)
    print()
    print(f"✓ Results saved to outputs/loso_cv_results.csv")
    print(f"✓ Predictions saved to outputs/loso_cv_predictions.csv")
    
    return results_df, predictions_df, weighted_improvement, weighted_hybrid_mae


if __name__ == "__main__":
    results_df, predictions_df, improvement, mae = run_loso_validation()
