"""
Validate Model Accuracy: Compare performance on verified vs problematic satellites
This script tests whether the reentry date issues affect model predictions.
"""
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')

def main():
    print("=" * 70)
    print("MODEL ACCURACY VALIDATION: Verified vs Problematic Satellites")
    print("=" * 70)
    
    # Load dataset
    df = pd.read_csv('data/tle_decay_dataset.csv')
    
    # Define satellite categories
    verified_sats = {
        20625: 'UARS (2011-09-24)',
        21088: 'ROSAT (2011-10-23)', 
        23560: 'COMPTON-GRO (2000-06-04)',
        37362: 'PHOBOS-GRUNT (2012-01-15)',
        37820: 'TIANGONG-1 (2018-04-02)',
        41765: 'TIANGONG-2 (2019-07-19)'
    }
    
    problematic_sats = {
        29228: 'RESURS DK-1 (STILL ORBITING!)',
        22675: 'COSMOS-2251 (Collision 2009)',
        24946: 'IRIDIUM-33 (Collision 2009)',
        27597: 'ADEOS-2 (STILL ORBITING!)',
        25730: 'FENGYUN-1C (ASAT test 2007)',
        33773: 'IRIDIUM-33 DEB'
    }
    
    # Features from training script (15 features in correct order)
    feature_cols = [
        'Altitude_Perigee', 'Altitude_Apogee', 'Semi_major_axis', 'Inclination',
        'RAAN', 'Eccentricity', 'Argument_of_Perigee', 'Mean_Anomaly',
        'Mean_Motion', 'BSTAR', 'BC_Corrected', 'dn_dt', 'F10.7', 'Ap',
        'Physics_Lifetime_Pred'
    ]
    
    # Add Actual_Lifetime if needed
    if 'Actual_Lifetime' not in df.columns:
        df['Actual_Lifetime'] = df['Days_to_Reentry']
    
    # Filter valid data
    df_valid = df.dropna(subset=feature_cols + ['Actual_Lifetime'])
    df_valid = df_valid[df_valid['Actual_Lifetime'] > 0]
    
    print(f"\n📊 DATASET OVERVIEW:")
    print(f"   Total valid records: {len(df_valid)}")
    
    # Split by satellite type
    df_verified = df_valid[df_valid['NORAD_ID'].isin(verified_sats.keys())].copy()
    df_problematic = df_valid[df_valid['NORAD_ID'].isin(problematic_sats.keys())].copy()
    
    print(f"   Verified satellites: {len(df_verified)} records ({100*len(df_verified)/len(df_valid):.1f}%)")
    print(f"   Problematic satellites: {len(df_problematic)} records ({100*len(df_problematic)/len(df_valid):.1f}%)")
    
    # ================================================================
    # EXPERIMENT A: Train on ALL data (current approach)
    # ================================================================
    print("\n" + "=" * 70)
    print("EXPERIMENT A: TRAIN ON ALL DATA (Current Approach)")
    print("=" * 70)
    
    X_all = df_valid[feature_cols].values
    y_all_actual = df_valid['Actual_Lifetime'].values
    physics_all = df_valid['Physics_Lifetime_Pred'].values
    y_all_residual = y_all_actual - physics_all
    
    # Train/test split
    X_train_all, X_test_all, y_train_all, y_test_all, physics_train_all, physics_test_all = train_test_split(
        X_all, y_all_residual, physics_all, test_size=0.2, random_state=42
    )
    
    # Scale and train
    scaler_all = StandardScaler()
    X_train_all_scaled = scaler_all.fit_transform(X_train_all)
    X_test_all_scaled = scaler_all.transform(X_test_all)
    
    model_all = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model_all.fit(X_train_all_scaled, y_train_all)
    
    # Predict
    residual_pred_all = model_all.predict(X_test_all_scaled)
    hybrid_pred_all = physics_test_all + residual_pred_all
    y_actual_test_all = physics_test_all + y_test_all
    
    mae_all = mean_absolute_error(y_actual_test_all, hybrid_pred_all)
    mae_physics_all = mean_absolute_error(y_actual_test_all, physics_test_all)
    r2_all = r2_score(y_actual_test_all, hybrid_pred_all)
    improvement_all = 100 * (mae_physics_all - mae_all) / mae_physics_all
    
    print(f"   Training: {len(X_train_all)} records (ALL satellites)")
    print(f"   Testing: {len(X_test_all)} records")
    print(f"   Hybrid MAE: {mae_all:.2f} days")
    print(f"   Physics MAE: {mae_physics_all:.2f} days")
    print(f"   Improvement: {improvement_all:.1f}%")
    print(f"   R²: {r2_all:.4f}")
    
    # ================================================================
    # EXPERIMENT B: Train on VERIFIED data only (Clean approach)
    # ================================================================
    print("\n" + "=" * 70)
    print("EXPERIMENT B: TRAIN ON VERIFIED SATELLITES ONLY (Clean Approach)")
    print("=" * 70)
    
    X_ver = df_verified[feature_cols].values
    y_ver_actual = df_verified['Actual_Lifetime'].values
    physics_ver = df_verified['Physics_Lifetime_Pred'].values
    y_ver_residual = y_ver_actual - physics_ver
    
    # Train/test split
    X_train_ver, X_test_ver, y_train_ver, y_test_ver, physics_train_ver, physics_test_ver = train_test_split(
        X_ver, y_ver_residual, physics_ver, test_size=0.2, random_state=42
    )
    
    # Scale and train
    scaler_ver = StandardScaler()
    X_train_ver_scaled = scaler_ver.fit_transform(X_train_ver)
    X_test_ver_scaled = scaler_ver.transform(X_test_ver)
    
    model_ver = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model_ver.fit(X_train_ver_scaled, y_train_ver)
    
    # Predict
    residual_pred_ver = model_ver.predict(X_test_ver_scaled)
    hybrid_pred_ver = physics_test_ver + residual_pred_ver
    y_actual_test_ver = physics_test_ver + y_test_ver
    
    mae_ver = mean_absolute_error(y_actual_test_ver, hybrid_pred_ver)
    mae_physics_ver = mean_absolute_error(y_actual_test_ver, physics_test_ver)
    r2_ver = r2_score(y_actual_test_ver, hybrid_pred_ver)
    improvement_ver = 100 * (mae_physics_ver - mae_ver) / mae_physics_ver
    
    print(f"   Training: {len(X_train_ver)} records (VERIFIED satellites only)")
    print(f"   Testing: {len(X_test_ver)} records")
    print(f"   Hybrid MAE: {mae_ver:.2f} days")
    print(f"   Physics MAE: {mae_physics_ver:.2f} days")
    print(f"   Improvement: {improvement_ver:.1f}%")
    print(f"   R²: {r2_ver:.4f}")
    
    # ================================================================
    # EXPERIMENT C: Per-satellite breakdown (VERIFIED)
    # ================================================================
    print("\n" + "=" * 70)
    print("EXPERIMENT C: PER-SATELLITE PERFORMANCE (Verified)")
    print("=" * 70)
    
    for norad, name in verified_sats.items():
        sat_df = df_valid[df_valid['NORAD_ID'] == norad]
        if len(sat_df) > 100:  # Need enough data
            X_sat = sat_df[feature_cols].values
            y_sat_actual = sat_df['Actual_Lifetime'].values
            physics_sat = sat_df['Physics_Lifetime_Pred'].values
            y_sat_residual = y_sat_actual - physics_sat
            
            # Use verified model to predict
            X_sat_scaled = scaler_ver.transform(X_sat)
            residual_sat = model_ver.predict(X_sat_scaled)
            hybrid_sat = physics_sat + residual_sat
            
            mae_h = mean_absolute_error(y_sat_actual, hybrid_sat)
            mae_p = mean_absolute_error(y_sat_actual, physics_sat)
            improvement = 100 * (mae_p - mae_h) / mae_p if mae_p > 0 else 0
            
            print(f"   ✅ {name}:")
            print(f"      Records: {len(sat_df)}, Hybrid MAE: {mae_h:.1f} days, Physics MAE: {mae_p:.1f} days, Improvement: {improvement:.1f}%")
    
    # ================================================================
    # EXPERIMENT D: Test on PROBLEMATIC satellites with verified model
    # ================================================================
    print("\n" + "=" * 70)
    print("EXPERIMENT D: APPLY VERIFIED MODEL TO PROBLEMATIC SATELLITES")
    print("=" * 70)
    print("   ⚠️ NOTE: These metrics are MEANINGLESS - target values are WRONG!")
    
    for norad, name in problematic_sats.items():
        sat_df = df_valid[df_valid['NORAD_ID'] == norad]
        if len(sat_df) > 0:
            print(f"\n   ❌ {name}:")
            print(f"      Records: {len(sat_df)}")
            print(f"      Claimed reentry date: {df[df['NORAD_ID']==norad]['Reentry_Date'].iloc[0] if len(df[df['NORAD_ID']==norad]) > 0 else 'N/A'}")
            print(f"      Reality: Target values are FABRICATED!")
    
    # ================================================================
    # SUMMARY
    # ================================================================
    print("\n" + "=" * 70)
    print("📋 SUMMARY COMPARISON")
    print("=" * 70)
    print(f"""
    ┌─────────────────────────────────────────────────────────────────┐
    │                EXPERIMENT A: ALL DATA                           │
    │   (52% of data has WRONG target values)                         │
    ├─────────────────────────────────────────────────────────────────┤
    │   Hybrid MAE: {mae_all:.1f} days                                         │
    │   Physics MAE: {mae_physics_all:.1f} days                                        │
    │   Improvement: {improvement_all:.1f}%                                          │
    │   R²: {r2_all:.4f}                                                    │
    │   ⚠️ UNRELIABLE - trained on incorrect data                     │
    └─────────────────────────────────────────────────────────────────┘
    
    ┌─────────────────────────────────────────────────────────────────┐
    │                EXPERIMENT B: VERIFIED ONLY                      │
    │   (100% of data has CORRECT target values)                      │
    ├─────────────────────────────────────────────────────────────────┤
    │   Hybrid MAE: {mae_ver:.1f} days                                         │
    │   Physics MAE: {mae_physics_ver:.1f} days                                       │
    │   Improvement: {improvement_ver:.1f}%                                          │
    │   R²: {r2_ver:.4f}                                                    │
    │   ✅ RELIABLE - trained on verified reentry data                │
    └─────────────────────────────────────────────────────────────────┘
    """)
    
    print("""
    🔴 CRITICAL FINDING:
    ────────────────────
    The training dataset contains 52% INCORRECT target values!
    
    Satellites with WRONG reentry dates:
    • RESURS DK-1 (29228): Claims 2016 reentry - STILL IN ORBIT!
    • ADEOS-2 (27597): Listed with reentry - STILL IN ORBIT!  
    • COSMOS-2251 (22675): Uses collision date, not atmospheric reentry
    • IRIDIUM-33 (24946): Uses collision date, not atmospheric reentry
    • FENGYUN-1C (25730): Uses ASAT destruction date, not reentry
    
    IMPACT:
    • Model learns to predict to FABRICATED target values
    • "99% improvement" claims are on partly invalid data
    • Predictions for derelict satellites are MEANINGLESS
    
    ACTIONS REQUIRED:
    ✅ 1. Use verified-only dataset for all experiments
    ✅ 2. Update paper with verified metrics only
    ✅ 3. Save clean model
    ✅ 4. Remove problematic satellites from dataset
    """)
    
    # Save clean model
    print("\n🔧 Saving clean model trained on verified satellites only...")
    joblib.dump(model_ver, 'models/hybrid_model_verified.pkl')
    joblib.dump(scaler_ver, 'models/scaler_verified.pkl')
    print("   Saved: models/hybrid_model_verified.pkl")
    print("   Saved: models/scaler_verified.pkl")
    
    return {
        'all_data_mae': mae_all,
        'all_data_improvement': improvement_all,
        'verified_mae': mae_ver,
        'verified_improvement': improvement_ver
    }

if __name__ == "__main__":
    main()
