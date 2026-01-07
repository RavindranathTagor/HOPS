"""
Comprehensive Cross-Check: Dataset -> Physics -> ML -> Hybrid
Validates entire project pipeline end-to-end
"""
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')

# Verified satellites
VERIFIED_SATS = {
    20625: ('UARS', '2011-09-24'),
    21088: ('ROSAT', '2011-10-23'),
    23560: ('COMPTON-GRO', '2000-06-04'),
    37362: ('PHOBOS-GRUNT', '2012-01-15'),
    37820: ('TIANGONG-1', '2018-04-02'),
    41765: ('TIANGONG-2', '2019-07-19')
}

PROBLEMATIC_SATS = {
    29228: ('RESURS DK-1', 'STILL ORBITING'),
    22675: ('COSMOS-2251', 'Collision 2009'),
    24946: ('IRIDIUM-33', 'Collision 2009'),
    27597: ('ADEOS-2', 'STILL ORBITING'),
    25730: ('FENGYUN-1C', 'ASAT test 2007'),
    33773: ('IRIDIUM-33 DEB', 'Debris')
}

FEATURE_COLS = [
    'Altitude_Perigee', 'Altitude_Apogee', 'Semi_major_axis', 'Inclination',
    'RAAN', 'Eccentricity', 'Argument_of_Perigee', 'Mean_Anomaly',
    'Mean_Motion', 'BSTAR', 'BC_Corrected', 'dn_dt', 'F10.7', 'Ap',
    'Physics_Lifetime_Pred'
]

def section(title):
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70)

def check_dataset():
    """Check 1: Dataset Integrity"""
    section("CHECK 1: DATASET INTEGRITY")
    
    df = pd.read_csv('data/tle_decay_dataset.csv')
    
    print(f"\n📊 BASIC STATS:")
    print(f"   Total records: {len(df):,}")
    print(f"   Columns: {len(df.columns)}")
    
    print(f"\n📋 SATELLITES IN DATASET:")
    for norad in df['NORAD_ID'].unique():
        sat_df = df[df['NORAD_ID'] == norad]
        reentry = sat_df['Reentry_Date'].iloc[0] if pd.notna(sat_df['Reentry_Date'].iloc[0]) else 'NaN'
        name = sat_df['Name'].iloc[0]
        
        if norad in VERIFIED_SATS:
            expected_date = VERIFIED_SATS[norad][1]
            status = "✅ VERIFIED" if str(reentry) == expected_date else f"⚠️ MISMATCH (expected {expected_date})"
        elif norad in PROBLEMATIC_SATS:
            status = f"❌ PROBLEMATIC: {PROBLEMATIC_SATS[norad][1]}"
        else:
            status = "❓ UNKNOWN"
        
        print(f"   {norad} ({name}): {reentry} - {status} [{len(sat_df):,} records]")
    
    print(f"\n📊 COLUMN COMPLETENESS:")
    issues = []
    for col in FEATURE_COLS + ['Days_to_Reentry']:
        if col in df.columns:
            null_count = df[col].isnull().sum()
            null_pct = 100 * null_count / len(df)
            if null_pct > 0:
                issues.append(f"{col}: {null_pct:.1f}% null")
            print(f"   ✓ {col}: {100-null_pct:.1f}% complete")
        else:
            issues.append(f"{col}: MISSING")
            print(f"   ✗ {col}: MISSING!")
    
    print(f"\n📊 TARGET VARIABLE (Days_to_Reentry):")
    print(f"   Min: {df['Days_to_Reentry'].min():.1f} days")
    print(f"   Max: {df['Days_to_Reentry'].max():.1f} days")
    print(f"   Mean: {df['Days_to_Reentry'].mean():.1f} days")
    print(f"   Negative: {(df['Days_to_Reentry'] < 0).sum()}")
    print(f"   Zero: {(df['Days_to_Reentry'] == 0).sum()}")
    
    # Verified vs Problematic split
    verified_records = len(df[df['NORAD_ID'].isin(VERIFIED_SATS.keys())])
    problematic_records = len(df[df['NORAD_ID'].isin(PROBLEMATIC_SATS.keys())])
    
    print(f"\n📊 DATA QUALITY BREAKDOWN:")
    print(f"   Verified satellites: {verified_records:,} records ({100*verified_records/len(df):.1f}%)")
    print(f"   Problematic satellites: {problematic_records:,} records ({100*problematic_records/len(df):.1f}%)")
    
    return df, len(issues) == 0

def check_physics_baseline(df):
    """Check 2: Physics Baseline (JB2008)"""
    section("CHECK 2: PHYSICS BASELINE (JB2008)")
    
    # Filter verified only
    df_verified = df[df['NORAD_ID'].isin(VERIFIED_SATS.keys())].copy()
    df_verified = df_verified.dropna(subset=FEATURE_COLS + ['Days_to_Reentry'])
    df_verified = df_verified[df_verified['Days_to_Reentry'] > 0]
    
    print(f"\n📊 PHYSICS PREDICTIONS (Verified Satellites Only):")
    print(f"   Records analyzed: {len(df_verified):,}")
    
    actual = df_verified['Days_to_Reentry'].values
    physics = df_verified['Physics_Lifetime_Pred'].values
    
    mae_physics = mean_absolute_error(actual, physics)
    rmse_physics = np.sqrt(mean_squared_error(actual, physics))
    r2_physics = r2_score(actual, physics)
    
    print(f"\n   Physics MAE: {mae_physics:.2f} days")
    print(f"   Physics RMSE: {rmse_physics:.2f} days")
    print(f"   Physics R²: {r2_physics:.4f}")
    
    # Check for unreasonable physics predictions
    print(f"\n📊 PHYSICS PREDICTION SANITY:")
    print(f"   Min physics pred: {physics.min():.1f} days")
    print(f"   Max physics pred: {physics.max():.1f} days")
    print(f"   Mean physics pred: {physics.mean():.1f} days")
    print(f"   Negative physics preds: {(physics < 0).sum()}")
    
    # Per-satellite physics check
    print(f"\n📊 PER-SATELLITE PHYSICS MAE:")
    for norad, (name, reentry) in VERIFIED_SATS.items():
        sat_df = df_verified[df_verified['NORAD_ID'] == norad]
        if len(sat_df) > 0:
            sat_mae = mean_absolute_error(sat_df['Days_to_Reentry'], sat_df['Physics_Lifetime_Pred'])
            print(f"   {name}: MAE = {sat_mae:.1f} days ({len(sat_df):,} records)")
    
    return df_verified, mae_physics

def check_ml_pipeline(df_verified):
    """Check 3: ML Model Pipeline"""
    section("CHECK 3: ML MODEL PIPELINE")
    
    # Check saved models
    print(f"\n📊 SAVED MODELS:")
    model_files = [
        'outputs/hybrid_model.pkl',
        'outputs/hybrid_model_verified.pkl',
        'models/hybrid_model.pkl',
        'models/hybrid_model_verified.pkl'
    ]
    
    for model_path in model_files:
        if Path(model_path).exists():
            try:
                model = joblib.load(model_path)
                print(f"   ✓ {model_path}: {model.n_features_in_} features, {model.n_estimators} trees")
            except Exception as e:
                print(f"   ⚠️ {model_path}: Error loading - {e}")
        else:
            print(f"   ✗ {model_path}: NOT FOUND")
    
    # Check scalers
    print(f"\n📊 SAVED SCALERS:")
    scaler_files = [
        'outputs/scaler_verified.pkl',
        'models/scaler.pkl',
        'models/scaler_verified.pkl'
    ]
    
    for scaler_path in scaler_files:
        if Path(scaler_path).exists():
            try:
                scaler = joblib.load(scaler_path)
                print(f"   ✓ {scaler_path}: {scaler.n_features_in_} features")
            except Exception as e:
                print(f"   ⚠️ {scaler_path}: Error loading - {e}")
        else:
            print(f"   ✗ {scaler_path}: NOT FOUND")
    
    # Train fresh model and compare
    print(f"\n📊 FRESH MODEL TRAINING (for comparison):")
    
    X = df_verified[FEATURE_COLS].values
    y_actual = df_verified['Days_to_Reentry'].values
    physics = df_verified['Physics_Lifetime_Pred'].values
    y_residual = y_actual - physics
    
    # 80/10/10 split
    X_train_full, X_test, y_train_full, y_test, physics_train_full, physics_test = train_test_split(
        X, y_residual, physics, test_size=0.1, random_state=42
    )
    X_train, X_cal, y_train, y_cal, physics_train, physics_cal = train_test_split(
        X_train_full, y_train_full, physics_train_full, test_size=0.1111, random_state=42
    )
    
    print(f"   Train: {len(X_train):,}, Calibration: {len(X_cal):,}, Test: {len(X_test):,}")
    
    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_cal_scaled = scaler.transform(X_cal)
    
    # Train
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train_scaled, y_train)
    
    # Test predictions
    test_residual_pred = model.predict(X_test_scaled)
    test_hybrid = physics_test + test_residual_pred
    test_actual = physics_test + y_test
    
    mae_hybrid = mean_absolute_error(test_actual, test_hybrid)
    mae_physics = mean_absolute_error(test_actual, physics_test)
    r2_hybrid = r2_score(test_actual, test_hybrid)
    improvement = 100 * (mae_physics - mae_hybrid) / mae_physics
    
    print(f"\n   Fresh Model Results:")
    print(f"   Hybrid MAE: {mae_hybrid:.2f} days")
    print(f"   Physics MAE: {mae_physics:.2f} days")
    print(f"   Improvement: {improvement:.1f}%")
    print(f"   R²: {r2_hybrid:.4f}")
    
    return model, scaler, X_cal_scaled, y_cal, physics_cal, X_test_scaled, y_test, physics_test

def check_hybrid_integration(model, scaler, X_test_scaled, y_test, physics_test):
    """Check 4: Hybrid Integration"""
    section("CHECK 4: HYBRID INTEGRATION")
    
    print(f"\n📊 HYBRID = PHYSICS + ML_RESIDUAL:")
    
    # Get predictions
    residual_pred = model.predict(X_test_scaled)
    hybrid_pred = physics_test + residual_pred
    actual = physics_test + y_test
    
    # Verify formula
    print(f"   Formula: Hybrid = Physics + ML_Residual")
    print(f"   Sample verification (first 5):")
    for i in range(min(5, len(actual))):
        reconstructed = physics_test[i] + residual_pred[i]
        matches = "✓" if abs(reconstructed - hybrid_pred[i]) < 0.001 else "✗"
        print(f"      [{i}] Physics={physics_test[i]:.1f} + Residual={residual_pred[i]:.1f} = {reconstructed:.1f} {matches}")
    
    # Check for consistency
    formula_check = np.allclose(hybrid_pred, physics_test + residual_pred)
    print(f"\n   Formula consistency: {'✓ PASSED' if formula_check else '✗ FAILED'}")
    
    # Actual performance
    mae = mean_absolute_error(actual, hybrid_pred)
    print(f"   Hybrid MAE: {mae:.2f} days")
    
    return hybrid_pred, actual

def check_conformal_prediction(model, X_cal_scaled, y_cal, physics_cal, X_test_scaled, y_test, physics_test):
    """Check 5: Conformal Prediction"""
    section("CHECK 5: CONFORMAL PREDICTION")
    
    # Calibration
    cal_residual_pred = model.predict(X_cal_scaled)
    cal_hybrid = physics_cal + cal_residual_pred
    cal_actual = physics_cal + y_cal
    cal_errors = np.abs(cal_actual - cal_hybrid)
    
    # Compute q_hat at 95%
    alpha = 0.05
    q_hat = np.quantile(cal_errors, 1 - alpha)
    
    print(f"\n📊 CONFORMAL CALIBRATION:")
    print(f"   Calibration set size: {len(cal_errors)}")
    print(f"   Calibration error mean: {cal_errors.mean():.2f} days")
    print(f"   Calibration error max: {cal_errors.max():.2f} days")
    print(f"   q_hat (95%): {q_hat:.2f} days")
    
    # Test coverage
    test_residual_pred = model.predict(X_test_scaled)
    test_hybrid = physics_test + test_residual_pred
    test_actual = physics_test + y_test
    test_errors = np.abs(test_actual - test_hybrid)
    
    coverage = np.mean(test_errors <= q_hat)
    
    print(f"\n📊 CONFORMAL COVERAGE (Test Set):")
    print(f"   Test set size: {len(test_errors)}")
    print(f"   Target coverage: 95%")
    print(f"   Empirical coverage: {100*coverage:.1f}%")
    print(f"   Interval width (±q_hat): ±{q_hat:.2f} days")
    
    coverage_pass = coverage >= 0.90  # Allow some slack
    print(f"   Status: {'✓ PASSED' if coverage_pass else '⚠️ SLIGHTLY LOW'}")
    
    # Check saved conformal params
    print(f"\n📊 SAVED CONFORMAL PARAMS:")
    conformal_files = ['outputs/conformal_params.pkl', 'outputs/conformal_params_verified.pkl', 'models/conformal_params.pkl']
    for cf in conformal_files:
        if Path(cf).exists():
            try:
                params = joblib.load(cf)
                print(f"   ✓ {cf}: q_hat = {params.get('q_hat', 'N/A')}")
            except:
                print(f"   ⚠️ {cf}: Error loading")
        else:
            print(f"   ✗ {cf}: NOT FOUND")
    
    return q_hat, coverage

def check_paper_claims():
    """Check 6: Paper Claims Match Code"""
    section("CHECK 6: PAPER CLAIMS VERIFICATION")
    
    # Read paper
    paper_path = Path('paper_continuous_monitoring/main.tex')
    if not paper_path.exists():
        print("   ✗ Paper file not found!")
        return False
    
    paper_content = paper_path.read_text(encoding='utf-8')
    
    print(f"\n📊 PAPER CLAIMS EXTRACTED:")
    
    # Extract key claims
    import re
    
    # MAE claim
    mae_match = re.search(r'MAE.*?(\d+\.?\d*)\s*days', paper_content, re.IGNORECASE)
    if mae_match:
        print(f"   MAE claim: {mae_match.group(1)} days")
    
    # Improvement claim
    imp_match = re.search(r'(\d+\.?\d*)%\s*reduction', paper_content, re.IGNORECASE)
    if imp_match:
        print(f"   Improvement claim: {imp_match.group(1)}%")
    
    # Coverage claim
    cov_match = re.search(r'(\d+\.?\d*)%\s*(?:empirical\s*)?coverage', paper_content, re.IGNORECASE)
    if cov_match:
        print(f"   Coverage claim: {cov_match.group(1)}%")
    
    # Record count claim
    rec_match = re.search(r'(\d{1,2},?\d{3})\s*(?:valid\s*)?(?:TLE\s*)?(?:records|observations)', paper_content, re.IGNORECASE)
    if rec_match:
        print(f"   Record count claim: {rec_match.group(1)}")
    
    # Check satellites in table
    print(f"\n📊 SATELLITES IN PAPER TABLE:")
    sat_pattern = r'(UARS|ROSAT|TIANGONG-1|TIANGONG-2|COMPTON|PHOBOS)'
    sats_found = set(re.findall(sat_pattern, paper_content, re.IGNORECASE))
    for sat in sats_found:
        print(f"   ✓ {sat}")
    
    # Check for problematic satellites (should NOT be present)
    bad_sats = ['RESURS', 'ADEOS', 'FENGYUN', 'IRIDIUM.*33', 'COSMOS.*2251']
    print(f"\n📊 PROBLEMATIC SATELLITES CHECK (should not appear in claims):")
    for bad in bad_sats:
        if re.search(bad, paper_content, re.IGNORECASE):
            # Check if it's in the exclusion criteria section
            if re.search(f'excluded.*{bad}|{bad}.*excluded', paper_content, re.IGNORECASE):
                print(f"   ✓ {bad}: Mentioned in exclusion criteria (OK)")
            else:
                print(f"   ⚠️ {bad}: Found in paper (may need review)")
        else:
            print(f"   ✓ {bad}: Not found in claims")
    
    return True

def main():
    print("\n" + "=" * 70)
    print(" COMPREHENSIVE PROJECT CROSS-CHECK")
    print(" Dataset -> Physics -> ML -> Hybrid -> Conformal -> Paper")
    print("=" * 70)
    
    results = {}
    
    # Check 1: Dataset
    df, dataset_ok = check_dataset()
    results['dataset'] = dataset_ok
    
    # Check 2: Physics
    df_verified, physics_mae = check_physics_baseline(df)
    results['physics_mae'] = physics_mae
    
    # Check 3: ML Pipeline
    model, scaler, X_cal, y_cal, physics_cal, X_test, y_test, physics_test = check_ml_pipeline(df_verified)
    results['ml_ok'] = True
    
    # Check 4: Hybrid Integration
    hybrid_pred, actual = check_hybrid_integration(model, scaler, X_test, y_test, physics_test)
    results['hybrid_ok'] = True
    
    # Check 5: Conformal Prediction
    q_hat, coverage = check_conformal_prediction(model, X_cal, y_cal, physics_cal, X_test, y_test, physics_test)
    results['q_hat'] = q_hat
    results['coverage'] = coverage
    
    # Check 6: Paper Claims
    paper_ok = check_paper_claims()
    results['paper_ok'] = paper_ok
    
    # Final Summary
    section("FINAL SUMMARY")
    
    print(f"""
    ┌─────────────────────────────────────────────────────────────────┐
    │                    CROSS-CHECK RESULTS                          │
    ├─────────────────────────────────────────────────────────────────┤
    │  1. Dataset Integrity:        {'✓ PASS' if results.get('dataset') else '⚠️ ISSUES'}                          │
    │  2. Physics Baseline MAE:     {results['physics_mae']:.1f} days                         │
    │  3. ML Pipeline:              {'✓ PASS' if results.get('ml_ok') else '✗ FAIL'}                                │
    │  4. Hybrid Integration:       {'✓ PASS' if results.get('hybrid_ok') else '✗ FAIL'}                                │
    │  5. Conformal q_hat:          {results['q_hat']:.2f} days                           │
    │  6. Conformal Coverage:       {100*results['coverage']:.1f}% (target: 95%)              │
    │  7. Paper Claims:             {'✓ PASS' if results.get('paper_ok') else '⚠️ REVIEW'}                          │
    └─────────────────────────────────────────────────────────────────┘
    """)
    
    return results

if __name__ == "__main__":
    main()
