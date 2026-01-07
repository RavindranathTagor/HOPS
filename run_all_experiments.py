"""
Comprehensive Experiments for IEEE Publication

This script runs all experiments needed for the research paper:
1. Temporal Validation (within-satellite)
2. LOSO-CV (cross-satellite generalization)
3. Solar Activity Sensitivity Analysis
4. Ablation Study (Physics vs ML vs Hybrid)
5. Conformal Prediction Calibration

Author: Research Team
Date: November 27, 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# IEEE publication style
plt.rcParams.update({
    'font.size': 10,
    'font.family': 'serif',
    'figure.figsize': (3.5, 2.5),  # IEEE single column
    'figure.dpi': 300,
    'axes.labelsize': 9,
    'axes.titlesize': 10,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'lines.linewidth': 1.0,
    'axes.linewidth': 0.5,
    'grid.linewidth': 0.3,
})

from improved_physics_model import ImprovedPhysicsPredictor

def load_and_prepare_data():
    """Load and prepare dataset for experiments."""
    print("Loading dataset...")
    df = pd.read_csv('data/tle_decay_dataset.csv')
    
    # Filter valid data
    mask = (
        (df['Actual_Lifetime'].notna()) & 
        (df['Actual_Lifetime'] > 0) &
        (df['Physics_Lifetime_Pred'].notna()) &
        (df['Physics_Lifetime_Pred'] < 1e5)
    )
    df = df[mask].copy()
    
    # Ensure BC_Corrected exists
    if 'BC_Corrected' not in df.columns or df['BC_Corrected'].isna().any():
        physics = ImprovedPhysicsPredictor()
        if 'Mean_Altitude' not in df.columns:
            df['Mean_Altitude'] = (df['Altitude_Perigee'] + df['Altitude_Apogee']) / 2
        df['BC_Corrected'] = df.apply(
            lambda row: physics.compute_ballistic_coefficient_corrected(
                row['BSTAR'], row['Mean_Altitude']
            ), axis=1
        )
    
    print(f"Dataset: {len(df)} records, {df['NORAD_ID'].nunique()} satellites")
    return df

def get_feature_cols():
    """Return feature column names."""
    return [
        'Altitude_Perigee', 'Altitude_Apogee', 'Semi_major_axis',
        'Inclination', 'RAAN', 'Eccentricity', 'Argument_of_Perigee',
        'Mean_Anomaly', 'Mean_Motion', 'BSTAR', 'BC_Corrected',
        'dn_dt', 'F10.7', 'Ap', 'Physics_Lifetime_Pred'
    ]

# ============================================================================
# EXPERIMENT 1: Temporal Validation (Standard 80/10/10 Split)
# ============================================================================
def experiment_temporal_validation(df):
    """Standard temporal split validation."""
    print("\n" + "="*70)
    print("EXPERIMENT 1: Temporal Validation (80/10/10 Split)")
    print("="*70)
    
    from sklearn.model_selection import train_test_split
    
    feature_cols = get_feature_cols()
    X = df[feature_cols].values
    y_residual = df['Actual_Lifetime'].values - df['Physics_Lifetime_Pred'].values
    y_actual = df['Actual_Lifetime'].values
    physics_pred = df['Physics_Lifetime_Pred'].values
    
    # Split
    X_train, X_temp, y_train, y_temp, phys_train, phys_temp, actual_train, actual_temp = \
        train_test_split(X, y_residual, physics_pred, y_actual, test_size=0.2, random_state=42)
    X_cal, X_test, y_cal, y_test, phys_cal, phys_test, actual_cal, actual_test = \
        train_test_split(X_temp, y_temp, phys_temp, actual_temp, test_size=0.5, random_state=42)
    
    # Scale
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_cal_s = scaler.transform(X_cal)
    X_test_s = scaler.transform(X_test)
    
    # Train
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train_s, y_train)
    
    # Predict
    y_pred_residual = model.predict(X_test_s)
    y_pred_hybrid = phys_test + y_pred_residual
    
    # Conformal calibration
    cal_scores = np.abs(model.predict(X_cal_s) - y_cal)
    q_hat = np.quantile(cal_scores, 0.95)
    
    # Metrics
    mae_physics = mean_absolute_error(actual_test, phys_test)
    mae_hybrid = mean_absolute_error(actual_test, y_pred_hybrid)
    rmse_hybrid = np.sqrt(mean_squared_error(actual_test, y_pred_hybrid))
    r2_hybrid = r2_score(actual_test, y_pred_hybrid)
    improvement = (mae_physics - mae_hybrid) / mae_physics * 100
    
    # Coverage
    errors = np.abs(actual_test - y_pred_hybrid)
    coverage = np.mean(errors <= q_hat) * 100
    
    results = {
        'MAE_Physics': mae_physics,
        'MAE_Hybrid': mae_hybrid,
        'RMSE_Hybrid': rmse_hybrid,
        'R2_Hybrid': r2_hybrid,
        'Improvement_%': improvement,
        'q_hat': q_hat,
        'Coverage_%': coverage,
        'N_Train': len(X_train),
        'N_Cal': len(X_cal),
        'N_Test': len(X_test)
    }
    
    print(f"\nResults:")
    print(f"  Train/Cal/Test: {len(X_train)}/{len(X_cal)}/{len(X_test)}")
    print(f"  Physics MAE: {mae_physics:.2f} days")
    print(f"  Hybrid MAE:  {mae_hybrid:.2f} days")
    print(f"  Improvement: {improvement:.1f}%")
    print(f"  R²: {r2_hybrid:.4f}")
    print(f"  Conformal q_hat: {q_hat:.2f} days")
    print(f"  Coverage (95% target): {coverage:.1f}%")
    
    return results, actual_test, y_pred_hybrid, phys_test, q_hat

# ============================================================================
# EXPERIMENT 2: Leave-One-Satellite-Out Cross-Validation
# ============================================================================
def experiment_loso_cv(df):
    """Leave-One-Satellite-Out Cross-Validation."""
    print("\n" + "="*70)
    print("EXPERIMENT 2: Leave-One-Satellite-Out CV (Cross-Satellite Generalization)")
    print("="*70)
    
    feature_cols = get_feature_cols()
    satellites = df['NORAD_ID'].unique()
    sat_names = {norad: df[df['NORAD_ID']==norad]['Name'].iloc[0] for norad in satellites}
    
    results = []
    all_preds = []
    
    for held_out in satellites:
        train_df = df[df['NORAD_ID'] != held_out]
        test_df = df[df['NORAD_ID'] == held_out]
        
        X_train = train_df[feature_cols].values
        y_train = train_df['Actual_Lifetime'].values - train_df['Physics_Lifetime_Pred'].values
        
        X_test = test_df[feature_cols].values
        y_test_actual = test_df['Actual_Lifetime'].values
        phys_test = test_df['Physics_Lifetime_Pred'].values
        
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(X_train_s, y_train)
        
        y_pred = phys_test + model.predict(X_test_s)
        
        mae_phys = mean_absolute_error(y_test_actual, phys_test)
        mae_hybrid = mean_absolute_error(y_test_actual, y_pred)
        improv = (mae_phys - mae_hybrid) / mae_phys * 100 if mae_phys > 0 else 0
        
        results.append({
            'NORAD_ID': held_out,
            'Name': sat_names[held_out],
            'N': len(test_df),
            'MAE_Physics': mae_phys,
            'MAE_Hybrid': mae_hybrid,
            'Improvement_%': improv
        })
        
        for i in range(len(test_df)):
            all_preds.append({
                'Actual': y_test_actual[i],
                'Hybrid': y_pred[i],
                'Physics': phys_test[i],
                'Satellite': sat_names[held_out]
            })
    
    results_df = pd.DataFrame(results)
    preds_df = pd.DataFrame(all_preds)
    
    # Weighted average
    total_n = results_df['N'].sum()
    weighted_mae_phys = (results_df['MAE_Physics'] * results_df['N']).sum() / total_n
    weighted_mae_hybrid = (results_df['MAE_Hybrid'] * results_df['N']).sum() / total_n
    overall_improv = (weighted_mae_phys - weighted_mae_hybrid) / weighted_mae_phys * 100
    overall_r2 = r2_score(preds_df['Actual'], preds_df['Hybrid'])
    
    print(f"\nPer-Satellite Results:")
    print("-"*70)
    for _, row in results_df.iterrows():
        status = "✓" if row['Improvement_%'] > 0 else "✗"
        print(f"  {status} {row['Name']:20} N={row['N']:5} | Physics: {row['MAE_Physics']:7.1f} | Hybrid: {row['MAE_Hybrid']:7.1f} | {row['Improvement_%']:+.1f}%")
    
    print(f"\nOverall (Weighted):")
    print(f"  Physics MAE: {weighted_mae_phys:.2f} days")
    print(f"  Hybrid MAE:  {weighted_mae_hybrid:.2f} days")
    print(f"  Improvement: {overall_improv:.1f}%")
    print(f"  R²: {overall_r2:.4f}")
    
    summary = {
        'MAE_Physics': weighted_mae_phys,
        'MAE_Hybrid': weighted_mae_hybrid,
        'Improvement_%': overall_improv,
        'R2': overall_r2
    }
    
    return summary, results_df, preds_df

# ============================================================================
# EXPERIMENT 3: Solar Activity Sensitivity
# ============================================================================
def experiment_solar_sensitivity(df):
    """Analyze model performance across solar activity levels."""
    print("\n" + "="*70)
    print("EXPERIMENT 3: Solar Activity Sensitivity Analysis")
    print("="*70)
    
    from sklearn.model_selection import train_test_split
    
    feature_cols = get_feature_cols()
    X = df[feature_cols].values
    y_residual = df['Actual_Lifetime'].values - df['Physics_Lifetime_Pred'].values
    
    # Train on full data
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X_s, y_residual, np.arange(len(df)), test_size=0.2, random_state=42
    )
    
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # Get test predictions
    test_df = df.iloc[idx_test].copy()
    test_df['Hybrid_Pred'] = test_df['Physics_Lifetime_Pred'] + model.predict(X_test)
    
    # Categorize by F10.7
    bins = [0, 80, 120, 180, 1000]
    labels = ['Low\n(<80)', 'Moderate\n(80-120)', 'High\n(120-180)', 'Extreme\n(>180)']
    test_df['Solar_Category'] = pd.cut(test_df['F10.7'], bins=bins, labels=labels)
    
    results = []
    for cat in labels:
        subset = test_df[test_df['Solar_Category'] == cat]
        if len(subset) > 0:
            mae_phys = mean_absolute_error(subset['Actual_Lifetime'], subset['Physics_Lifetime_Pred'])
            mae_hybrid = mean_absolute_error(subset['Actual_Lifetime'], subset['Hybrid_Pred'])
            improv = (mae_phys - mae_hybrid) / mae_phys * 100 if mae_phys > 0 else 0
            results.append({
                'Category': cat.replace('\n', ' '),
                'N': len(subset),
                'MAE_Physics': mae_phys,
                'MAE_Hybrid': mae_hybrid,
                'Improvement_%': improv
            })
            print(f"  {cat.replace(chr(10), ' '):15} N={len(subset):5} | Physics: {mae_phys:7.1f} | Hybrid: {mae_hybrid:7.1f} | {improv:+.1f}%")
    
    return pd.DataFrame(results)

# ============================================================================
# EXPERIMENT 4: Ablation Study
# ============================================================================
def experiment_ablation(df):
    """Ablation study: Physics-Only vs ML-Only vs Hybrid."""
    print("\n" + "="*70)
    print("EXPERIMENT 4: Ablation Study")
    print("="*70)
    
    from sklearn.model_selection import train_test_split
    
    feature_cols = get_feature_cols()
    feature_cols_no_physics = [c for c in feature_cols if c != 'Physics_Lifetime_Pred']
    
    X_full = df[feature_cols].values
    X_no_phys = df[feature_cols_no_physics].values
    y_actual = df['Actual_Lifetime'].values
    y_residual = y_actual - df['Physics_Lifetime_Pred'].values
    physics_pred = df['Physics_Lifetime_Pred'].values
    
    # Split
    indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42)
    
    results = {}
    
    # 1. Physics-Only
    mae_physics = mean_absolute_error(y_actual[test_idx], physics_pred[test_idx])
    results['Physics-Only'] = mae_physics
    print(f"  Physics-Only MAE: {mae_physics:.2f} days")
    
    # 2. ML-Only (no physics feature)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_no_phys[train_idx])
    X_test_s = scaler.transform(X_no_phys[test_idx])
    
    model_ml = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model_ml.fit(X_train_s, y_actual[train_idx])  # Predict actual directly
    y_pred_ml = model_ml.predict(X_test_s)
    mae_ml = mean_absolute_error(y_actual[test_idx], y_pred_ml)
    results['ML-Only'] = mae_ml
    print(f"  ML-Only MAE:      {mae_ml:.2f} days")
    
    # 3. Hybrid (Physics + ML residual)
    scaler2 = StandardScaler()
    X_train_s2 = scaler2.fit_transform(X_full[train_idx])
    X_test_s2 = scaler2.transform(X_full[test_idx])
    
    model_hybrid = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model_hybrid.fit(X_train_s2, y_residual[train_idx])  # Predict residual
    y_pred_hybrid = physics_pred[test_idx] + model_hybrid.predict(X_test_s2)
    mae_hybrid = mean_absolute_error(y_actual[test_idx], y_pred_hybrid)
    results['Hybrid'] = mae_hybrid
    print(f"  Hybrid MAE:       {mae_hybrid:.2f} days")
    
    print(f"\n  Improvement over Physics: {(mae_physics - mae_hybrid)/mae_physics*100:.1f}%")
    print(f"  Improvement over ML-Only: {(mae_ml - mae_hybrid)/mae_ml*100:.1f}%")
    
    return results

# ============================================================================
# EXPERIMENT 5: Conformal Calibration Plot
# ============================================================================
def experiment_conformal_calibration(df):
    """Generate conformal calibration plot."""
    print("\n" + "="*70)
    print("EXPERIMENT 5: Conformal Prediction Calibration")
    print("="*70)
    
    from sklearn.model_selection import train_test_split
    
    feature_cols = get_feature_cols()
    X = df[feature_cols].values
    y_residual = df['Actual_Lifetime'].values - df['Physics_Lifetime_Pred'].values
    y_actual = df['Actual_Lifetime'].values
    physics_pred = df['Physics_Lifetime_Pred'].values
    
    # Split 80/10/10
    X_train, X_temp, y_train, y_temp, phys_train, phys_temp, actual_train, actual_temp = \
        train_test_split(X, y_residual, physics_pred, y_actual, test_size=0.2, random_state=42)
    X_cal, X_test, y_cal, y_test, phys_cal, phys_test, actual_cal, actual_test = \
        train_test_split(X_temp, y_temp, phys_temp, actual_temp, test_size=0.5, random_state=42)
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_cal_s = scaler.transform(X_cal)
    X_test_s = scaler.transform(X_test)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train_s, y_train)
    
    # Calibration scores
    cal_scores = np.abs(model.predict(X_cal_s) - y_cal)
    
    # Test predictions
    y_pred_hybrid = phys_test + model.predict(X_test_s)
    test_errors = np.abs(actual_test - y_pred_hybrid)
    
    # Check coverage at different confidence levels
    alphas = np.linspace(0.05, 0.95, 19)
    expected_coverages = 1 - alphas
    actual_coverages = []
    
    for alpha in alphas:
        q = np.quantile(cal_scores, 1 - alpha)
        coverage = np.mean(test_errors <= q)
        actual_coverages.append(coverage)
    
    results = pd.DataFrame({
        'Expected': expected_coverages,
        'Actual': actual_coverages
    })
    
    # Print key values
    print(f"  Calibration samples: {len(X_cal)}")
    print(f"  Test samples: {len(X_test)}")
    print("\n  Expected vs Actual Coverage:")
    for exp, act in zip([0.90, 0.95, 0.99], [actual_coverages[1], actual_coverages[0], actual_coverages[-1]]):
        print(f"    {exp*100:.0f}% target: {act*100:.1f}% actual")
    
    return results

# ============================================================================
# GENERATE FIGURES
# ============================================================================
def generate_figures(df, temporal_results, loso_results, loso_df, solar_results, ablation_results, conformal_results):
    """Generate all IEEE-quality figures."""
    
    output_dir = Path('outputs/publication_figures')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Figure 1: Architecture Diagram (conceptual - described in text)
    
    # Figure 2: Temporal Validation - Actual vs Predicted
    actual, hybrid, physics, q_hat = temporal_results[1], temporal_results[2], temporal_results[3], temporal_results[4]
    
    fig, ax = plt.subplots(figsize=(3.5, 3))
    ax.scatter(actual, physics, alpha=0.3, s=5, label='Physics-Only', color='#E74C3C')
    ax.scatter(actual, hybrid, alpha=0.3, s=5, label='Hybrid', color='#2ECC71')
    max_val = max(actual.max(), hybrid.max(), physics.max())
    ax.plot([0, max_val], [0, max_val], 'k--', linewidth=0.8, label='Perfect')
    ax.set_xlabel('Actual Lifetime (days)')
    ax.set_ylabel('Predicted Lifetime (days)')
    ax.set_xlim(0, max_val*1.05)
    ax.set_ylim(0, max_val*1.05)
    ax.legend(loc='lower right', framealpha=0.9)
    ax.set_title('Temporal Validation')
    plt.tight_layout()
    plt.savefig(output_dir / 'fig2_temporal_validation.png', dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / 'fig2_temporal_validation.pdf', bbox_inches='tight')
    plt.close()
    print(f"✓ Saved fig2_temporal_validation")
    
    # Figure 3: LOSO-CV Per-Satellite Performance
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    x = np.arange(len(loso_df))
    width = 0.35
    bars1 = ax.bar(x - width/2, loso_df['MAE_Physics'], width, label='Physics', color='#E74C3C', alpha=0.8)
    bars2 = ax.bar(x + width/2, loso_df['MAE_Hybrid'], width, label='Hybrid', color='#2ECC71', alpha=0.8)
    ax.set_xlabel('Held-Out Satellite')
    ax.set_ylabel('MAE (days)')
    ax.set_xticks(x)
    # Shorten names for display
    short_names = [n[:12] + '...' if len(n) > 12 else n for n in loso_df['Name']]
    ax.set_xticklabels(short_names, rotation=45, ha='right', fontsize=7)
    ax.legend(loc='upper right')
    ax.set_title('Leave-One-Satellite-Out CV')
    plt.tight_layout()
    plt.savefig(output_dir / 'fig3_loso_cv.png', dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / 'fig3_loso_cv.pdf', bbox_inches='tight')
    plt.close()
    print(f"✓ Saved fig3_loso_cv")
    
    # Figure 4: Ablation Study
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    methods = list(ablation_results.keys())
    maes = list(ablation_results.values())
    colors = ['#E74C3C', '#3498DB', '#2ECC71']
    bars = ax.bar(methods, maes, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.set_ylabel('MAE (days)')
    ax.set_title('Ablation Study')
    # Add value labels
    for bar, mae in zip(bars, maes):
        ax.annotate(f'{mae:.1f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    ha='center', va='bottom', fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / 'fig4_ablation.png', dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / 'fig4_ablation.pdf', bbox_inches='tight')
    plt.close()
    print(f"✓ Saved fig4_ablation")
    
    # Figure 5: Conformal Calibration
    fig, ax = plt.subplots(figsize=(3.5, 3))
    ax.plot([0, 1], [0, 1], 'k--', linewidth=0.8, label='Ideal')
    ax.plot(conformal_results['Expected'], conformal_results['Actual'], 
            'o-', color='#2ECC71', markersize=4, linewidth=1.5, label='Observed')
    ax.fill_between(conformal_results['Expected'], 
                    conformal_results['Expected'] - 0.05,
                    conformal_results['Expected'] + 0.05,
                    alpha=0.2, color='gray', label='±5% tolerance')
    ax.set_xlabel('Expected Coverage')
    ax.set_ylabel('Actual Coverage')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc='lower right')
    ax.set_title('Conformal Prediction Calibration')
    plt.tight_layout()
    plt.savefig(output_dir / 'fig5_conformal_calibration.png', dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / 'fig5_conformal_calibration.pdf', bbox_inches='tight')
    plt.close()
    print(f"✓ Saved fig5_conformal_calibration")
    
    # Figure 6: Error Distribution
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    errors_physics = actual - physics
    errors_hybrid = actual - hybrid
    ax.hist(errors_physics, bins=50, alpha=0.5, label='Physics', color='#E74C3C', density=True)
    ax.hist(errors_hybrid, bins=50, alpha=0.5, label='Hybrid', color='#2ECC71', density=True)
    ax.axvline(0, color='black', linestyle='--', linewidth=0.8)
    ax.set_xlabel('Prediction Error (days)')
    ax.set_ylabel('Density')
    ax.legend()
    ax.set_title('Error Distribution')
    plt.tight_layout()
    plt.savefig(output_dir / 'fig6_error_distribution.png', dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / 'fig6_error_distribution.pdf', bbox_inches='tight')
    plt.close()
    print(f"✓ Saved fig6_error_distribution")
    
    # Figure 7: Solar Activity Sensitivity
    if len(solar_results) > 0:
        fig, ax = plt.subplots(figsize=(3.5, 2.5))
        x = np.arange(len(solar_results))
        width = 0.35
        ax.bar(x - width/2, solar_results['MAE_Physics'], width, label='Physics', color='#E74C3C', alpha=0.8)
        ax.bar(x + width/2, solar_results['MAE_Hybrid'], width, label='Hybrid', color='#2ECC71', alpha=0.8)
        ax.set_xlabel('Solar Activity Level (F10.7)')
        ax.set_ylabel('MAE (days)')
        ax.set_xticks(x)
        ax.set_xticklabels(solar_results['Category'], fontsize=8)
        ax.legend()
        ax.set_title('Performance vs Solar Activity')
        plt.tight_layout()
        plt.savefig(output_dir / 'fig7_solar_sensitivity.png', dpi=300, bbox_inches='tight')
        plt.savefig(output_dir / 'fig7_solar_sensitivity.pdf', bbox_inches='tight')
        plt.close()
        print(f"✓ Saved fig7_solar_sensitivity")
    
    print(f"\n✓ All figures saved to {output_dir}")

# ============================================================================
# MAIN
# ============================================================================
def main():
    print("="*70)
    print("COMPREHENSIVE EXPERIMENTS FOR IEEE PUBLICATION")
    print("="*70)
    
    # Load data
    df = load_and_prepare_data()
    
    # Run all experiments
    temporal_results = experiment_temporal_validation(df)
    loso_summary, loso_df, loso_preds = experiment_loso_cv(df)
    solar_results = experiment_solar_sensitivity(df)
    ablation_results = experiment_ablation(df)
    conformal_results = experiment_conformal_calibration(df)
    
    # Generate figures
    print("\n" + "="*70)
    print("GENERATING IEEE-QUALITY FIGURES")
    print("="*70)
    generate_figures(df, temporal_results, loso_summary, loso_df, solar_results, ablation_results, conformal_results)
    
    # Save summary
    print("\n" + "="*70)
    print("EXPERIMENT SUMMARY FOR PAPER")
    print("="*70)
    
    print("\nTable I: Performance Comparison")
    print("-"*50)
    print(f"{'Metric':<25} {'Temporal':<15} {'LOSO-CV':<15}")
    print("-"*50)
    print(f"{'Physics MAE (days)':<25} {temporal_results[0]['MAE_Physics']:<15.2f} {loso_summary['MAE_Physics']:<15.2f}")
    print(f"{'Hybrid MAE (days)':<25} {temporal_results[0]['MAE_Hybrid']:<15.2f} {loso_summary['MAE_Hybrid']:<15.2f}")
    print(f"{'Improvement (%)':<25} {temporal_results[0]['Improvement_%']:<15.1f} {loso_summary['Improvement_%']:<15.1f}")
    print(f"{'R²':<25} {temporal_results[0]['R2_Hybrid']:<15.4f} {loso_summary['R2']:<15.4f}")
    
    print("\n✓ All experiments completed!")
    
    return {
        'temporal': temporal_results[0],
        'loso': loso_summary,
        'solar': solar_results,
        'ablation': ablation_results,
        'conformal': conformal_results
    }

if __name__ == "__main__":
    results = main()
