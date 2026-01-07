"""
Advanced Physics Model Recalibration with Altitude-Stratified Approach

This uses separate calibration parameters for different altitude regimes,
which is more physically accurate since atmospheric behavior changes
significantly with altitude.

Author: Claude 4.5
Date: October 27, 2025
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from datetime import datetime
from scipy.optimize import curve_fit
import sys

sys.path.append(str(Path(__file__).parent))
from improved_physics_model import ImprovedPhysicsPredictor


def recalibrate_by_altitude_regime():
    """
    Recalibrate physics model with separate parameters for different altitude regimes.
    This is more physically accurate than a single global calibration.
    """
    
    print("="*70)
    print("ALTITUDE-STRATIFIED PHYSICS MODEL RECALIBRATION")
    print("="*70)
    
    # Load data
    data_file = Path('data/processed/historical_tle_dataset_FULL.csv')
    if not data_file.exists():
        print("❌ Dataset not found!")
        return
    
    print(f"\n✓ Loading dataset: {data_file}")
    df = pd.read_csv(data_file)
    print(f"✓ Loaded {len(df):,} TLEs from {df['NORAD_ID'].nunique()} satellites")
    
    # Initialize predictor
    predictor = ImprovedPhysicsPredictor()
    
    # Compute mean altitude
    if 'PERIAPSIS' in df.columns and 'APOAPSIS' in df.columns:
        df['Mean_Altitude'] = (df['PERIAPSIS'] + df['APOAPSIS']) / 2
    elif 'SEMIMAJOR_AXIS' in df.columns:
        df['Mean_Altitude'] = df['SEMIMAJOR_AXIS'] - predictor.earth_radius
    else:
        df['Mean_Altitude'] = (df.get('Altitude_Perigee', 0) + df.get('Altitude_Apogee', 0)) / 2
    
    # Compute BC
    df['BC_Corrected'] = df.apply(
        lambda row: predictor.compute_ballistic_coefficient_corrected(row['BSTAR'], row['Mean_Altitude']),
        axis=1
    )
    
    # Define altitude regimes
    regimes = [
        (200, 400, "Low", 500),      # Low altitude - rapid decay
        (400, 600, "Medium", 300),   # Medium altitude
        (600, 800, "High", 200),     # High altitude - stable orbits
        (800, 1000, "VHigh", 100)    # Very high altitude - very stable
    ]
    
    all_predictions = []
    regime_params = {}
    
    print("\n" + "="*70)
    print("CALIBRATING EACH ALTITUDE REGIME SEPARATELY")
    print("="*70)
    
    for min_alt, max_alt, regime_name, n_samples in regimes:
        print(f"\n📍 {regime_name} Altitude Regime ({min_alt}-{max_alt} km)")
        print("-" * 60)
        
        # Filter data for this regime
        regime_data = df[(df['Mean_Altitude'] >= min_alt) & 
                         (df['Mean_Altitude'] < max_alt)].copy()
        
        if len(regime_data) < 50:
            print(f"  ⚠️  Insufficient data: {len(regime_data)} samples (need 50+)")
            continue
        
        # Sample across lifetime range for this regime
        sampled = stratified_sample_regime(regime_data, n_samples)
        
        print(f"  ✓ Training samples: {len(sampled)}")
        print(f"  ✓ Lifetime range: {sampled['Days_to_Reentry'].min():.1f} - {sampled['Days_to_Reentry'].max():.1f} days")
        
        # Prepare data
        X_altitude = sampled['Mean_Altitude'].values
        X_bc = sampled['BC_Corrected'].values
        X_f107 = sampled.get('F10.7', pd.Series([150]*len(sampled))).fillna(150).values
        
        ecc_col = 'ECCENTRICITY' if 'ECCENTRICITY' in sampled.columns else 'Eccentricity'
        X_ecc = sampled[ecc_col].fillna(0.001).values
        y_actual = sampled['Days_to_Reentry'].values
        
        # Simple exponential model for this regime
        def regime_model(X, A, B):
            altitude, bc, f107, ecc = X
            t = A * np.exp(B * (altitude - min_alt)) / (bc ** 0.5 * (f107/150) ** 0.15)
            ecc_factor = 1.0 + 2.0 * ecc
            t /= ecc_factor
            return np.maximum(1, t)
        
        try:
            X_combined = np.array([X_altitude, X_bc, X_f107, X_ecc])
            
            # Fit for this regime
            popt, _ = curve_fit(
                regime_model, X_combined, y_actual,
                p0=[10.0, 0.01],
                bounds=([0.1, 0.001], [10000.0, 0.05]),
                maxfev=50000
            )
            
            A_regime, B_regime = popt
            regime_params[regime_name] = {'A': A_regime, 'B': B_regime, 'base_alt': min_alt}
            
            # Make predictions
            sampled['Pred_Regime'] = regime_model(X_combined, A_regime, B_regime)
            sampled['Error'] = sampled['Pred_Regime'] - sampled['Days_to_Reentry']
            sampled['Regime'] = regime_name
            
            mae = np.mean(np.abs(sampled['Error']))
            r2 = 1 - (np.sum(sampled['Error']**2) / np.sum((y_actual - y_actual.mean())**2))
            
            print(f"  ✓ Parameters: A={A_regime:.3f}, B={B_regime:.5f}")
            print(f"  ✓ MAE: {mae:.1f} days, R²: {r2:.4f}")
            
            all_predictions.append(sampled)
            
        except Exception as e:
            print(f"  ✗ Calibration failed: {e}")
            continue
    
    if not all_predictions:
        print("\n❌ All regime calibrations failed!")
        return None
    
    # Combine all predictions
    results_df = pd.concat(all_predictions, ignore_index=True)
    
    # Overall performance
    overall_mae = np.mean(np.abs(results_df['Error']))
    overall_rmse = np.sqrt(np.mean(results_df['Error']**2))
    overall_r2 = 1 - (np.sum(results_df['Error']**2) / 
                      np.sum((results_df['Days_to_Reentry'] - results_df['Days_to_Reentry'].mean())**2))
    
    print("\n" + "="*70)
    print("OVERALL ALTITUDE-STRATIFIED MODEL PERFORMANCE")
    print("="*70)
    print(f"  Total samples: {len(results_df)}")
    print(f"  MAE:  {overall_mae:.1f} days")
    print(f"  RMSE: {overall_rmse:.1f} days")
    print(f"  R²:   {overall_r2:.4f}")
    
    print(f"\n  🎯 OLD MODEL: ~2,070 days MAE")
    print(f"  🎯 NEW MODEL: ~{overall_mae:.0f} days MAE")
    print(f"  📊 Improvement: {((2070 - overall_mae) / 2070 * 100):.1f}%")
    
    # Save results
    output_dir = Path('outputs')
    output_dir.mkdir(exist_ok=True)
    
    results_df.to_csv(output_dir / 'altitude_stratified_physics_results.csv', index=False)
    
    # Save parameters
    params_file = output_dir / 'altitude_stratified_params.txt'
    with open(params_file, 'w') as f:
        f.write(f"# Altitude-Stratified Physics Model Parameters\n")
        f.write(f"# Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# Overall MAE: {overall_mae:.1f} days\n")
        f.write(f"# Overall R²: {overall_r2:.4f}\n\n")
        
        for regime_name, params in regime_params.items():
            f.write(f"[{regime_name}]\n")
            f.write(f"A = {params['A']:.6f}\n")
            f.write(f"B = {params['B']:.6f}\n")
            f.write(f"base_altitude = {params['base_alt']}\n\n")
    
    print(f"  ✓ Saved parameters to {params_file}")
    
    # Create visualization
    create_stratified_plots(results_df, overall_mae, overall_r2, regime_params)
    
    return regime_params, overall_mae, overall_r2


def stratified_sample_regime(regime_data: pd.DataFrame, n_samples: int) -> pd.DataFrame:
    """Sample across lifetime range within a regime."""
    
    # Define lifetime bins
    lifetime_bins = [
        (0, 30), (30, 90), (90, 180), (180, 365),
        (365, 730), (730, 1825), (1825, 3650), (3650, 10000)
    ]
    
    samples_per_bin = max(1, n_samples // len(lifetime_bins))
    sampled = []
    
    for min_life, max_life in lifetime_bins:
        bin_data = regime_data[(regime_data['Days_to_Reentry'] >= min_life) & 
                               (regime_data['Days_to_Reentry'] < max_life)]
        
        if len(bin_data) > 0:
            n = min(samples_per_bin, len(bin_data))
            sampled.append(bin_data.sample(n=n, random_state=42))
    
    if sampled:
        return pd.concat(sampled, ignore_index=True)
    else:
        # Fallback: random sample
        return regime_data.sample(n=min(n_samples, len(regime_data)), random_state=42)


def create_stratified_plots(results_df: pd.DataFrame, mae: float, r2: float, params: dict):
    """Create visualization of altitude-stratified results."""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle(f'Altitude-Stratified Physics Model\nMAE = {mae:.1f} days, R² = {r2:.4f}',
                 fontsize=14, fontweight='bold')
    
    # Plot 1: Predicted vs Actual
    ax = axes[0, 0]
    for regime in results_df['Regime'].unique():
        regime_data = results_df[results_df['Regime'] == regime]
        ax.scatter(regime_data['Days_to_Reentry'], regime_data['Pred_Regime'],
                  label=regime, s=80, alpha=0.7, edgecolors='black', linewidth=0.5)
    
    actual = results_df['Days_to_Reentry'].values
    predicted = results_df['Pred_Regime'].values
    min_val, max_val = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect')
    
    ax.set_xlabel('Actual Lifetime (days)', fontweight='bold')
    ax.set_ylabel('Predicted Lifetime (days)', fontweight='bold')
    ax.set_title('Predictions by Altitude Regime', fontweight='bold')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Error distribution
    ax = axes[0, 1]
    ax.hist(results_df['Error'], bins=30, alpha=0.7, color='steelblue', edgecolor='black')
    ax.axvline(0, color='red', linestyle='--', linewidth=2)
    ax.set_xlabel('Prediction Error (days)', fontweight='bold')
    ax.set_ylabel('Frequency', fontweight='bold')
    ax.set_title('Error Distribution', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot 3: MAE by regime
    ax = axes[1, 0]
    regime_maes = []
    regime_names = []
    for regime in results_df['Regime'].unique():
        regime_data = results_df[results_df['Regime'] == regime]
        regime_mae = np.mean(np.abs(regime_data['Error']))
        regime_maes.append(regime_mae)
        regime_names.append(regime)
    
    bars = ax.bar(regime_names, regime_maes, color='coral', alpha=0.7, edgecolor='black', linewidth=2)
    ax.set_ylabel('MAE (days)', fontweight='bold')
    ax.set_title('Performance by Altitude Regime', fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, regime_maes):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
               f'{val:.1f}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 4: Error vs Altitude
    ax = axes[1, 1]
    scatter = ax.scatter(results_df['Mean_Altitude'], results_df['Error'],
                        c=results_df['Days_to_Reentry'], s=80, alpha=0.7,
                        cmap='coolwarm', edgecolors='black', linewidth=0.5)
    ax.axhline(0, color='red', linestyle='--', linewidth=2)
    ax.set_xlabel('Mean Altitude (km)', fontweight='bold')
    ax.set_ylabel('Prediction Error (days)', fontweight='bold')
    ax.set_title('Error vs Altitude', fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax, label='Actual Lifetime (days)')
    
    plt.tight_layout()
    
    output_file = Path('outputs/altitude_stratified_performance.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved visualization to {output_file}")
    plt.close()


if __name__ == "__main__":
    print("\n" + "="*70)
    print("ALTITUDE-STRATIFIED PHYSICS RECALIBRATION")
    print("="*70)
    
    params, mae, r2 = recalibrate_by_altitude_regime()
    
    if params:
        print("\n✅ Recalibration complete!")
        print(f"\n📊 Final Performance:")
        print(f"  MAE: {mae:.1f} days")
        print(f"  R²: {r2:.4f}")
        print(f"  Improvement: {((2070 - mae) / 2070 * 100):.1f}%")
