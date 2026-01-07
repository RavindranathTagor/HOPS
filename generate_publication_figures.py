"""
Generate IEEE Publication-Ready Figures
=======================================
Generates high-quality, professional plots for research publication.
Focuses on Model Accuracy, Error Distribution, Conformal Uncertainty, and Feature Importance.

Output: outputs/publication_figures/
Style: IEEE Standard (High DPI, Clear Labels, Colorblind-friendly)

Author: GitHub Copilot
Date: November 24, 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path
from sklearn.metrics import r2_score, mean_absolute_error
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent))
from improved_physics_model import ImprovedPhysicsPredictor

# -----------------------------------------------------------------------------
# IEEE PLOT STYLE CONFIGURATION
# -----------------------------------------------------------------------------
def set_ieee_style():
    """Configure Matplotlib for IEEE publication standards."""
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 10
    plt.rcParams['figure.titlesize'] = 16
    plt.rcParams['figure.dpi'] = 300
    plt.rcParams['savefig.dpi'] = 300
    plt.rcParams['lines.linewidth'] = 1.5
    plt.rcParams['grid.alpha'] = 0.3
    
    # Colorblind-friendly palette (Seaborn 'deep' or 'colorblind')
    sns.set_palette("colorblind")

def load_data_and_model():
    """Load dataset, model, scaler, and conformal params."""
    print("Loading data and models...")
    
    # Paths
    data_path = Path('data/tle_decay_dataset.csv')
    model_path = Path('outputs/hybrid_model.pkl')
    scaler_path = Path('models/scaler.pkl')
    conformal_path = Path('models/conformal_params.pkl')
    
    # Load
    df = pd.read_csv(data_path)
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    if conformal_path.exists():
        conformal = joblib.load(conformal_path)
        q_hat = conformal.get('q_hat', 1.5)
    else:
        q_hat = 1.5
        
    # Filter valid data
    valid_df = df[
        (df['Actual_Lifetime'].notna()) & 
        (df['Physics_Lifetime_Pred'].notna()) &
        (df['Physics_Lifetime_Pred'] < 1e5)
    ].copy()
    
    # Feature Engineering (Reconstruct features for prediction)
    physics_helper = ImprovedPhysicsPredictor()
    if 'BC_Corrected' not in valid_df.columns:
        valid_df['Mean_Altitude'] = (valid_df['Altitude_Perigee'] + valid_df['Altitude_Apogee']) / 2
        valid_df['BC_Corrected'] = valid_df.apply(
            lambda r: physics_helper.compute_ballistic_coefficient_corrected(r['BSTAR'], r['Mean_Altitude']), 
            axis=1
        )
        
    feature_cols = [
        'Altitude_Perigee', 'Altitude_Apogee', 'Semi_major_axis', 'Inclination',
        'RAAN', 'Eccentricity', 'Argument_of_Perigee', 'Mean_Anomaly',
        'Mean_Motion', 'BSTAR', 'BC_Corrected', 'dn_dt', 'F10.7', 'Ap',
        'Physics_Lifetime_Pred'
    ]
    
    X = valid_df[feature_cols].values
    y_actual = valid_df['Actual_Lifetime'].values
    y_physics = valid_df['Physics_Lifetime_Pred'].values
    
    # Predict
    X_scaled = scaler.transform(X)
    y_residual = model.predict(X_scaled)
    y_hybrid = y_physics + y_residual
    
    return valid_df, y_actual, y_physics, y_hybrid, model, feature_cols, q_hat

def plot_accuracy_comparison(y_actual, y_physics, y_hybrid, output_dir):
    """Figure 1: Scatter plot comparing Physics vs Hybrid accuracy."""
    print("Generating Figure 1: Accuracy Comparison...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Physics Baseline
    ax1.scatter(y_actual, y_physics, alpha=0.4, s=15, color='#d62728', label='JB2008 Physics')
    ax1.plot([0, 8000], [0, 8000], 'k--', lw=2, label='Ideal Prediction')
    ax1.set_title('(a) Physics-Only Baseline (JB2008)', fontweight='bold')
    ax1.set_xlabel('Actual Lifetime (days)')
    ax1.set_ylabel('Predicted Lifetime (days)')
    ax1.set_xlim(0, 8000)
    ax1.set_ylim(0, 8000)
    ax1.grid(True)
    ax1.legend()
    
    # Calculate metrics
    mae_phys = mean_absolute_error(y_actual, y_physics)
    r2_phys = r2_score(y_actual, y_physics)
    ax1.text(0.05, 0.95, f'MAE: {mae_phys:.0f} days\n$R^2$: {r2_phys:.2f}', 
             transform=ax1.transAxes, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Plot 2: Hybrid Model
    ax2.scatter(y_actual, y_hybrid, alpha=0.4, s=15, color='#2ca02c', label='Hybrid (Ours)')
    ax2.plot([0, 8000], [0, 8000], 'k--', lw=2, label='Ideal Prediction')
    ax2.set_title('(b) Hybrid Model (Physics + ML)', fontweight='bold')
    ax2.set_xlabel('Actual Lifetime (days)')
    ax2.set_ylabel('Predicted Lifetime (days)')
    ax2.set_xlim(0, 8000)
    ax2.set_ylim(0, 8000)
    ax2.grid(True)
    ax2.legend()
    
    # Calculate metrics
    mae_hyb = mean_absolute_error(y_actual, y_hybrid)
    r2_hyb = r2_score(y_actual, y_hybrid)
    ax2.text(0.05, 0.95, f'MAE: {mae_hyb:.0f} days\n$R^2$: {r2_hyb:.4f}', 
             transform=ax2.transAxes, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig(output_dir / 'Fig1_Accuracy_Comparison.png')
    plt.close()

def plot_error_distribution(y_actual, y_physics, y_hybrid, output_dir):
    """Figure 2: Cumulative Distribution Function (CDF) of Errors."""
    print("Generating Figure 2: Error CDF...")
    
    error_phys = np.abs(y_actual - y_physics)
    error_hyb = np.abs(y_actual - y_hybrid)
    
    # Sort errors
    sorted_phys = np.sort(error_phys)
    sorted_hyb = np.sort(error_hyb)
    
    # Calculate CDF
    p_phys = np.arange(1, len(sorted_phys) + 1) / len(sorted_phys)
    p_hyb = np.arange(1, len(sorted_hyb) + 1) / len(sorted_hyb)
    
    plt.figure(figsize=(10, 6))
    
    # Plot CDFs
    plt.plot(sorted_phys, p_phys, color='#d62728', lw=2, label='Physics Baseline (JB2008)')
    plt.plot(sorted_hyb, p_hyb, color='#2ca02c', lw=2, label='Hybrid Model (Ours)')
    
    # Add 90% lines
    idx90_phys = np.searchsorted(p_phys, 0.90)
    val90_phys = sorted_phys[idx90_phys]
    
    idx90_hyb = np.searchsorted(p_hyb, 0.90)
    val90_hyb = sorted_hyb[idx90_hyb]
    
    plt.axhline(0.90, color='gray', linestyle=':', alpha=0.5)
    plt.text(1, 0.91, '90% of predictions', color='gray', fontsize=9)
    
    # Annotate 90% values
    plt.plot([val90_phys, val90_phys], [0, 0.9], color='#d62728', linestyle=':', alpha=0.5)
    plt.text(val90_phys, 0.5, f'90% < {val90_phys:.0f} days', color='#d62728', rotation=90, verticalalignment='center')
    
    plt.plot([val90_hyb, val90_hyb], [0, 0.9], color='#2ca02c', linestyle=':', alpha=0.5)
    plt.text(val90_hyb, 0.5, f'90% < {val90_hyb:.0f} days', color='#2ca02c', rotation=90, verticalalignment='center')
    
    plt.xscale('log')
    plt.xlabel('Absolute Prediction Error (days) - Log Scale')
    plt.ylabel('Cumulative Probability (CDF)')
    plt.title('Cumulative Distribution of Prediction Errors', fontweight='bold')
    plt.legend(loc='lower right')
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.xlim(1, max(sorted_phys.max(), sorted_hyb.max()))
    
    plt.tight_layout()
    plt.savefig(output_dir / 'Fig2_Error_CDF.png')
    plt.close()

def plot_conformal_intervals(y_actual, y_hybrid, q_hat, valid_df, output_dir):
    """Figure 3: Conformal Prediction Intervals with Satellite Names."""
    print("Generating Figure 3: Conformal Intervals...")
    
    # Select a random subset of 30 satellites for clarity (50 is too crowded for names)
    np.random.seed(42)
    indices = np.random.choice(len(y_actual), 30, replace=False)
    
    # Sort by actual lifetime for clean plotting
    subset_indices = indices[np.argsort(y_actual[indices])]
    
    y_sub_actual = y_actual[subset_indices]
    y_sub_pred = y_hybrid[subset_indices]
    
    # Get names
    names = valid_df.iloc[subset_indices]['Name'].values
    norad_ids = valid_df.iloc[subset_indices]['NORAD_ID'].values
    
    # Create labels: "Name (ID)"
    labels = [f"{name} ({nid})" for name, nid in zip(names, norad_ids)]
    
    plt.figure(figsize=(14, 8)) # Wider figure for names
    
    # Plot intervals
    plt.errorbar(range(len(y_sub_actual)), y_sub_pred, yerr=q_hat, fmt='o', 
                 color='#1f77b4', ecolor='#aec7e8', elinewidth=2, capsize=4, 
                 label=f'95% Conformal Interval (±{q_hat:.0f} days)', alpha=0.9, markersize=6)
    
    # Plot actuals
    plt.scatter(range(len(y_sub_actual)), y_sub_actual, color='#d62728', marker='x', s=60, label='Actual Lifetime', zorder=5)
    
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right', fontsize=9)
    plt.ylabel('Orbital Lifetime (days)')
    plt.title('Conformal Prediction Intervals (95% Confidence) - Sample Satellites', fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Add margins to prevent label cutoff
    plt.subplots_adjust(bottom=0.25)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'Fig3_Conformal_Intervals.png')
    plt.close()

def plot_feature_importance(model, feature_names, output_dir):
    """Figure 4: Feature Importance."""
    print("Generating Figure 4: Feature Importance...")
    
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    # Clean names for publication
    clean_names = {
        'Physics_Lifetime_Pred': 'Physics Model (JB2008)',
        'Altitude_Perigee': 'Perigee Altitude',
        'Altitude_Apogee': 'Apogee Altitude',
        'Semi_major_axis': 'Semi-Major Axis',
        'Inclination': 'Inclination',
        'Eccentricity': 'Eccentricity',
        'BSTAR': 'Drag Term (B*)',
        'BC_Corrected': 'Ballistic Coeff (Corrected)',
        'F10.7': 'Solar Flux (F10.7)',
        'Ap': 'Geomagnetic Index (Ap)',
        'dn_dt': 'Mean Motion Derivative',
        'Mean_Motion': 'Mean Motion',
        'RAAN': 'RAAN',
        'Argument_of_Perigee': 'Arg of Perigee',
        'Mean_Anomaly': 'Mean Anomaly'
    }
    
    labels = [clean_names.get(feature_names[i], feature_names[i]) for i in indices]
    
    plt.figure(figsize=(10, 8))
    sns.barplot(x=importances[indices], y=labels, palette='viridis')
    
    plt.xlabel('Relative Feature Importance (Gini Impurity)')
    plt.title('Feature Importance in Hybrid Residual Model', fontweight='bold')
    plt.grid(True, axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'Fig4_Feature_Importance.png')
    plt.close()

def main():
    set_ieee_style()
    output_dir = Path('outputs/publication_figures')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load Data
    valid_df, y_actual, y_physics, y_hybrid, model, feature_cols, q_hat = load_data_and_model()
    
    # Generate Plots
    plot_accuracy_comparison(y_actual, y_physics, y_hybrid, output_dir)
    plot_error_distribution(y_actual, y_physics, y_hybrid, output_dir)
    plot_conformal_intervals(y_actual, y_hybrid, q_hat, valid_df, output_dir)
    plot_feature_importance(model, feature_cols, output_dir)
    
    print("\n" + "="*60)
    print(f"✓ All figures generated in: {output_dir.absolute()}")
    print("="*60)

if __name__ == "__main__":
    main()
