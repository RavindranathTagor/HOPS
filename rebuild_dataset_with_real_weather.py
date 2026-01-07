"""
Rebuild Training Dataset with REAL Space Weather Data

This script regenerates the training dataset using actual historical
F10.7 and Ap indices from NOAA instead of simulated values.

Author: Claude 4.5
Date: October 25, 2025
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from dataset_builder import DatasetBuilder
import pandas as pd
from datetime import datetime

def rebuild_dataset():
    """Rebuild the training dataset with real space weather data."""
    
    print("=" * 80)
    print("REBUILDING TRAINING DATASET WITH REAL SPACE WEATHER DATA")
    print("=" * 80)
    print()
    
    # Initialize dataset builder (will download historical weather data)
    builder = DatasetBuilder()
    
    # Build the dataset
    print("\nBuilding dataset with real historical space weather...")
    df = builder.build_dataset()
    
    # Save the dataset
    output_file = Path('data/tle_decay_dataset_REAL_WEATHER.csv')
    df.to_csv(output_file, index=False)
    
    print("\n" + "=" * 80)
    print(f"✓ Dataset saved: {output_file}")
    print("=" * 80)
    print()
    
    # Show statistics
    print("Dataset Statistics:")
    print(f"  Total records: {len(df)}")
    print(f"  Satellites: {df['NORAD_ID'].nunique()}")
    print(f"  Date range: {df['Epoch'].min()} to {df['Epoch'].max()}")
    print()
    print("Space Weather Statistics:")
    print(f"  F10.7 range: {df['F10.7'].min():.1f} - {df['F10.7'].max():.1f} SFU")
    print(f"  F10.7 mean: {df['F10.7'].mean():.1f} SFU")
    print(f"  Ap range: {df['Ap'].min():.1f} - {df['Ap'].max():.1f}")
    print(f"  Ap mean: {df['Ap'].mean():.1f}")
    print()
    
    # Compare with old dataset
    old_file = Path('data/tle_decay_dataset.csv')
    if old_file.exists():
        old_df = pd.read_csv(old_file)
        print("Comparison with OLD dataset (simulated weather):")
        print(f"  Old F10.7 mean: {old_df['F10.7'].mean():.1f} SFU")
        print(f"  Old F10.7 std: {old_df['F10.7'].std():.1f} SFU")
        print(f"  New F10.7 mean: {df['F10.7'].mean():.1f} SFU")
        print(f"  New F10.7 std: {df['F10.7'].std():.1f} SFU")
        print()
        print("⚠ Old dataset used SIMULATED weather (all same values)")
        print("✓ New dataset uses REAL historical weather (variable)")
        print()
    
    print("=" * 80)
    print("NEXT STEPS:")
    print("=" * 80)
    print("1. Backup old model:")
    print("   mv outputs/hybrid_model.pkl outputs/hybrid_model_OLD.pkl")
    print()
    print("2. Retrain model with new dataset:")
    print("   python ml_residual_model.py")
    print()
    print("3. Test new model:")
    print("   python predict_orbital_lifetime.py --norad 34454")
    print()
    print("4. Replace old dataset:")
    print("   mv data/tle_decay_dataset.csv data/tle_decay_dataset_OLD.csv")
    print("   mv data/tle_decay_dataset_REAL_WEATHER.csv data/tle_decay_dataset.csv")
    print("=" * 80)


if __name__ == "__main__":
    rebuild_dataset()
