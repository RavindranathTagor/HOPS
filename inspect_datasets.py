"""
Dataset Inspection Script
Check all available datasets and their contents
"""

import pandas as pd
import os

print("="*80)
print("DATASET INSPECTION REPORT")
print("="*80)

datasets_to_check = [
    "data/tle_decay_dataset.csv",
    "data/tle_decay_dataset_OLD.csv",
    "data/processed/historical_tle_dataset_passive_only.csv",
    "data/processed/historical_tle_dataset.csv",
    "data/processed/historical_tle_dataset_expanded.csv"
]

for dataset_path in datasets_to_check:
    if not os.path.exists(dataset_path):
        print(f"\n❌ NOT FOUND: {dataset_path}")
        continue
    
    print(f"\n{'='*80}")
    print(f"📊 DATASET: {dataset_path}")
    print(f"{'='*80}")
    
    try:
        df = pd.read_csv(dataset_path)
        print(f"Shape: {df.shape} (rows × columns)")
        print(f"File size: {os.path.getsize(dataset_path) / 1024:.1f} KB")
        
        # Find lifetime-related columns
        lifetime_cols = [c for c in df.columns if any(x in c.lower() for x in ['lifetime', 'decay', 'reentry', 'days'])]
        
        print(f"\n📋 Lifetime-related columns found: {lifetime_cols}")
        
        for col in lifetime_cols:
            if df[col].dtype in ['float64', 'int64']:
                print(f"\n  {col}:")
                print(f"    Count: {df[col].notna().sum()} / {len(df)}")
                print(f"    Range: {df[col].min():.2f} to {df[col].max():.2f}")
                print(f"    Mean: {df[col].mean():.2f} ± {df[col].std():.2f}")
        
        # Check satellite distribution
        name_cols = [c for c in df.columns if any(x in c.lower() for x in ['name', 'satellite', 'object'])]
        if name_cols:
            print(f"\n🛰️  Satellites (from {name_cols[0]}):")
            for sat, count in df[name_cols[0]].value_counts().head(10).items():
                print(f"    {sat}: {count} records")
        
        # Check date range
        date_cols = [c for c in df.columns if any(x in c.lower() for x in ['date', 'epoch', 'time'])]
        if date_cols:
            for dcol in date_cols[:2]:
                if df[dcol].dtype == 'object':
                    try:
                        dates = pd.to_datetime(df[dcol], errors='coerce')
                        print(f"\n📅 {dcol}:")
                        print(f"    Range: {dates.min()} to {dates.max()}")
                    except:
                        pass
        
    except Exception as e:
        print(f"❌ Error reading dataset: {e}")

print("\n" + "="*80)
print("INSPECTION COMPLETE")
print("="*80)
