"""
Compare all datasets to determine which one to use
"""
import pandas as pd
import os

print("="*80)
print("DATASET COMPARISON ANALYSIS")
print("="*80)

datasets = {
    'FULL (NEW)': 'data/processed/historical_tle_dataset_FULL.csv',
    'Passive Only': 'data/processed/historical_tle_dataset_passive_only.csv',
    'Original': 'data/tle_decay_dataset.csv',
    'Expanded': 'data/processed/historical_tle_dataset_expanded.csv'
}

results = []

for name, path in datasets.items():
    if not os.path.exists(path):
        print(f"\n❌ {name}: NOT FOUND")
        continue
    
    print(f"\n{'='*80}")
    print(f"📊 {name}: {path}")
    print(f"{'='*80}")
    
    df = pd.read_csv(path)
    
    info = {
        'Dataset': name,
        'Rows': len(df),
        'Columns': len(df.columns)
    }
    
    # Find lifetime column
    lifetime_col = None
    for col in ['Days_to_Reentry', 'Actual_Lifetime', 'actual_lifetime_days']:
        if col in df.columns:
            lifetime_col = col
            break
    
    if lifetime_col:
        info['Lifetime Min'] = df[lifetime_col].min()
        info['Lifetime Max'] = df[lifetime_col].max()
        info['Lifetime Mean'] = df[lifetime_col].mean()
        info['Lifetime Range (days)'] = f"{df[lifetime_col].min():.1f} - {df[lifetime_col].max():.1f}"
        
        print(f"✓ Lifetime Column: {lifetime_col}")
        print(f"  Range: {df[lifetime_col].min():.2f} to {df[lifetime_col].max():.2f} days")
        print(f"  Mean: {df[lifetime_col].mean():.2f} ± {df[lifetime_col].std():.2f} days")
    else:
        print("❌ No lifetime column found!")
    
    # Satellites
    name_col = None
    for col in ['Name', 'satellite_name', 'OBJECT_NAME']:
        if col in df.columns:
            name_col = col
            break
    
    if name_col:
        satellites = df[name_col].value_counts()
        info['Num Satellites'] = len(satellites)
        info['Satellites'] = ', '.join(satellites.head(5).index.tolist())
        
        print(f"\n✓ Satellites ({len(satellites)} unique):")
        for sat, count in satellites.head(10).items():
            print(f"  - {sat}: {count} TLEs")
    
    # Required columns for ML
    required = ['BSTAR', 'ECCENTRICITY', 'INCLINATION', 'MEAN_MOTION', 'PERIAPSIS']
    missing = [col for col in required if col not in df.columns]
    
    if missing:
        print(f"\n⚠ Missing ML columns: {', '.join(missing)}")
        info['ML Ready'] = 'NO'
    else:
        print(f"\n✓ All required ML columns present")
        info['ML Ready'] = 'YES'
    
    # Space weather
    if 'F10.7' in df.columns or 'f107_solar_flux' in df.columns:
        print(f"✓ Space weather data included")
        info['Space Weather'] = 'YES'
    else:
        print(f"⚠ No space weather data")
        info['Space Weather'] = 'NO'
    
    results.append(info)

print("\n" + "="*80)
print("COMPARISON SUMMARY")
print("="*80)

comparison_df = pd.DataFrame(results)
print(comparison_df.to_string(index=False))

print("\n" + "="*80)
print("RECOMMENDATION")
print("="*80)

# Find best dataset
best = None
best_score = 0

for r in results:
    score = 0
    # More data is better
    score += r['Rows'] / 1000
    # Wider lifetime range is better
    if 'Lifetime Max' in r:
        score += r['Lifetime Max'] / 100
    # More satellites is better
    if 'Num Satellites' in r:
        score += r['Num Satellites']
    # ML ready is required
    if r.get('ML Ready') == 'YES':
        score += 10
    # Space weather is bonus
    if r.get('Space Weather') == 'YES':
        score += 5
    
    if score > best_score:
        best_score = score
        best = r['Dataset']

print(f"\n🏆 BEST DATASET: {best}")
print(f"   Score: {best_score:.2f}")

for r in results:
    if r['Dataset'] == best:
        print(f"\n✓ Recommended for all experiments:")
        print(f"  - Rows: {r['Rows']:,}")
        if 'Lifetime Range (days)' in r:
            print(f"  - Lifetime Range: {r['Lifetime Range (days)']}")
        if 'Num Satellites' in r:
            print(f"  - Satellites: {r['Num Satellites']}")
        print(f"  - ML Ready: {r.get('ML Ready', 'N/A')}")
        print(f"  - Space Weather: {r.get('Space Weather', 'N/A')}")

print("\n" + "="*80)
