"""
Download Maximum Historical TLEs for All Available Reentered Satellites
Downloads from launch date to reentry date (full orbital history)
"""

import os
import sys
import time
import requests
from datetime import datetime, timedelta
import pandas as pd
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from download_historical_tles import HistoricalTLEDownloader

def download_all_satellite_tles():
    """
    Download historical TLEs for comprehensive list of reentered satellites
    """
    
    print("="*80)
    print("DOWNLOADING MAXIMUM HISTORICAL TLE DATASET")
    print("Full orbital histories from launch to reentry")
    print("="*80)
    
    # Initialize Space-Track client (hardcoded credentials from space_track_integration.py)
    client = HistoricalTLEDownloader(
        username="rtravindra10@gmail.com",
        password="Ravindranathtagore"
    )
    
    # Login
    if not client.login():
        print("✗ Failed to authenticate with Space-Track.org")
        return None
    
    # Comprehensive list of reentered satellites with known data
    satellites = [
        # Major space stations (very long lifetimes)
        {"norad_id": 28057, "name": "MIR", "launch": "1986-02-19", "reentry": "2001-03-23"},
        {"norad_id": 5730, "name": "SKYLAB", "launch": "1973-05-14", "reentry": "1979-07-11"},
        {"norad_id": 25544, "name": "SALYUT-7", "launch": "1982-04-19", "reentry": "1991-02-07"},
        
        # Chinese space stations
        {"norad_id": 37820, "name": "TIANGONG-1", "launch": "2011-09-29", "reentry": "2018-04-02"},
        {"norad_id": 43013, "name": "TIANGONG-2", "launch": "2016-09-15", "reentry": "2019-07-19"},
        
        # Scientific satellites
        {"norad_id": 39634, "name": "GOCE", "launch": "2009-03-17", "reentry": "2013-11-11"},
        {"norad_id": 20625, "name": "UARS", "launch": "1991-09-12", "reentry": "2011-09-24"},
        {"norad_id": 23560, "name": "COMPTON-GRO", "launch": "1991-04-05", "reentry": "2000-06-04"},
        {"norad_id": 21088, "name": "ROSAT", "launch": "1990-06-01", "reentry": "2011-10-23"},
        
        # Communication satellites
        {"norad_id": 24946, "name": "IRIDIUM-33", "launch": "1997-09-14", "reentry": "2009-02-10"},
        {"norad_id": 22675, "name": "COSMOS-2251", "launch": "1993-06-16", "reentry": "2013-03-05"},
        
        # Debris from collisions/ASAT
        {"norad_id": 25730, "name": "FENGYUN-1C", "launch": "1999-05-10", "reentry": "2007-01-11"},  # ASAT target
        {"norad_id": 33773, "name": "IRIDIUM-33-DEB", "launch": "2009-02-10", "reentry": "2012-01-28"},  # Collision debris
        
        # Russian satellites
        {"norad_id": 29228, "name": "RESURS-DK1", "launch": "2006-06-15", "reentry": "2016-03-01"},
        {"norad_id": 37362, "name": "PHOBOS-GRUNT", "launch": "2011-11-08", "reentry": "2012-01-15"},
        {"norad_id": 16908, "name": "COSMOS-1814", "launch": "1986-12-26", "reentry": "2009-03-22"},
        {"norad_id": 15464, "name": "COSMOS-1408", "launch": "1982-09-23", "reentry": "2021-11-15"},
        
        # European satellites
        {"norad_id": 27386, "name": "ENVISAT", "launch": "2002-03-01", "reentry": "2030-01-01"},  # Still in orbit but decaying
        {"norad_id": 28485, "name": "ERS-2", "launch": "1995-04-21", "reentry": "2011-07-05"},
        
        # Japanese satellites
        {"norad_id": 27597, "name": "ADEOS-2", "launch": "2002-12-14", "reentry": "2012-08-27"},
        {"norad_id": 24278, "name": "ADEOS-1", "launch": "1996-08-17", "reentry": "2003-10-30"},
        
        # US military/reconnaissance
        {"norad_id": 20682, "name": "USA-69", "launch": "1990-06-08", "reentry": "2012-03-16"},
        {"norad_id": 22285, "name": "USA-89", "launch": "1992-12-02", "reentry": "2013-06-03"},
        
        # Upper stages and debris (short lifetimes)
        {"norad_id": 42949, "name": "CZ-3A-R/B", "launch": "2017-10-09", "reentry": "2018-01-31"},
        {"norad_id": 41748, "name": "CZ-4B-R/B", "launch": "2016-08-16", "reentry": "2016-11-13"},
        
        # Additional large objects
        {"norad_id": 13552, "name": "COSMOS-1402", "launch": "1982-08-30", "reentry": "1983-02-07"},
        {"norad_id": 11025, "name": "COSMOS-954", "launch": "1977-09-18", "reentry": "1978-01-24"},
        {"norad_id": 26070, "name": "PROGRES-M-34", "launch": "2000-04-25", "reentry": "2000-06-04"},
    ]
    
    print(f"\nTotal satellites to download: {len(satellites)}")
    print("\nStarting downloads...\n")
    
    all_tle_data = []
    successful_downloads = 0
    failed_downloads = []
    
    for idx, sat in enumerate(satellites, 1):
        print(f"[{idx}/{len(satellites)}] Downloading {sat['name']} (NORAD {sat['norad_id']})...")
        print(f"  Launch: {sat['launch']} → Reentry: {sat['reentry']}")
        
        try:
            # Download TLEs from launch to reentry using batch query approach
            # Space-Track limits to 100 TLEs per query, so we need to batch by time periods
            
            launch_dt = datetime.strptime(sat['launch'], '%Y-%m-%d')
            reentry_dt = datetime.strptime(sat['reentry'], '%Y-%m-%d')
            total_days = (reentry_dt - launch_dt).days
            
            # Batch queries in 365-day chunks (yearly)
            all_tles = []
            current_date = launch_dt
            
            while current_date < reentry_dt:
                batch_end = min(current_date + timedelta(days=365), reentry_dt)
                
                tles_batch = client.query_tle_history(
                    norad_id=sat['norad_id'],
                    start_date=current_date.strftime('%Y-%m-%d'),
                    end_date=batch_end.strftime('%Y-%m-%d'),
                    max_records=1000  # Get as many as possible per year
                )
                
                if tles_batch:
                    all_tles.extend(tles_batch)
                
                current_date = batch_end + timedelta(days=1)
                time.sleep(1)  # Rate limiting
            
            if all_tles:
                # Convert to DataFrame
                tle_df = pd.DataFrame(all_tles)
                
                # Parse key fields
                tle_df['satellite_norad_id'] = sat['norad_id']
                tle_df['satellite_name'] = sat['name']
                tle_df['launch_date'] = sat['launch']
                tle_df['reentry_date'] = sat['reentry']
                
                # Calculate days to reentry
                tle_df['EPOCH'] = pd.to_datetime(tle_df['EPOCH'])
                tle_df['Days_to_Reentry'] = (reentry_dt - tle_df['EPOCH']).dt.total_seconds() / 86400
                
                all_tle_data.append(tle_df)
                successful_downloads += 1
                print(f"  ✓ Downloaded {len(tle_df)} TLEs")
                print(f"  ✓ Lifetime range: {tle_df['Days_to_Reentry'].min():.1f} to {tle_df['Days_to_Reentry'].max():.1f} days")
            else:
                print(f"  ✗ No TLEs found")
                failed_downloads.append(sat['name'])
        
        except Exception as e:
            print(f"  ✗ Error: {str(e)}")
            failed_downloads.append(sat['name'])
        
        # Rate limiting
        time.sleep(2)
    
    # Combine all data
    if all_tle_data:
        print("\n" + "="*80)
        print("COMBINING DATA")
        print("="*80)
        
        combined_df = pd.concat(all_tle_data, ignore_index=True)
        
        # Sort by satellite and epoch
        combined_df = combined_df.sort_values(['satellite_name', 'EPOCH'])
        
        # Save to file
        output_path = 'data/processed/historical_tle_dataset_FULL_EXPANDED.csv'
        combined_df.to_csv(output_path, index=False)
        
        print(f"\n✓ Dataset saved: {output_path}")
        print(f"\n📊 DATASET STATISTICS:")
        print(f"  - Total TLEs: {len(combined_df):,}")
        print(f"  - Satellites: {combined_df['satellite_name'].nunique()}")
        print(f"  - Lifetime range: {combined_df['Days_to_Reentry'].min():.1f} to {combined_df['Days_to_Reentry'].max():.1f} days")
        print(f"  - Date range: {combined_df['EPOCH'].min()} to {combined_df['EPOCH'].max()}")
        
        print(f"\n🛰️ SATELLITES DOWNLOADED:")
        for sat, count in combined_df['satellite_name'].value_counts().items():
            lifetime_min = combined_df[combined_df['satellite_name']==sat]['Days_to_Reentry'].min()
            lifetime_max = combined_df[combined_df['satellite_name']==sat]['Days_to_Reentry'].max()
            print(f"  - {sat:20s}: {count:5d} TLEs ({lifetime_min:7.1f} to {lifetime_max:7.1f} days)")
        
        print(f"\n✓ Successful downloads: {successful_downloads}/{len(satellites)}")
        if failed_downloads:
            print(f"\n⚠ Failed downloads: {', '.join(failed_downloads)}")
        
        return combined_df
    else:
        print("\n✗ No data downloaded!")
        return None

if __name__ == "__main__":
    df = download_all_satellite_tles()
    
    if df is not None:
        print("\n" + "="*80)
        print("DOWNLOAD COMPLETE")
        print("="*80)
        print("\nNext steps:")
        print("1. Update experiments to use: data/processed/historical_tle_dataset_FULL_EXPANDED.csv")
        print("2. Run dataset adapter: python experiments/dataset_adapter.py")
        print("3. Execute experiments: python experiments/run_all_experiments.py")
