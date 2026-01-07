"""
Solar Cycle Model for Long-Term Orbital Lifetime Prediction

This module provides future solar flux (F10.7) and geomagnetic (Ap) predictions
using official NOAA Space Weather Prediction Center (SWPC) data.
It falls back to a simplified sinusoidal model if online data is unavailable.

Author: Claude 4.5
Date: November 24, 2025
"""

import numpy as np
import requests
import json
from pathlib import Path
from datetime import datetime, timedelta
from scipy.interpolate import interp1d

class SolarCycleModel:
    """
    Predicts future solar activity (F10.7) using NOAA SWPC predictions.
    """
    
    def __init__(self, cache_file: str = 'data/noaa_solar_cycle_prediction.json'):
        self.cache_file = Path(cache_file)
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.noaa_url = "https://services.swpc.noaa.gov/json/solar-cycle/predicted-solar-cycle.json"
        
        # Load data
        self.data = self._load_data()
        
        # Prepare interpolation functions
        if self.data:
            self._prepare_interpolation()
        else:
            print("Warning: Using fallback sinusoidal model (NOAA data unavailable)")
            self.f107_interp = None
            
        # Fallback Model Parameters (Cycle 25)
        self.cycle_period_years = 11.0
        self.cycle_start_date = datetime(2019, 12, 1)
        self.f107_min = 70.0
        self.f107_max = 180.0
        self.f107_avg = (self.f107_max + self.f107_min) / 2.0
        self.f107_amp = (self.f107_max - self.f107_min) / 2.0
        self.ap_avg = 12.0
        self.ap_amp = 8.0

    def _load_data(self):
        """Load NOAA data from API or cache."""
        # Try fetching from API
        try:
            response = requests.get(self.noaa_url, timeout=5)
            response.raise_for_status()
            data = response.json()
            
            # Save to cache
            with open(self.cache_file, 'w') as f:
                json.dump(data, f)
            print("✓ Loaded solar cycle data from NOAA SWPC")
            return data
        except Exception as e:
            print(f"Warning: Could not fetch NOAA data: {e}")
            
        # Try loading from cache
        if self.cache_file.exists():
            try:
                with open(self.cache_file, 'r') as f:
                    data = json.load(f)
                print("✓ Loaded solar cycle data from local cache")
                return data
            except Exception as e:
                print(f"Error reading cache: {e}")
                
        return None

    def _prepare_interpolation(self):
        """Create interpolation functions from JSON data."""
        dates = []
        f107_vals = []
        
        for entry in self.data:
            # Parse "YYYY-MM"
            dt = datetime.strptime(entry['time-tag'], '%Y-%m')
            # Set to middle of month
            dt = dt + timedelta(days=15)
            
            dates.append(dt.timestamp())
            f107_vals.append(float(entry['predicted_f10.7']))
            
        # Create linear interpolator
        self.f107_interp = interp1d(dates, f107_vals, kind='linear', fill_value="extrapolate")
        self.min_date = dates[0]
        self.max_date = dates[-1]

    def get_f107(self, date: datetime) -> float:
        """
        Get predicted F10.7 for a specific date.
        """
        # Use NOAA data if available
        if self.f107_interp:
            ts = date.timestamp()
            # Allow extrapolation within reasonable bounds (e.g. +/- 5 years from data range)
            # The linear interpolator is configured to extrapolate
            if ts >= self.min_date - 157680000 and ts <= self.max_date + 157680000: # +/- 5 years
                return float(self.f107_interp(ts))
        
        # Fallback to sinusoidal model
        return self._get_f107_fallback(date)

    def _get_f107_fallback(self, date: datetime) -> float:
        """Sinusoidal fallback model."""
        days_since_start = (date - self.cycle_start_date).days
        years_since_start = days_since_start / 365.25
        phase = 2 * np.pi * (years_since_start / self.cycle_period_years)
        f107 = self.f107_avg - self.f107_amp * np.cos(phase)
        return max(65.0, f107)

    def get_ap(self, date: datetime) -> float:
        """
        Get predicted Ap index. 
        NOAA prediction file doesn't always have Ap, so we use a correlation or simple model.
        """
        # Simple correlation: Ap roughly follows F10.7 but is 'spikier'
        # We'll use the phase model for Ap as it's safer than guessing from F10.7
        days_since_start = (date - self.cycle_start_date).days
        years_since_start = days_since_start / 365.25
        phase = 2 * np.pi * (years_since_start / self.cycle_period_years)
        
        ap = self.ap_avg - self.ap_amp * np.cos(phase)
        return max(5.0, ap)

if __name__ == "__main__":
    # Test the model
    model = SolarCycleModel()
    start = datetime.now()
    print(f"{'Date':<12} {'F10.7 (NOAA)':<15} {'Ap':<10}")
    print("-" * 40)
    for i in range(0, 24, 2): # Every 2 months for 4 years
        d = start + timedelta(days=i*30)
        f = model.get_f107(d)
        a = model.get_ap(d)
        print(f"{d.strftime('%Y-%m-%d'):<12} {f:<15.1f} {a:<10.1f}")
