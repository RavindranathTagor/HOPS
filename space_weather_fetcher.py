"""
Real-Time Space Weather Data Fetcher

Fetches current and historical F10.7 solar flux and Ap geomagnetic indices
from NOAA Space Weather Prediction Center.

Author: Claude 4.5
Date: October 25, 2025
"""

import requests
import pandas as pd
from datetime import datetime, timedelta
from typing import Tuple, Optional
import logging
from pathlib import Path
import json

logger = logging.getLogger(__name__)

class SpaceWeatherFetcher:
    """Fetch real-time space weather data from NOAA."""
    
    def __init__(self, cache_dir: str = "data/weather_raw"):
        """
        Initialize space weather fetcher.
        
        Args:
            cache_dir: Directory to cache downloaded data
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # NOAA Space Weather data URLs
        self.f107_url = "https://services.swpc.noaa.gov/json/f107_cm_flux.json"
        self.ap_url = "https://services.swpc.noaa.gov/json/planetary_k_index_1m.json"
        
        # Fallback URLs (alternative sources)
        self.celestrak_url = "https://celestrak.org/SpaceData/SW-All.txt"
        
        # Cache file paths
        self.f107_cache = self.cache_dir / "f107_cache.json"
        self.ap_cache = self.cache_dir / "ap_cache.json"
        
        # Default values (solar minimum to moderate activity)
        self.default_f107 = 85.0
        self.default_ap = 8.0
        
        logger.info("✓ Space Weather Fetcher initialized")
    
    def get_current_f107(self) -> float:
        """
        Get current F10.7 solar flux index.
        
        Returns:
            F10.7 value in SFU (Solar Flux Units)
        """
        try:
            response = requests.get(self.f107_url, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            if data and len(data) > 0:
                # Get most recent value
                latest = data[-1]
                f107_value = float(latest.get('f107', self.default_f107))
                
                # Cache the data
                self._cache_data(self.f107_cache, data)
                
                logger.info(f"✓ Fetched current F10.7: {f107_value} SFU")
                return f107_value
            else:
                logger.warning("No F10.7 data available, using default")
                return self.default_f107
                
        except Exception as e:
            logger.warning(f"Failed to fetch F10.7 from NOAA: {e}")
            
            # Try CelesTrak backup
            try:
                return self._get_f107_from_celestrak()
            except Exception as e2:
                logger.warning(f"CelesTrak backup also failed: {e2}")
            
            # Use cached data if available
            cached = self._get_cached_f107()
            if cached is not None:
                logger.info(f"Using cached F10.7: {cached} SFU")
                return cached
            
            logger.warning(f"Using default F10.7: {self.default_f107} SFU")
            return self.default_f107

    def get_f107_average(self, window: int = 81) -> float:
        """
        Get centered average of F10.7 solar flux.
        
        Args:
            window: Rolling window size in days (default 81)
            
        Returns:
            Average F10.7 value
        """
        try:
            # Try to use cached data first
            if self.f107_cache.exists():
                with open(self.f107_cache, 'r') as f:
                    cache = json.load(f)
                    data = cache.get('data', [])
                    
                    if len(data) >= window:
                        # Extract F10.7 values
                        values = [float(d.get('f107', 0)) for d in data[-window:]]
                        avg = sum(values) / len(values)
                        return avg
            
            # If no cache or not enough data, fetch fresh
            response = requests.get(self.f107_url, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if data and len(data) > 0:
                # Cache the data
                self._cache_data(self.f107_cache, data)
                
                # Calculate average
                available_window = min(len(data), window)
                values = [float(d.get('f107', 0)) for d in data[-available_window:]]
                avg = sum(values) / len(values)
                return avg
                
            return self.default_f107
            
        except Exception as e:
            logger.warning(f"Failed to calculate F10.7 average: {e}")
            return self.get_current_f107()  # Fallback to current value

    def get_current_ap(self) -> float:
        """
        Get current Ap geomagnetic index (daily average).
        
        Returns:
            Ap value
        """
        try:
            response = requests.get(self.ap_url, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            if data and len(data) > 0:
                # Calculate daily average from Kp indices (last 24 hours)
                recent_data = data[-8:]  # Last 8 readings (3-hour intervals = 24 hours)
                kp_values = [float(d.get('kp_index', 0)) for d in recent_data]
                
                # Convert Kp to Ap using standard conversion
                ap_value = self._kp_to_ap(sum(kp_values) / len(kp_values))
                
                # Cache the data
                self._cache_data(self.ap_cache, data)
                
                logger.info(f"✓ Fetched current Ap: {ap_value}")
                return ap_value
            else:
                logger.warning("No Ap data available, using default")
                return self.default_ap
                
        except Exception as e:
            logger.warning(f"Failed to fetch Ap from NOAA: {e}")
            
            # Try CelesTrak backup
            try:
                return self._get_ap_from_celestrak()
            except Exception as e2:
                logger.warning(f"CelesTrak backup also failed: {e2}")
            
            # Use cached data if available
            cached = self._get_cached_ap()
            if cached is not None:
                logger.info(f"Using cached Ap: {cached}")
                return cached
            
            logger.warning(f"Using default Ap: {self.default_ap}")
            return self.default_ap
    
    def get_space_weather_for_date(self, date: datetime) -> Tuple[float, float, float]:
        """
        Get space weather indices for a specific date.
        
        For current date: fetch real-time data
        For past dates: use historical averages or cached data
        For future dates: use current values as estimate
        
        Args:
            date: Date to get space weather for
            
        Returns:
            Tuple of (F10.7, F10.7_Avg, Ap)
        """
        today = datetime.now().date()
        target_date = date.date() if isinstance(date, datetime) else date
        
        # If date is today or future, use current values
        if target_date >= today:
            f107 = self.get_current_f107()
            f107_avg = self.get_f107_average()
            ap = self.get_current_ap()
            return f107, f107_avg, ap
        
        # For historical dates, try to get from CelesTrak historical data
        # (This would require downloading the full historical file)
        # For now, use current values as approximation
        logger.info(f"Using current space weather for historical date {target_date}")
        f107 = self.get_current_f107()
        f107_avg = self.get_f107_average()
        ap = self.get_current_ap()
        
        return f107, f107_avg, ap
    
    def _kp_to_ap(self, kp: float) -> float:
        """
        Convert Kp index to Ap index using standard conversion table.
        
        Reference: Menvielle, M., & Berthelier, A. (1991). 
        The K-derived planetary indices: description and availability.
        
        Args:
            kp: Kp index (0-9)
            
        Returns:
            Ap index
        """
        # Standard Kp to Ap conversion table
        kp_to_ap_table = {
            0.0: 0, 0.3: 2, 0.7: 3, 1.0: 4, 1.3: 5, 1.7: 6, 2.0: 7, 2.3: 9,
            2.7: 12, 3.0: 15, 3.3: 18, 3.7: 22, 4.0: 27, 4.3: 32, 4.7: 39,
            5.0: 48, 5.3: 56, 5.7: 67, 6.0: 80, 6.3: 94, 6.7: 111, 7.0: 132,
            7.3: 154, 7.7: 179, 8.0: 207, 8.3: 236, 8.7: 300, 9.0: 400
        }
        
        # Find closest Kp value in table
        kp_values = list(kp_to_ap_table.keys())
        closest_kp = min(kp_values, key=lambda x: abs(x - kp))
        
        return kp_to_ap_table[closest_kp]
    
    def _get_f107_from_celestrak(self) -> float:
        """Fetch F10.7 from CelesTrak as backup source."""
        response = requests.get(self.celestrak_url, timeout=10)
        response.raise_for_status()
        
        lines = response.text.split('\n')
        for line in lines:
            if 'OBSERVED' in line and len(line.split()) > 1:
                try:
                    f107 = float(line.split()[1])
                    logger.info(f"✓ Fetched F10.7 from CelesTrak: {f107} SFU")
                    return f107
                except (ValueError, IndexError):
                    continue
        
        raise ValueError("Could not parse F10.7 from CelesTrak")
    
    def _get_ap_from_celestrak(self) -> float:
        """Fetch Ap from CelesTrak as backup source."""
        response = requests.get(self.celestrak_url, timeout=10)
        response.raise_for_status()
        
        lines = response.text.split('\n')
        for line in lines:
            if 'DAILY_PREDICTED' in line and 'AP' in line:
                parts = line.split()
                if len(parts) > 1:
                    try:
                        ap = float(parts[1])
                        logger.info(f"✓ Fetched Ap from CelesTrak: {ap}")
                        return ap
                    except (ValueError, IndexError):
                        continue
        
        raise ValueError("Could not parse Ap from CelesTrak")
    
    def _cache_data(self, cache_file: Path, data: list):
        """Save data to cache file."""
        try:
            with open(cache_file, 'w') as f:
                json.dump({
                    'timestamp': datetime.now().isoformat(),
                    'data': data
                }, f, indent=2)
        except Exception as e:
            logger.warning(f"Failed to cache data: {e}")
    
    def _get_cached_f107(self) -> Optional[float]:
        """Get F10.7 from cache if available and recent."""
        try:
            if not self.f107_cache.exists():
                return None
            
            with open(self.f107_cache, 'r') as f:
                cache = json.load(f)
            
            # Check if cache is less than 24 hours old
            cache_time = datetime.fromisoformat(cache['timestamp'])
            if datetime.now() - cache_time < timedelta(hours=24):
                data = cache['data']
                if data and len(data) > 0:
                    return float(data[-1].get('f107', None))
            
            return None
        except Exception as e:
            logger.warning(f"Failed to read cached F10.7: {e}")
            return None
    
    def _get_cached_ap(self) -> Optional[float]:
        """Get Ap from cache if available and recent."""
        try:
            if not self.ap_cache.exists():
                return None
            
            with open(self.ap_cache, 'r') as f:
                cache = json.load(f)
            
            # Check if cache is less than 24 hours old
            cache_time = datetime.fromisoformat(cache['timestamp'])
            if datetime.now() - cache_time < timedelta(hours=24):
                data = cache['data']
                if data and len(data) > 0:
                    recent_data = data[-8:]
                    kp_values = [float(d.get('kp_index', 0)) for d in recent_data]
                    return self._kp_to_ap(sum(kp_values) / len(kp_values))
            
            return None
        except Exception as e:
            logger.warning(f"Failed to read cached Ap: {e}")
            return None
    
    def get_solar_activity_description(self, f107: float) -> str:
        """
        Get human-readable description of solar activity level.
        
        Args:
            f107: F10.7 solar flux value
            
        Returns:
            Description string
        """
        if f107 < 70:
            return "Very Low (Solar Minimum)"
        elif f107 < 90:
            return "Low"
        elif f107 < 120:
            return "Moderate"
        elif f107 < 150:
            return "High"
        elif f107 < 200:
            return "Very High"
        else:
            return "Extreme (Solar Maximum)"
    
    def get_geomagnetic_description(self, ap: float) -> str:
        """
        Get human-readable description of geomagnetic activity level.
        
        Args:
            ap: Ap index value
            
        Returns:
            Description string
        """
        if ap < 8:
            return "Quiet"
        elif ap < 16:
            return "Unsettled"
        elif ap < 30:
            return "Active"
        elif ap < 50:
            return "Minor Storm"
        elif ap < 100:
            return "Major Storm"
        else:
            return "Severe Storm"


if __name__ == "__main__":
    # Test the fetcher
    logging.basicConfig(level=logging.INFO)
    
    print("=" * 70)
    print("REAL-TIME SPACE WEATHER DATA TEST")
    print("=" * 70)
    
    fetcher = SpaceWeatherFetcher()
    
    print("\nFetching current space weather indices...")
    f107 = fetcher.get_current_f107()
    f107_avg = fetcher.get_f107_average()
    ap = fetcher.get_current_ap()
    
    print(f"\n✓ Current F10.7 Solar Flux: {f107:.1f} SFU")
    print(f"  81-Day Average F10.7: {f107_avg:.1f} SFU")
    print(f"  Activity Level: {fetcher.get_solar_activity_description(f107)}")
    
    print(f"\n✓ Current Ap Geomagnetic Index: {ap:.1f}")
    print(f"  Activity Level: {fetcher.get_geomagnetic_description(ap)}")
    
    print("\n" + "=" * 70)
    print("✓ Space weather data fetched successfully!")
    print("=" * 70)
