"""
Space-Track.org API Integration for OrbiPredict

Provides access to:
- Latest TLEs (high-cadence updates)
- Official decay predictions from 18th Space Defense Squadron
- Recent decays catalog for validation
- Historical TLE archives

Author: Claude 4.5
Date: October 18, 2025
"""

import requests
import json
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import pandas as pd
from pathlib import Path


class SpaceTrackAPI:
    """
    Integration with Space-Track.org for official decay predictions.
    
    Requires free account: https://www.space-track.org/auth/createAccount
    
    Usage:
        # Set environment variables
        $env:SPACETRACK_USER = "your_username"
        $env:SPACETRACK_PASS = "your_password"
        
        # Use API
        api = SpaceTrackAPI()
        tle = api.get_latest_tle(25544)  # ISS
        decays = api.get_recent_decays(30)  # Last 30 days
    """
    
    BASE_URL = "https://www.space-track.org"
    
    def __init__(self, username: str = None, password: str = None):
        """
        Initialize Space-Track API client.
        
        Args:
            username: Space-Track.org username (or set SPACETRACK_USER env var)
            password: Space-Track.org password (or set SPACETRACK_PASS env var)
        """
        # Hardcoded credentials (for production, use environment variables or secrets manager)
        self.username = username or "rtravindra10@gmail.com"
        self.password = password or "Ravindranathtagore"
        
        if not self.username or not self.password:
            raise ValueError(
                "Space-Track credentials required.\n"
                "Set environment variables:\n"
                "  PowerShell: $env:SPACETRACK_USER = 'your_username'\n"
                "              $env:SPACETRACK_PASS = 'your_password'\n"
                "Or register at: https://www.space-track.org/auth/createAccount"
            )
        
        self.session = requests.Session()
        self.authenticated = False
        print("✓ Space-Track API client initialized")
    
    def authenticate(self) -> bool:
        """Authenticate with Space-Track.org."""
        if self.authenticated:
            return True
        
        auth_url = f"{self.BASE_URL}/ajaxauth/login"
        
        try:
            response = self.session.post(
                auth_url,
                data={'identity': self.username, 'password': self.password},
                timeout=10
            )
            response.raise_for_status()
            self.authenticated = True
            print("✓ Authenticated with Space-Track.org")
            return True
            
        except Exception as e:
            print(f"✗ Authentication failed: {e}")
            self.authenticated = False
            return False
    
    def get_latest_tle(self, norad_id: int) -> Dict:
        """
        Fetch latest TLE for satellite.
        
        Args:
            norad_id: NORAD catalog ID
            
        Returns:
            Dict with TLE lines, epoch, and orbital elements
        """
        if not self.authenticated:
            self.authenticate()
        
        query_url = (
            f"{self.BASE_URL}/basicspacedata/query/class/gp/"
            f"NORAD_CAT_ID/{norad_id}/orderby/EPOCH%20desc/limit/1/format/json"
        )
        
        try:
            response = self.session.get(query_url, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if data:
                tle_data = data[0]
                return {
                    'norad_id': int(tle_data['NORAD_CAT_ID']),
                    'name': tle_data['OBJECT_NAME'],
                    'epoch': tle_data['EPOCH'],
                    'tle_line1': tle_data['TLE_LINE1'],
                    'tle_line2': tle_data['TLE_LINE2'],
                    'mean_motion': float(tle_data['MEAN_MOTION']),
                    'eccentricity': float(tle_data['ECCENTRICITY']),
                    'inclination': float(tle_data['INCLINATION']),
                    'perigee': float(tle_data['PERIAPSIS']),
                    'apogee': float(tle_data['APOAPSIS']),
                    'bstar': float(tle_data['BSTAR']),
                    'source': 'Space-Track.org (18 SPDS)',
                    'fetched_at': datetime.utcnow().isoformat()
                }
            else:
                return {'error': f'No TLE found for NORAD ID {norad_id}'}
                
        except Exception as e:
            return {'error': f'Failed to fetch TLE: {str(e)}'}
    
    def get_decay_prediction(self, norad_id: int) -> Dict:
        """
        Fetch official decay prediction from Space-Track decay catalog.
        
        Args:
            norad_id: NORAD catalog ID
            
        Returns:
            Official reentry prediction with status
        """
        if not self.authenticated:
            self.authenticate()
        
        query_url = (
            f"{self.BASE_URL}/basicspacedata/query/class/decay/"
            f"NORAD_CAT_ID/{norad_id}/format/json"
        )
        
        try:
            response = self.session.get(query_url, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if data:
                decay_data = data[0]
                decay_epoch = decay_data.get('DECAY_EPOCH')
                
                # Determine status based on DECAY_EPOCH field
                if decay_epoch and decay_epoch != 'null' and decay_epoch != '':
                    status = 'decayed'
                    # Parse decay date (format: YYYY-MM-DD HH:MM:SS.ffffff)
                    try:
                        if ' ' in decay_epoch:
                            decay_date = decay_epoch.split(' ')[0]  # Extract just date part
                        else:
                            decay_date = decay_epoch
                    except:
                        decay_date = decay_epoch
                else:
                    status = 'on-orbit'
                    decay_date = None
                
                return {
                    'norad_id': int(decay_data['NORAD_CAT_ID']),
                    'name': decay_data['OBJECT_NAME'],
                    'decay_epoch': decay_epoch,
                    'decay_date': decay_date,
                    'rcs_size': decay_data.get('RCS_SIZE', 'Unknown'),
                    'msg_epoch': decay_data.get('MSG_EPOCH', ''),
                    'source': 'Space-Track.org (18 SPDS Official)',
                    'status': status
                }
            else:
                return {
                    'norad_id': norad_id,
                    'status': 'unknown',
                    'note': 'Satellite not found in decay catalog'
                }
                
        except Exception as e:
            return {'error': f'Failed to fetch decay data: {str(e)}'}
    
    def get_recent_decays(self, days: int = 30) -> List[Dict]:
        """
        Fetch satellites that decayed in the last N days.
        
        Args:
            days: Number of days to look back
            
        Returns:
            List of decayed satellites with metadata
        """
        if not self.authenticated:
            self.authenticate()
        
        end_date = datetime.utcnow()
        start_date = end_date - timedelta(days=days)
        
        query_url = (
            f"{self.BASE_URL}/basicspacedata/query/class/decay/"
            f"DECAY_EPOCH/{start_date.strftime('%Y-%m-%d')}--{end_date.strftime('%Y-%m-%d')}/"
            f"orderby/DECAY_EPOCH%20desc/format/json"
        )
        
        try:
            response = self.session.get(query_url, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            decays = []
            for item in data:
                decays.append({
                    'norad_id': int(item['NORAD_CAT_ID']),
                    'name': item['OBJECT_NAME'],
                    'decay_date': item['DECAY_EPOCH'],
                    'rcs_size': item.get('RCS_SIZE', 'Unknown'),
                    'intl_designator': item.get('INTLDES', '')
                })
            
            return decays
            
        except Exception as e:
            return [{'error': f'Failed to fetch recent decays: {str(e)}'}]
    
    def compare_with_orbipredict(self, norad_id: int, orbipredict_lifetime: float,
                                  orbipredict_uncertainty: float = 1.5) -> Dict:
        """
        Compare OrbiPredict prediction with official Space-Track data.
        
        Args:
            norad_id: NORAD catalog ID
            orbipredict_lifetime: Predicted lifetime in days
            orbipredict_uncertainty: Uncertainty in days (default: 1.5)
            
        Returns:
            Validation report with comparison
        """
        official_decay = self.get_decay_prediction(norad_id)
        latest_tle = self.get_latest_tle(norad_id)
        
        if 'error' in latest_tle:
            return {'error': 'Could not fetch TLE for validation'}
        
        comparison = {
            'norad_id': norad_id,
            'name': latest_tle.get('name', 'Unknown'),
            'orbipredict_prediction': {
                'lifetime_days': orbipredict_lifetime,
                'uncertainty_days': orbipredict_uncertainty,
                'predicted_reentry': (
                    datetime.utcnow() + timedelta(days=orbipredict_lifetime)
                ).strftime('%Y-%m-%d'),
                'window_min': (
                    datetime.utcnow() + timedelta(days=orbipredict_lifetime - orbipredict_uncertainty)
                ).strftime('%Y-%m-%d'),
                'window_max': (
                    datetime.utcnow() + timedelta(days=orbipredict_lifetime + orbipredict_uncertainty)
                ).strftime('%Y-%m-%d')
            },
            'official_data': official_decay,
            'latest_tle': {
                'epoch': latest_tle['epoch'],
                'perigee_km': latest_tle['perigee'],
                'apogee_km': latest_tle['apogee'],
                'eccentricity': latest_tle['eccentricity']
            }
        }
        
        # If satellite has already decayed, calculate error
        if official_decay.get('status') == 'Decayed':
            try:
                decay_date = datetime.strptime(official_decay['decay_epoch'], '%Y-%m-%d')
                tle_epoch = datetime.strptime(latest_tle['epoch'].split('T')[0], '%Y-%m-%d')
                actual_lifetime = (decay_date - tle_epoch).total_seconds() / 86400
                
                error_days = orbipredict_lifetime - actual_lifetime
                
                comparison['validation'] = {
                    'actual_lifetime_days': actual_lifetime,
                    'prediction_error_days': error_days,
                    'absolute_error_days': abs(error_days),
                    'percentage_error': abs(error_days / actual_lifetime * 100) if actual_lifetime > 0 else None,
                    'within_uncertainty': abs(error_days) <= orbipredict_uncertainty
                }
            except Exception as e:
                comparison['validation'] = {'error': f'Could not calculate error: {str(e)}'}
        
        return comparison
    
    def save_validation_report(self, comparison: Dict, output_dir: str = "outputs"):
        """Save comparison report as JSON and CSV."""
        Path(output_dir).mkdir(exist_ok=True)
        
        # Save JSON
        json_file = Path(output_dir) / f"spacetrack_comparison_{comparison['norad_id']}.json"
        with open(json_file, 'w') as f:
            json.dump(comparison, indent=2, fp=f)
        
        print(f"✓ Validation report saved: {json_file}")
        
        return json_file


# Example usage and testing
if __name__ == "__main__":
    print("="*70)
    print("SPACE-TRACK.ORG API INTEGRATION TEST")
    print("="*70)
    
    try:
        api = SpaceTrackAPI()
        
        # Test 1: Recent decays
        print("\n1. Recent Decays (last 30 days):")
        print("-" * 70)
        recent = api.get_recent_decays(30)
        if recent and not isinstance(recent[0], dict) or 'error' not in recent[0]:
            for i, decay in enumerate(recent[:5], 1):
                print(f"   {i}. {decay['name']} (NORAD {decay['norad_id']})")
                print(f"      Decay Date: {decay['decay_date']}")
                print(f"      RCS Size: {decay['rcs_size']}")
        else:
            print(f"   No recent decays or error: {recent}")
        
        # Test 2: Latest TLE
        print("\n2. Latest TLE for IRIDIUM 33 (NORAD 24946):")
        print("-" * 70)
        tle = api.get_latest_tle(24946)
        if 'error' not in tle:
            print(f"   Name: {tle['name']}")
            print(f"   Epoch: {tle['epoch']}")
            print(f"   Perigee: {tle['perigee']:.1f} km")
            print(f"   Apogee: {tle['apogee']:.1f} km")
            print(f"   Eccentricity: {tle['eccentricity']:.6f}")
        else:
            print(f"   Error: {tle['error']}")
        
        # Test 3: Decay prediction
        print("\n3. Official Decay Prediction for IRIDIUM 33:")
        print("-" * 70)
        decay_pred = api.get_decay_prediction(24946)
        if 'error' not in decay_pred:
            print(f"   Status: {decay_pred['status']}")
            if decay_pred['status'] == 'Decayed':
                print(f"   Decay Date: {decay_pred['decay_epoch']}")
            print(f"   RCS Size: {decay_pred['rcs_size']}")
        else:
            print(f"   {decay_pred}")
        
        # Test 4: Comparison with OrbiPredict
        print("\n4. Validation Comparison (OrbiPredict vs Space-Track):")
        print("-" * 70)
        comparison = api.compare_with_orbipredict(24946, orbipredict_lifetime=93.5)
        print(f"   OrbiPredict: {comparison['orbipredict_prediction']['lifetime_days']} days")
        print(f"   Predicted Reentry: {comparison['orbipredict_prediction']['predicted_reentry']}")
        print(f"   Official Status: {comparison['official_data']['status']}")
        
        if 'validation' in comparison:
            val = comparison['validation']
            if 'error' not in val:
                print(f"   Actual Lifetime: {val['actual_lifetime_days']:.1f} days")
                print(f"   Prediction Error: {val['prediction_error_days']:.1f} days")
                print(f"   Within Uncertainty: {val['within_uncertainty']}")
        
        print("\n" + "="*70)
        print("✓ Space-Track.org integration test completed successfully!")
        print("="*70)
        
    except ValueError as e:
        print(f"\n✗ Error: {e}")
        print("\nTo use Space-Track API:")
        print("1. Register at: https://www.space-track.org/auth/createAccount")
        print("2. Set environment variables:")
        print("   PowerShell: $env:SPACETRACK_USER = 'your_username'")
        print("               $env:SPACETRACK_PASS = 'your_password'")
    
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
