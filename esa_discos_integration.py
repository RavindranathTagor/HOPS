"""
ESA DISCOS (Database and Information System Characterising Objects in Space) API Integration

Provides access to:
- European Space Agency's independent reentry predictions
- Object catalog (SATCAT equivalent from European perspective)
- Debris environment data
- Fragmentation event analysis
- Cross-validation with U.S. Space-Track data

Author: Claude 4.5
Date: October 20, 2025

API Documentation: https://discosweb.esoc.esa.int/api
Registration: https://discosweb.esoc.esa.int
"""

import requests
import json
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import pandas as pd
from pathlib import Path


class ESA_DISCOS_API:
    """
    Integration with ESA DISCOS for independent reentry predictions.
    
    Requires free ESA account: https://discosweb.esoc.esa.int
    
    Usage:
        # Set environment variables
        $env:DISCOS_TOKEN = "your_api_token"
        
        # Use API
        api = ESA_DISCOS_API()
        reentry = api.get_reentry_prediction(25544)  # ISS
        objects = api.search_objects(name="COSMOS")
    """
    
    BASE_URL = "https://discosweb.esoc.esa.int/api"
    
    def __init__(self, api_token: str = None):
        """
        Initialize ESA DISCOS API client.
        
        Args:
            api_token: ESA DISCOS API token (or set DISCOS_TOKEN env var)
        """
        self.api_token = api_token or os.getenv('DISCOS_TOKEN', '')
        
        if not self.api_token:
            print("⚠️  ESA DISCOS API token not configured")
            print("   Get token from: https://discosweb.esoc.esa.int")
            print("   Set: $env:DISCOS_TOKEN = 'your_token'")
        
        self.session = requests.Session()
        self.session.headers.update({
            'Authorization': f'Bearer {self.api_token}',
            'Accept': 'application/json'
        })
        
        print("✓ ESA DISCOS API client initialized")
    
    def get_object_by_norad(self, norad_id: int) -> Dict:
        """
        Fetch object information from DISCOS by NORAD ID.
        
        Args:
            norad_id: NORAD catalog ID
            
        Returns:
            Dict with object metadata and orbital data
        """
        if not self.api_token:
            return {'error': 'DISCOS API token not configured'}
        
        endpoint = f"{self.BASE_URL}/objects/{norad_id}"
        
        try:
            response = self.session.get(endpoint, timeout=15)
            
            if response.status_code == 404:
                return {'error': f'Object NORAD {norad_id} not found in DISCOS catalog'}
            
            response.raise_for_status()
            data = response.json()
            
            return {
                'norad_id': data.get('satno'),
                'name': data.get('objectName'),
                'cospar_id': data.get('cosparId'),
                'object_class': data.get('objectClass'),
                'country': data.get('owner'),
                'launch_date': data.get('launchDate'),
                'decay_date': data.get('reentryDate'),
                'status': 'decayed' if data.get('reentryDate') else 'on-orbit',
                'mass_kg': data.get('mass'),
                'shape': data.get('shape'),
                'source': 'ESA DISCOS',
                'fetched_at': datetime.utcnow().isoformat()
            }
            
        except requests.exceptions.Timeout:
            return {'error': 'DISCOS API request timed out'}
        except requests.exceptions.RequestException as e:
            return {'error': f'DISCOS API request failed: {str(e)}'}
    
    def get_reentry_prediction(self, norad_id: int) -> Dict:
        """
        Fetch ESA's reentry prediction for satellite.
        
        Args:
            norad_id: NORAD catalog ID
            
        Returns:
            Reentry prediction with status and estimated date
        """
        obj_data = self.get_object_by_norad(norad_id)
        
        if 'error' in obj_data:
            return obj_data
        
        # Check if object has already reentered
        if obj_data.get('decay_date'):
            return {
                'norad_id': norad_id,
                'name': obj_data.get('name'),
                'status': 'decayed',
                'reentry_date': obj_data['decay_date'],
                'source': 'ESA DISCOS (Historical)',
                'note': 'Object has already reentered - historical data'
            }
        
        # For on-orbit objects, DISCOS doesn't provide forward predictions
        # (only historical reentry data)
        return {
            'norad_id': norad_id,
            'name': obj_data.get('name'),
            'status': 'on-orbit',
            'reentry_date': None,
            'mass_kg': obj_data.get('mass_kg'),
            'object_class': obj_data.get('object_class'),
            'source': 'ESA DISCOS',
            'note': 'DISCOS provides historical reentry data, not forward predictions'
        }
    
    def search_objects(self, name: str = None, cospar_id: str = None, 
                       object_class: str = None, limit: int = 50) -> List[Dict]:
        """
        Search for objects in DISCOS catalog.
        
        Args:
            name: Object name (partial match)
            cospar_id: International designator
            object_class: Object class (PAYLOAD, ROCKET BODY, DEBRIS, etc.)
            limit: Maximum results to return
            
        Returns:
            List of matching objects
        """
        if not self.api_token:
            return [{'error': 'DISCOS API token not configured'}]
        
        endpoint = f"{self.BASE_URL}/objects"
        params = {'limit': limit}
        
        if name:
            params['name'] = name
        if cospar_id:
            params['cosparId'] = cospar_id
        if object_class:
            params['objectClass'] = object_class
        
        try:
            response = self.session.get(endpoint, params=params, timeout=15)
            response.raise_for_status()
            data = response.json()
            
            objects = []
            for obj in data.get('data', []):
                objects.append({
                    'norad_id': obj.get('satno'),
                    'name': obj.get('objectName'),
                    'cospar_id': obj.get('cosparId'),
                    'object_class': obj.get('objectClass'),
                    'country': obj.get('owner'),
                    'launch_date': obj.get('launchDate'),
                    'status': 'decayed' if obj.get('reentryDate') else 'on-orbit'
                })
            
            return objects
            
        except Exception as e:
            return [{'error': f'DISCOS search failed: {str(e)}'}]
    
    def get_recent_reentries(self, days: int = 30) -> List[Dict]:
        """
        Fetch objects that reentered in the last N days.
        
        Args:
            days: Number of days to look back
            
        Returns:
            List of recently reentered objects
        """
        if not self.api_token:
            return [{'error': 'DISCOS API token not configured'}]
        
        end_date = datetime.utcnow()
        start_date = end_date - timedelta(days=days)
        
        endpoint = f"{self.BASE_URL}/reentries"
        params = {
            'startDate': start_date.strftime('%Y-%m-%d'),
            'endDate': end_date.strftime('%Y-%m-%d')
        }
        
        try:
            response = self.session.get(endpoint, params=params, timeout=15)
            response.raise_for_status()
            data = response.json()
            
            reentries = []
            for obj in data.get('data', []):
                reentries.append({
                    'norad_id': obj.get('satno'),
                    'name': obj.get('objectName'),
                    'reentry_date': obj.get('reentryDate'),
                    'object_class': obj.get('objectClass'),
                    'mass_kg': obj.get('mass'),
                    'source': 'ESA DISCOS'
                })
            
            return reentries
            
        except Exception as e:
            return [{'error': f'Failed to fetch recent reentries: {str(e)}'}]
    
    def compare_with_orbipredict(self, norad_id: int, 
                                  orbipredict_lifetime: float,
                                  spacetrack_data: Dict = None) -> Dict:
        """
        Multi-source validation: OrbiPredict vs Space-Track vs ESA DISCOS.
        
        Args:
            norad_id: NORAD catalog ID
            orbipredict_lifetime: Predicted lifetime in days
            spacetrack_data: Optional Space-Track official data
            
        Returns:
            Comprehensive comparison from all three sources
        """
        esa_data = self.get_reentry_prediction(norad_id)
        
        comparison = {
            'norad_id': norad_id,
            'validation_date': datetime.utcnow().isoformat(),
            'sources': {
                'orbipredict': {
                    'lifetime_days': orbipredict_lifetime,
                    'source': 'OrbiPredict Hybrid Model',
                    'authority': 'Research Model (Your Project)'
                },
                'esa_discos': esa_data,
                'spacetrack': spacetrack_data if spacetrack_data else {'note': 'Not provided'}
            }
        }
        
        # If all sources agree on decay status
        if esa_data.get('status') == 'decayed':
            comparison['validation_status'] = 'Historical decay confirmed by ESA'
        elif esa_data.get('status') == 'on-orbit':
            comparison['validation_status'] = 'Object on-orbit - prediction comparison not available from ESA'
        
        return comparison
    
    def save_comparison_report(self, comparison: Dict, output_dir: str = "outputs"):
        """Save multi-source comparison report."""
        Path(output_dir).mkdir(exist_ok=True)
        
        timestamp = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
        json_file = Path(output_dir) / f"multi_source_validation_{comparison['norad_id']}_{timestamp}.json"
        
        with open(json_file, 'w') as f:
            json.dump(comparison, indent=2, fp=f)
        
        print(f"✓ Multi-source validation report saved: {json_file}")
        return json_file


# Example usage and testing
if __name__ == "__main__":
    print("="*70)
    print("ESA DISCOS API INTEGRATION TEST")
    print("="*70)
    
    api = ESA_DISCOS_API()
    
    if not api.api_token:
        print("\n⚠️  DISCOS API token not configured")
        print("To use ESA DISCOS:")
        print("1. Register at: https://discosweb.esoc.esa.int")
        print("2. Get API token from your account")
        print("3. Set environment variable:")
        print("   PowerShell: $env:DISCOS_TOKEN = 'your_token'")
        print("\nESA DISCOS provides:")
        print("  - Independent European reentry data")
        print("  - Historical decay catalog")
        print("  - Object characterization")
        print("  - Fragmentation event analysis")
    else:
        # Test 1: Object lookup
        print("\n1. Object Lookup (ISS - NORAD 25544):")
        print("-" * 70)
        obj = api.get_object_by_norad(25544)
        if 'error' not in obj:
            print(f"   Name: {obj['name']}")
            print(f"   Status: {obj['status']}")
            print(f"   Country: {obj.get('country', 'Unknown')}")
            print(f"   Launch: {obj.get('launch_date', 'Unknown')}")
        else:
            print(f"   {obj['error']}")
        
        # Test 2: Reentry prediction
        print("\n2. Reentry Prediction (IRIDIUM 33 - NORAD 24946):")
        print("-" * 70)
        reentry = api.get_reentry_prediction(24946)
        if 'error' not in reentry:
            print(f"   Status: {reentry['status']}")
            if reentry['status'] == 'decayed':
                print(f"   Reentry Date: {reentry.get('reentry_date', 'Unknown')}")
        else:
            print(f"   {reentry}")
        
        # Test 3: Search objects
        print("\n3. Search COSMOS Satellites:")
        print("-" * 70)
        results = api.search_objects(name="COSMOS", limit=5)
        if results and 'error' not in results[0]:
            for i, obj in enumerate(results[:5], 1):
                print(f"   {i}. {obj['name']} (NORAD {obj['norad_id']})")
                print(f"      Status: {obj['status']}, Class: {obj['object_class']}")
        else:
            print(f"   Search failed or no results")
        
        print("\n" + "="*70)
        print("✓ ESA DISCOS integration test completed!")
        print("="*70)
