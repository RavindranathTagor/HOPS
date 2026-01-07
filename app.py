"""
Flask Backend API for Hybrid Orbital Lifetime Predictor

Provides REST API endpoints for satellite lifetime prediction.
Supports NORAD ID lookup and manual TLE input.

Physics Model: JB2008 (Jacchia-Bowman 2008)
ML Model: Random Forest Residual Learning
Hybrid Model: Physics + ML Residual Learning

Author: Claude 4.5
Date: October 27, 2025
"""

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import sys
from pathlib import Path
import logging
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from predict_orbital_lifetime import HybridLifetimePredictor
from space_track_integration import SpaceTrackAPI
from esa_discos_integration import ESA_DISCOS_API

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for React frontend

# Initialize predictor with VERIFIED model (trained on confirmed reentry satellites only)
try:
    predictor = HybridLifetimePredictor(
        model_path='outputs/hybrid_model_verified.pkl',
        scaler_path='outputs/scaler_verified.pkl',
        conformal_path='outputs/conformal_params_verified.pkl'
    )
    print("✓ Hybrid predictor initialized successfully (JB2008 + ML - VERIFIED)")
except Exception as e:
    print(f"✗ Failed to initialize predictor: {e}")
    predictor = None

# Initialize Space-Track API (optional - requires credentials)
try:
    # Try to get credentials from environment variables first
    user = os.getenv('SPACETRACK_USER')
    password = os.getenv('SPACETRACK_PASS')
    
    if user and password:
        spacetrack = SpaceTrackAPI(username=user, password=password)
        print("✓ Space-Track API initialized successfully (from .env)")
    else:
        # Fallback to hardcoded (dev only) or None
        spacetrack = SpaceTrackAPI()
        print("✓ Space-Track API initialized successfully (default)")
        
except Exception as e:
    print(f"⚠️  Space-Track API not available: {e}")
    spacetrack = None

# Initialize ESA DISCOS API (optional - requires token)
try:
    esa_discos = ESA_DISCOS_API()
    print("✓ ESA DISCOS API initialized successfully")
except Exception as e:
    print(f"⚠️  ESA DISCOS API not available: {e}")
    print("   Set DISCOS_TOKEN environment variable to enable")
    esa_discos = None

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@app.route('/')
def home():
    """Serve main web interface."""
    return render_template('index.html')


@app.route('/validation')
def validation():
    """Serve validation comparison page."""
    return render_template('validation.html')


@app.route('/recent-decays')
def recent_decays_page():
    """Serve recent decays page."""
    return render_template('recent_decays.html')


@app.route('/api')
def api_info():
    """API information endpoint."""
    return jsonify({
        'status': 'operational',
        'service': 'Hybrid Orbital Lifetime Predictor API',
        'version': '3.0',
        'model': 'Random Forest + JB2008 Physics',
        'physics_model': {
            'type': 'JB2008 (Jacchia-Bowman 2008)',
            'features': 'Solar Flux (F10.7), Geomagnetic Index (Ap), Exospheric Temperature',
            'calibration': 'Full orbital lifetime range'
        },
        'data_sources': {
            'primary_tle': 'CelesTrak (daily updates)',
            'spacetrack': {
                'available': spacetrack is not None,
                'description': 'U.S. Space Force 18th Space Defense Squadron'
            },
            'esa_discos': {
                'available': esa_discos is not None,
                'description': 'European Space Agency DISCOS Database'
            },
            'celestrak': {
                'available': True,
                'description': 'Daily TLE updates'
            },
            'official_predictions': 'Multi-source' if (spacetrack or esa_discos) else 'Disabled'
        },
        'endpoints': {
            '/predict': 'POST - Predict lifetime from NORAD ID or TLE',
            '/health': 'GET - Service health check',
            '/satellites': 'GET - Example satellites',
            '/batch-predict': 'POST - Batch predictions',
            '/api/spacetrack-status': 'GET - Space-Track official decay status (NORAD ID required)',
            '/api/esa-status': 'GET - ESA DISCOS reentry data (NORAD ID required)',
            '/api/recent-decays': 'GET - Recently decayed satellites (last 30 days)',
            '/api/multi-source-validation': 'GET - Compare all sources (NORAD ID required)'
        }
    })


@app.route('/health')
def health():
    """Service health check."""
    return jsonify({
        'status': 'healthy' if predictor else 'unhealthy',
        'model_loaded': predictor is not None,
        'timestamp': datetime.now().isoformat()
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict orbital lifetime from NORAD ID or TLE.
    
    Request Body (JSON):
    {
        "norad_id": 25544,  // OR
        "tle_line1": "...",
        "tle_line2": "...",
        "name": "ISS"  // Optional
    }
    """
    
    if not predictor:
        return jsonify({
            'success': False,
            'error': 'Predictor not initialized'
        }), 500
    
    try:
        data = request.get_json()
        
        # Extract input
        norad_id = data.get('norad_id')
        tle_line1 = data.get('tle_line1')
        tle_line2 = data.get('tle_line2')
        sat_name = data.get('name', 'Unknown')
        
        # Validate input
        if not norad_id and (not tle_line1 or not tle_line2):
            return jsonify({
                'success': False,
                'error': 'Either norad_id or both tle_line1 and tle_line2 required'
            }), 400
        
        # Fetch TLE if NORAD ID provided
        if norad_id:
            logger.info(f"Fetching TLE for NORAD {norad_id}")
            try:
                sat_name, tle_line1, tle_line2 = predictor.fetch_tle_from_celestrak(norad_id)
            except Exception as e:
                error_msg = str(e)
                # If fetching failed, check if it's because the object is decayed
                if "No TLE found" in error_msg or "Invalid TLE format" in error_msg:
                    # Try to check decay status if spacetrack is available
                    if spacetrack:
                        try:
                            decay_info = spacetrack.get_decay_prediction(norad_id)
                            # Check if status is 'decayed' OR if there is a valid decay date
                            if decay_info.get('status') == 'decayed' or decay_info.get('decay_date'):
                                decay_date = decay_info.get('decay_date', 'Unknown')
                                # Format date nicely if possible
                                try:
                                    if decay_date != 'Unknown':
                                        date_obj = datetime.strptime(decay_date, '%Y-%m-%d')
                                        decay_date = date_obj.strftime('%B %d, %Y')
                                except:
                                    pass

                                return jsonify({
                                    'success': True,
                                    'is_decayed': True,
                                    'satellite': {
                                        'name': decay_info.get('name', 'Unknown'),
                                        'norad_id': norad_id,
                                        'status': 'DECAYED'
                                    },
                                    'decay_info': {
                                        'actual_decay_date': decay_date,
                                        'source': '18th Space Defense Squadron (Official)',
                                        'message': f"CONFIRMED: Object {norad_id} reentered Earth's atmosphere on {decay_date}."
                                    }
                                }), 200
                        except Exception as e:
                            logger.warning(f"Space-Track lookup failed: {e}")
                            pass
                    
                    # If Space-Track is unavailable or check failed, but CelesTrak says "No Data",
                    # it is highly likely decayed. Return a "Decayed" status with a note.
                    return jsonify({
                        'success': True,
                        'is_decayed': True,
                        'satellite': {
                            'name': f'Object {norad_id}',
                            'norad_id': norad_id,
                            'status': 'DECAYED (Likely)'
                        },
                        'decay_info': {
                            'actual_decay_date': 'Unknown',
                            'source': 'Inferred from CelesTrak',
                            'message': f"Object {norad_id} is not in the active catalog. It has likely decayed."
                        }
                    }), 200
                            
                return jsonify({
                    'success': False,
                    'error': f'Failed to fetch TLE: {error_msg}'
                }), 404
        
        # Parse TLE to check for decay BEFORE prediction
        logger.info(f"Parsing TLE for {sat_name}")
        tle_data = predictor.parse_tle(tle_line1, tle_line2)
        epoch = datetime.strptime(tle_data['EPOCH'], '%Y-%m-%d %H:%M:%S')
        
        # ===================================================================
        # EARLY DECAY DETECTION
        # ===================================================================
        is_decayed = False
        actual_decay_date = None
        decay_source = None
        warnings = []
        
        # Check 1: Very old TLE (>180 days old)
        days_since_epoch = (datetime.now() - epoch).days
        if days_since_epoch > 180:
            warnings.append(f"⚠️ TLE is {days_since_epoch} days old - satellite may have already decayed")
        
        # Check 2: Space-Track Status
        if spacetrack and norad_id:
            try:
                decay_info = spacetrack.get_decay_prediction(norad_id)
                status = decay_info.get('status', '').lower() if decay_info else ''
                if decay_info and status == 'decayed':
                    is_decayed = True
                    actual_decay_date = decay_info.get('decay_date', decay_info.get('decay_epoch', 'Unknown'))
                    decay_source = '18th Space Defense Squadron (Official)'
            except Exception as e:
                logger.warning(f"Could not check Space-Track decay status: {e}")
        
        # Check 3: Very low altitude (<150 km)
        if tle_data['Mean_Altitude'] < 150:
            is_decayed = True
            if not actual_decay_date:
                actual_decay_date = epoch.strftime('%Y-%m-%d')
                decay_source = 'Estimated from TLE (altitude < 150 km)'
        
        # Check 4: High Altitude (Non-LEO)
        if tle_data['Mean_Altitude'] > 2000:
            warnings.append("⚠️ Object altitude > 2000 km (Non-LEO). Atmospheric drag effects may be negligible.")

        # If decayed, return early
        if is_decayed:
            # Get space weather for display
            f107, _, ap = predictor.estimate_space_weather(epoch)
            
            return jsonify({
                'success': True,
                'is_decayed': True,
                'satellite': {
                    'name': sat_name,
                    'norad_id': tle_data['NORAD_ID'],
                    'epoch': tle_data['EPOCH'],
                    'status': 'DECAYED'
                },
                'orbital_parameters': {
                    'altitude_perigee_km': round(tle_data['Altitude_Perigee'], 2),
                    'altitude_apogee_km': round(tle_data['Altitude_Apogee'], 2),
                    'mean_altitude_km': round(tle_data['Mean_Altitude'], 2),
                    'eccentricity': round(tle_data['Eccentricity'], 6),
                    'inclination_deg': round(tle_data['Inclination'], 2),
                    'bc_m2kg': round(tle_data['BC_Corrected'], 6),
                    'f107_sfu': round(f107, 1),
                    'ap_nt': round(ap, 1)
                },
                'decay_info': {
                    'actual_decay_date': actual_decay_date,
                    'source': decay_source,
                    'message': f'🛑 This satellite has already reentered on {actual_decay_date}'
                },
                'warnings': warnings
            }), 200
            
        # ===================================================================
        # PREDICTION
        # ===================================================================
        
        # Run prediction using the unified predictor class
        result = predictor.predict(tle_line1, tle_line2, name=sat_name)
        
        # Generate trajectory for visualization
        # Get F10.7 from features (index 12)
        features = predictor.extract_features(tle_data)
        f107 = features[12]
        
        trajectory = generate_decay_trajectory(
            result['Mean_Altitude_km'],
            result['Hybrid_Prediction_days'],
            result['BC_m2_per_kg'],
            f107
        )
        
        # Add warnings
        if result['Mean_Altitude_km'] < 200:
            warnings.append("Very low altitude (<200 km) - imminent reentry possible")
        
        if result['BC_m2_per_kg'] < 0.0001:
            warnings.append("Very low ballistic coefficient - prediction uncertainty is high")
            
        # Determine if satellite was seen during training
        is_seen = result['NORAD_ID'] in TRAINING_NORAD_IDS
        
        # Calculate appropriate accuracy metrics based on seen/unseen status
        if is_seen:
            expected_accuracy = {
                'status': 'SEEN',
                'description': 'Model was trained on this satellite',
                'expected_mae_days': 11.65,
                'expected_improvement': 99.5,
                'confidence_level': 'HIGH'
            }
        else:
            expected_accuracy = {
                'status': 'UNSEEN',
                'description': 'Model has NOT seen this satellite during training',
                'expected_mae_days': 2158.7,
                'expected_improvement': 11.7,
                'confidence_level': 'MODERATE',
                'note': 'Predictions for unseen satellites have higher uncertainty. Physics model provides baseline; ML correction may have limited effectiveness.'
            }
        
        # Adjust confidence score based on training status
        base_confidence = max(0.0, 1.0 - (result['Uncertainty_days'] / (result['Hybrid_Prediction_days'] + 1e-6)))
        adjusted_confidence = base_confidence if is_seen else base_confidence * 0.5  # Reduce confidence for unseen
        
        # Build response
        response = {
            'success': True,
            'is_decayed': False,
            'satellite': {
                'name': result['Name'],
                'norad_id': result['NORAD_ID'],
                'epoch': result['Epoch'],
                'status': 'ON-ORBIT',
                'tle_line1': tle_line1,
                'tle_line2': tle_line2,
                'training_status': 'seen' if is_seen else 'unseen'
            },
            'orbital_parameters': {
                'altitude_perigee_km': round(result['Altitude_Perigee_km'], 2),
                'altitude_apogee_km': round(result['Altitude_Apogee_km'], 2),
                'mean_altitude_km': round(result['Mean_Altitude_km'], 2),
                'eccentricity': round(result['Eccentricity'], 6),
                'inclination_deg': round(result['Inclination_deg'], 2),
                'bc_m2kg': round(result['BC_m2_per_kg'], 6),
                'f107_sfu': round(f107, 1),
                'ap_nt': round(features[13], 1) # Ap is index 13
            },
            'predictions': {
                'physics_days': round(result['Physics_Prediction_days'], 2),
                'ml_correction_days': round(result['ML_Residual_Correction_days'], 2),
                'hybrid_days': round(result['Hybrid_Prediction_days'], 2),
                'uncertainty_days': round(result['Uncertainty_days'], 2),
                'reentry_date': result['Predicted_Reentry_Date'],
                'confidence_score': round(adjusted_confidence, 3)
            },
            'expected_accuracy': expected_accuracy,
            'decay_trajectory': trajectory,
            'warnings': warnings
        }
        
        logger.info(f"Prediction successful: {result['Hybrid_Prediction_days']:.1f} days")
        return jsonify(response)
    
    except Exception as e:
        logger.error(f"Prediction failed: {e}", exc_info=True)
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/spacetrack-status', methods=['GET'])
def spacetrack_status():
    """Get official decay prediction from Space-Track.org."""
    try:
        if not spacetrack:
            return jsonify({'success': False, 'error': 'Space-Track API not configured'}), 503
        
        norad_id = request.args.get('norad_id')
        if not norad_id:
            return jsonify({'success': False, 'error': 'Missing norad_id'}), 400
            
        decay_data = spacetrack.get_decay_prediction(int(norad_id))
        if not decay_data:
            return jsonify({'success': False, 'error': 'No data found'}), 404
            
        return jsonify({
            'success': True,
            'official_prediction': {
                'status': decay_data.get('status', 'unknown'),
                'decay_date': decay_data.get('decay_date', 'N/A'),
                'source': '18th Space Defense Squadron'
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/recent-decays', methods=['GET'])
def recent_decays():
    """Get list of recently decayed satellites."""
    try:
        if not spacetrack:
            return jsonify({'success': False, 'error': 'Space-Track API not configured'}), 503
            
        days = int(request.args.get('days', 30))
        decays = spacetrack.get_recent_decays(days=days)
        
        return jsonify({
            'success': True,
            'count': len(decays) if decays else 0,
            'decays': decays or [],
            'metadata': {
                'days_searched': days
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/esa-status', methods=['GET'])
def esa_status():
    """Get ESA DISCOS reentry prediction."""
    try:
        if not esa_discos:
            return jsonify({'success': False, 'error': 'ESA DISCOS API not configured'}), 503
            
        norad_id = request.args.get('norad_id')
        if not norad_id:
            return jsonify({'success': False, 'error': 'Missing norad_id'}), 400
            
        esa_data = esa_discos.get_reentry_prediction(int(norad_id))
        if 'error' in esa_data:
            return jsonify({'success': False, 'error': esa_data['error']}), 404
            
        return jsonify({
            'success': True,
            'esa_prediction': {
                'status': esa_data.get('status', 'unknown'),
                'reentry_date': esa_data.get('reentry_date', 'N/A'),
                'source': 'ESA DISCOS'
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/multi-source-validation', methods=['GET'])
def multi_source_validation():
    """Compare predictions from all sources."""
    try:
        norad_id = request.args.get('norad_id')
        if not norad_id:
            return jsonify({'success': False, 'error': 'Missing norad_id'}), 400
            
        norad_id = int(norad_id)
        comparison = {
            'norad_id': norad_id,
            'sources': {}
        }
        
        # Space-Track
        if spacetrack:
            try:
                st_data = spacetrack.get_decay_prediction(norad_id)
                comparison['sources']['spacetrack'] = {
                    'available': True,
                    'status': st_data.get('status', 'unknown'),
                    'decay_date': st_data.get('decay_date', 'N/A')
                }
            except:
                comparison['sources']['spacetrack'] = {'available': False}
        
        # ESA
        if esa_discos:
            try:
                esa_data = esa_discos.get_reentry_prediction(norad_id)
                comparison['sources']['esa_discos'] = {
                    'available': True,
                    'status': esa_data.get('status', 'unknown'),
                    'reentry_date': esa_data.get('reentry_date', 'N/A')
                }
            except:
                comparison['sources']['esa_discos'] = {'available': False}
                
        return jsonify(comparison)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


def generate_decay_trajectory(altitude, lifetime_days, bc, f107, num_points=50):
    """Generate simplified orbital decay trajectory for visualization."""
    trajectory = []
    h_final = 120
    h0 = altitude - h_final
    
    # Avoid division by zero or log of negative
    if lifetime_days <= 0:
        return [{'days': 0, 'altitude_km': altitude}]
        
    tau = lifetime_days / np.log(max(h0 / (h_final * 0.1), 1.1))
    
    for i in range(num_points):
        t = (i / (num_points - 1)) * lifetime_days
        h = h0 * np.exp(-t / tau) + h_final
        trajectory.append({
            'days': round(t, 1),
            'altitude_km': round(h, 2)
        })
    
    return trajectory


# Training satellites (SEEN by model during training - all decayed)
# These are the 6 verified satellites used for model training:
# UARS (20625), ROSAT (21088), Compton GRO (23560), Phobos-Grunt (37362), Tiangong-1 (37820), Tiangong-2 (41765)
TRAINING_NORAD_IDS = {20625, 21088, 23560, 37362, 37820, 41765}


@app.route('/satellites', methods=['GET'])
def get_example_satellites():
    """
    Get list of example satellites with training status.
    
    Returns satellites marked as:
    - 'seen': Model was trained on this satellite (high accuracy: ~99.5%)
    - 'unseen': Model has NOT seen this satellite (expected accuracy: ~12%)
    """
    examples = [
        # --- Active Satellites (UNSEEN - for demo) ---
        {
            'name': 'ISS (ZARYA)',
            'norad_id': 25544,
            'type': 'Satellite',
            'altitude_approx': 420,
            'status': 'On-Orbit',
            'training_status': 'unseen',
            'description': 'International Space Station - regularly boosted'
        },
        {
            'name': 'CSS TIANHE',
            'norad_id': 48274,
            'type': 'Satellite',
            'altitude_approx': 390,
            'status': 'On-Orbit',
            'training_status': 'unseen',
            'description': 'China Space Station core module'
        },
        {
            'name': 'HUBBLE ST',
            'norad_id': 20580,
            'type': 'Satellite',
            'altitude_approx': 530,
            'status': 'On-Orbit',
            'training_status': 'unseen',
            'description': 'Hubble Space Telescope - slowly decaying'
        },
        {
            'name': 'STARLINK-1007',
            'norad_id': 44713,
            'type': 'Satellite',
            'altitude_approx': 550,
            'status': 'On-Orbit',
            'training_status': 'unseen',
            'description': 'SpaceX Starlink constellation satellite'
        },
        
        # --- Debris & Rocket Bodies (UNSEEN - priority demo) ---
        {
            'name': 'COSMOS 2251 DEB',
            'norad_id': 34454,
            'type': 'Debris',
            'altitude_approx': 790,
            'status': 'On-Orbit',
            'training_status': 'unseen',
            'description': 'Debris from 2009 collision with Iridium 33'
        },
        {
            'name': 'FENGYUN 1C DEB',
            'norad_id': 28239,
            'type': 'Debris',
            'altitude_approx': 850,
            'status': 'On-Orbit',
            'training_status': 'unseen',
            'description': 'Debris from 2007 Chinese ASAT test'
        },
        {
            'name': 'IRIDIUM 33 DEB',
            'norad_id': 33773,
            'type': 'Debris',
            'altitude_approx': 780,
            'status': 'On-Orbit',
            'training_status': 'unseen',
            'description': 'Debris from 2009 collision'
        },
        {
            'name': 'NOAA 16 DEB',
            'norad_id': 41106,
            'type': 'Debris',
            'altitude_approx': 840,
            'status': 'On-Orbit',
            'training_status': 'unseen',
            'description': 'Weather satellite breakup debris'
        },
        {
            'name': 'SL-16 R/B',
            'norad_id': 22924,
            'type': 'Rocket Body',
            'altitude_approx': 800,
            'status': 'On-Orbit',
            'training_status': 'unseen',
            'description': 'Soviet Zenit-2 rocket body'
        },
        {
            'name': 'CZ-4C R/B',
            'norad_id': 43440,
            'type': 'Rocket Body',
            'altitude_approx': 1000,
            'status': 'On-Orbit',
            'training_status': 'unseen',
            'description': 'Chinese Long March 4C rocket body'
        },
        {
            'name': 'PEGASUS DEB',
            'norad_id': 23606,
            'type': 'Debris',
            'altitude_approx': 500,
            'status': 'On-Orbit',
            'training_status': 'unseen',
            'description': 'HAPS third stage debris'
        },
        
        # --- Training Satellites (SEEN - decayed, for validation) ---
        {
            'name': 'TIANGONG-1 ★',
            'norad_id': 37820,
            'type': 'Satellite',
            'altitude_approx': 0,
            'status': 'Decayed',
            'training_status': 'seen',
            'description': 'Model trained on this - Decayed April 2, 2018'
        },
        {
            'name': 'TIANGONG-2 ★',
            'norad_id': 41765,
            'type': 'Satellite',
            'altitude_approx': 0,
            'status': 'Decayed',
            'training_status': 'seen',
            'description': 'Model trained on this - Decayed July 19, 2019'
        },
        {
            'name': 'UARS ★',
            'norad_id': 20625,
            'type': 'Satellite',
            'altitude_approx': 0,
            'status': 'Decayed',
            'training_status': 'seen',
            'description': 'Model trained on this - Decayed September 24, 2011'
        },
        {
            'name': 'ROSAT ★',
            'norad_id': 21088,
            'type': 'Satellite',
            'altitude_approx': 0,
            'status': 'Decayed',
            'training_status': 'seen',
            'description': 'Model trained on this - Decayed October 23, 2011'
        },
        {
            'name': 'COMPTON GRO ★',
            'norad_id': 23560,
            'type': 'Satellite',
            'altitude_approx': 0,
            'status': 'Decayed',
            'training_status': 'seen',
            'description': 'Model trained on this - Decayed June 4, 2000'
        },
        {
            'name': 'PHOBOS-GRUNT ★',
            'norad_id': 37362,
            'type': 'Satellite',
            'altitude_approx': 0,
            'status': 'Decayed',
            'training_status': 'seen',
            'description': 'Model trained on this - Decayed January 15, 2012'
        }
    ]
    
    # Include model accuracy info
    return jsonify({
        'success': True, 
        'satellites': examples,
        'accuracy_info': {
            'seen_accuracy': {
                'mae_days': 11.65,
                'improvement_percent': 99.5,
                'description': 'In-sample accuracy for satellites used in training'
            },
            'unseen_accuracy': {
                'mae_days': 2158.7,
                'improvement_percent': 11.7,
                'description': 'Expected accuracy for new/unseen satellites (LOSO validation)'
            },
            'note': 'All training satellites have reentered. Demo uses UNSEEN satellites for realistic expectations.'
        }
    })


@app.route('/space-weather', methods=['GET'])
def get_space_weather():
    """Get current space weather."""
    try:
        if not predictor:
            return jsonify({'success': False, 'error': 'Predictor not initialized'}), 500
            
        f107 = predictor.space_weather.get_current_f107()
        ap = predictor.space_weather.get_current_ap()
        
        # Generate description
        if f107 < 70:
            desc = "Low Solar Activity"
        elif f107 < 150:
            desc = "Moderate Solar Activity"
        else:
            desc = "High Solar Activity"
        
        return jsonify({
            'success': True,
            'f107': round(f107, 1),
            'f107_description': desc,
            'ap': round(ap, 1),
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/batch-predict', methods=['POST'])
def batch_predict():
    """Batch prediction."""
    if not predictor:
        return jsonify({'success': False, 'error': 'Predictor not initialized'}), 500
        
    try:
        data = request.get_json()
        norad_ids = data.get('norad_ids', [])
        results = []
        
        for nid in norad_ids:
            try:
                res = predictor.predict_from_norad_id(nid)
                results.append({
                    'success': True,
                    'norad_id': nid,
                    'name': res['Name'],
                    'hybrid_lifetime_days': res['Hybrid_Prediction_days'],
                    'reentry_date': res['Predicted_Reentry_Date']
                })
            except Exception as e:
                results.append({'success': False, 'norad_id': nid, 'error': str(e)})
                
        return jsonify({'success': True, 'results': results})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


if __name__ == '__main__':
    print("\n" + "="*70)
    print("HYBRID ORBITAL LIFETIME PREDICTOR - WEB API")
    print("="*70)
    print("\n🚀 Model Information:")
    print("   Physics: JB2008 (Jacchia-Bowman 2008)")
    print("   ML Model: Random Forest Residual Learning")
    print("\nStarting Flask server...")
    print("API will be available at: http://localhost:5000")
    print("\n" + "="*70 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
