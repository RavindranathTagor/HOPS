"""Quick end-to-end test of the hybrid prediction pipeline."""
import warnings
warnings.filterwarnings('ignore')

from predict_orbital_lifetime import HybridLifetimePredictor

# Sample TLE - ISS
tle_line1 = '1 25544U 98067A   24330.50000000  .00021656  00000+0  38374-3 0  9993'
tle_line2 = '2 25544  51.6401 161.3754 0003567 282.1234  77.8755 15.50265896484652'

print("=" * 60)
print("END-TO-END PREDICTION TEST")
print("=" * 60)

print("\n1. Loading predictor...")
predictor = HybridLifetimePredictor()

print("\n2. Running prediction for ISS...")
result = predictor.predict(tle_line1, tle_line2, 'ISS')

print("\n3. RESULTS:")
print(f"   Satellite: ISS (NORAD 25544)")
print(f"   Hybrid Prediction: {result['Hybrid_Prediction_days']:.1f} days")
print(f"   Physics Prediction: {result['Physics_Prediction_days']:.1f} days")
print(f"   ML Correction: {result['ML_Residual_Correction_days']:.1f} days")
print(f"   Uncertainty (±q_hat): ±{result['Uncertainty_days']:.1f} days")

print("\n4. FORMULA VERIFICATION:")
computed_hybrid = result['Physics_Prediction_days'] + result['ML_Residual_Correction_days']
matches = abs(computed_hybrid - result['Hybrid_Prediction_days']) < 1.0
print(f"   Physics + ML = {result['Physics_Prediction_days']:.1f} + {result['ML_Residual_Correction_days']:.1f} = {computed_hybrid:.1f}")
print(f"   Matches reported hybrid: {'✓ YES' if matches else '✗ NO'}")

print("\n" + "=" * 60)
print("TEST PASSED ✓" if matches else "TEST FAILED ✗")
print("=" * 60)
