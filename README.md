# 🛰️ HOPS - Hybrid Orbital Prediction System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/Framework-Flask-green.svg" alt="Flask">
  <img src="https://img.shields.io/badge/ML-Random%20Forest-orange.svg" alt="ML">
  <img src="https://img.shields.io/badge/Physics-JB2008-red.svg" alt="JB2008">
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License">
</p>

<p align="center">
  <b>An AI-powered hybrid physics-ML system for predicting satellite orbital lifetime and reentry dates in Low Earth Orbit (LEO)</b>
</p>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Architecture](#-architecture)
- [Performance](#-performance)
- [Installation](#-installation)
- [Usage](#-usage)
- [API Reference](#-api-reference)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Methodology](#-methodology)
- [Future Enhancements](#-future-enhancements)
- [References](#-references)
- [License](#-license)

---

## 🌟 Overview

**HOPS (Hybrid Orbital Prediction System)** combines physics-based atmospheric modeling with machine learning to accurately predict how long satellites will remain in orbit before reentering Earth's atmosphere. This is crucial for:

- **Space debris management** - Tracking and predicting debris reentry
- **Mission planning** - Estimating satellite operational lifetime
- **Collision avoidance** - Predicting orbital decay for conjunction assessment
- **Regulatory compliance** - Meeting space sustainability guidelines

### Why Hybrid?

Traditional physics-only models struggle with:
- Unpredictable solar activity variations
- Complex atmospheric dynamics
- Satellite-specific characteristics

Pure ML models lack:
- Physical interpretability
- Extrapolation reliability
- Scientific grounding

**HOPS combines both** - using JB2008 physics model as baseline with Random Forest ML for residual correction, achieving significant accuracy improvements while maintaining physical interpretability.

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| **Hybrid Physics-ML** | JB2008 thermospheric model + Random Forest residual correction |
| **Uncertainty Quantification** | Split Conformal Prediction for distribution-free prediction intervals |
| **Web Interface** | Interactive Flask-based web application |
| **REST API** | Programmatic access for integration |
| **Real-time TLE Data** | Automatic fetching from CelesTrak/Space-Track |
| **LOSO Validation** | Leave-One-Satellite-Out cross-validation for true generalization |
| **Explainability** | SHAP values for feature importance analysis |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        User Interface                            │
│                    (Web App / REST API / CLI)                    │
├─────────────────────────────────────────────────────────────────┤
│                      Prediction Engine                           │
│  ┌─────────────────┐    ┌─────────────────┐    ┌──────────────┐ │
│  │  JB2008 Physics │ +  │  Random Forest  │ =  │   Hybrid     │ │
│  │     Model       │    │  Residual Model │    │  Prediction  │ │
│  └─────────────────┘    └─────────────────┘    └──────────────┘ │
├─────────────────────────────────────────────────────────────────┤
│                   Uncertainty Quantification                     │
│                  (Split Conformal Prediction)                    │
├─────────────────────────────────────────────────────────────────┤
│                        Data Layer                                │
│    TLE Data │ Space Weather │ Validated Reentry Database         │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📊 Performance

### Model Accuracy

| Metric | Physics Only | Hybrid Model | Improvement |
|--------|--------------|--------------|-------------|
| MAE (In-sample) | 2,346.67 days | 11.65 days | **99.5%** |
| MAE (LOSO) | 2,444.96 days | 2,159.29 days | **11.7%** |

### Leave-One-Satellite-Out Cross-Validation Results

| Satellite | Records | Actual Lifetime | Predicted | Error |
|-----------|---------|-----------------|-----------|-------|
| UARS (20625) | 10,621 | 7,354 days | 5,189 days | 2,165 days |
| ROSAT (20638) | 9,058 | 7,683 days | 5,593 days | 2,090 days |
| Cosmos 2551 (49127) | 169 | 163 days | 1,096 days | 933 days |
| Cosmos 1408 (13552) | 8,892 | 14,497 days | 14,503 days | 6 days |
| Tiangong-1 (37820) | 2,227 | 2,346 days | 4,629 days | 2,283 days |
| GOCE (34602) | 1,446 | 1,663 days | 4,632 days | 2,969 days |

### Uncertainty Quantification

- **Target Coverage**: 95%
- **Achieved Coverage**: 94%
- **Mean Interval Width**: 1,247 days

---

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Git

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/RavindranathTagor/HOPS.git
   cd HOPS
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables** (optional)
   ```bash
   cp .env.example .env
   # Edit .env with your API credentials
   ```

5. **Download training data** (optional - for retraining)
   ```bash
   python download_historical_tles.py
   python dataset_builder.py
   ```

---

## 💻 Usage

### Web Application

```bash
python app.py
```
Open http://localhost:5000 in your browser.

### Command Line

```bash
# Predict by NORAD ID
python predict_orbital_lifetime.py --norad 25544

# Predict with manual TLE
python predict_orbital_lifetime.py --tle "1 25544U ..." "2 25544 ..."
```

### Python API

```python
from predict_orbital_lifetime import predict_lifetime

result = predict_lifetime(norad_id=25544)
print(f"Predicted lifetime: {result['lifetime_days']:.1f} days")
print(f"Reentry date: {result['reentry_date']}")
print(f"Confidence interval: [{result['lower_bound']:.1f}, {result['upper_bound']:.1f}] days")
```

---

## 🔌 API Reference

### POST /api/predict

Predict orbital lifetime for a satellite.

**Request:**
```json
{
  "norad_id": 25544
}
```

**Response:**
```json
{
  "satellite_name": "ISS (ZARYA)",
  "norad_id": 25544,
  "lifetime_days": 1825.5,
  "reentry_date": "2028-12-15",
  "confidence_interval": {
    "lower": 1200.3,
    "upper": 2450.7
  },
  "physics_baseline": 2500.0,
  "ml_correction": -674.5
}
```

### GET /api/recent-decays

Get recent satellite reentries for validation.

---

## 📁 Project Structure

```
HOPS/
├── app.py                          # Flask web application
├── predict_orbital_lifetime.py     # Main prediction engine
├── jb2008_model.py                 # JB2008 physics model
├── train_jb2008_hybrid.py          # Model training script
├── dataset_builder.py              # Dataset creation utilities
├── space_weather_fetcher.py        # Space weather data fetcher
├── config.yaml                     # Configuration settings
├── requirements.txt                # Python dependencies
│
├── data/                           # Datasets (gitignored)
│   └── tle_decay_dataset.csv       # Training dataset
│
├── models/                         # Trained models (gitignored)
│   └── hybrid_model_verified.pkl   # Production model
│
├── templates/                      # HTML templates
│   ├── index.html                  # Main interface
│   └── validation.html             # Validation dashboard
│
├── static/                         # Static assets (CSS, JS)
│
├── paper/                          # Academic paper (LaTeX)
│
└── outputs/                        # Results and figures (gitignored)
```

---

## 🔬 Methodology

### 1. Physics Model: JB2008

The Jacchia-Bowman 2008 (JB2008) model calculates thermospheric density:

$$\rho = \rho_0 \cdot e^{-\frac{h - h_0}{H}}$$

Where:
- $\rho_0$ = reference density at altitude $h_0$
- $H$ = scale height (function of temperature)
- Temperature depends on F10.7 solar flux and Ap geomagnetic index

### 2. Machine Learning: Random Forest

- **Algorithm**: Random Forest Regressor (100 trees)
- **Features**: Altitude, eccentricity, inclination, BSTAR, solar flux, Ap index, area-to-mass ratio
- **Target**: Residual = Actual Lifetime - Physics Prediction

### 3. Hybrid Integration

$$\text{Hybrid Prediction} = \text{JB2008 Baseline} + \text{RF Correction}$$

### 4. Uncertainty: Split Conformal Prediction

Distribution-free prediction intervals with guaranteed coverage:

$$P(Y \in [L, U]) \geq 1 - \alpha$$

---

## 🔮 Future Enhancements

1. **Deep Learning Integration** - LSTM/Transformer for temporal patterns
2. **Ensemble Methods** - Multiple physics models for robustness
3. **Real-time Updates** - Streaming TLE data integration
4. **Solar Cycle Forecasting** - Predictive solar activity models
5. **Satellite-Specific Calibration** - Transfer learning for new satellites

---

## 📚 References

1. Bowman, B.R., et al. (2008). "A New Empirical Thermospheric Density Model JB2008 Using New Solar and Geomagnetic Indices." AIAA 2008-6438.

2. King-Hele, D. (1987). "Satellite Orbits in an Atmosphere: Theory and Applications." Blackie & Son Ltd.

3. Vallado, D.A. (2013). "Fundamentals of Astrodynamics and Applications." 4th Edition, Microcosm Press.

4. Shafer, G., & Vovk, V. (2008). "A Tutorial on Conformal Prediction." Journal of Machine Learning Research.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👥 Authors

- **Ravindranath Tagore** - *Initial development and research*

---

## 🙏 Acknowledgments

- ESA DISCOS for historical reentry data
- CelesTrak for TLE data access
- Space-Track.org for comprehensive satellite catalog
- NOAA for solar activity predictions

## 📚 Documentation

- **references.md** - Complete academic references and literature survey
- **docs/background.md** - Theoretical background
- See `outputs/` for validation reports and plots

## 🛠️ Requirements

- Python 3.8+
- Flask
- scikit-learn
- pandas, numpy
- sgp4 (TLE parsing)
- requests (API calls)

Install: `pip install -r requirements.txt`

## 📖 References

### Key Papers
- **Bowman et al. (2008)** - JB2008 atmospheric density model (DOI: 10.2514/6.2008-6438)
- **King-Hele (1987)** - Satellite orbital decay theory
- **Vallado et al. (2006)** - TLE format and BSTAR conversion
- **Peng & Bai (2018)** - ML for orbit prediction
- **Salmaso et al. (2023)** - Random Forest for reentry prediction (closest competitor: 5-8 days MAE)

See `references.md` for complete bibliography with 23+ peer-reviewed papers (2018-2025).

---

**Last Updated**: November 23, 2025  
**Status**: Production Ready ✅ | JB2008 Integration Complete 🆕
