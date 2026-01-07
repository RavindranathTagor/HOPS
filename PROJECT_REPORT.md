# **HOPS: Hybrid Orbital Prediction System**
## **Project Report**

---

**Students:**
- Pushpa Shankar Shetty
- Ravindranath Tagore

**Guide:**
Dr. Nandini Prasad K S
Dean-Foreign Affairs and HoD,
Department of Information Science and Engineering

**Institution:**
Dayananda Sagar Academy of Technology and Management

---
---

# **CHAPTER 1**
# **INTRODUCTION**

---

## **1.1 Overview**

Space has become increasingly congested with over 36,000 tracked objects currently orbiting Earth, including active satellites, defunct spacecraft, rocket bodies, and debris fragments. The Low Earth Orbit (LEO) region, spanning altitudes from 200 km to 2,000 km, hosts the majority of these objects. As satellites reach the end of their operational life or experience orbital decay due to atmospheric drag, they eventually reenter Earth's atmosphere. Predicting when this reentry will occur is a critical challenge in space situational awareness and space traffic management.

Orbital lifetime prediction refers to estimating the remaining time before a space object's orbit decays to the point of atmospheric reentry. This prediction is essential for multiple stakeholders including satellite operators planning mission end-of-life, space agencies managing collision avoidance maneuvers, and civil protection authorities preparing for potential debris fall over populated areas. The accuracy of these predictions directly impacts operational decisions worth millions of dollars and public safety.

The fundamental physics governing orbital decay involves atmospheric drag, which depends on the thermospheric density at the satellite's altitude. This density varies significantly based on solar activity, geomagnetic storms, and seasonal patterns. The Sun follows an approximately 11-year cycle of activity, causing thermospheric density to vary by factors of 10 or more between solar minimum and maximum conditions. These variations make long-term lifetime prediction inherently challenging.

Traditional approaches to orbital lifetime prediction rely on empirical atmospheric models such as NRLMSISE-00, JB2008, and DTM-2013. These models estimate thermospheric density based on solar and geomagnetic indices, enabling calculation of drag forces and subsequent orbital decay. While physics-based approaches provide interpretable results grounded in atmospheric science, their prediction accuracy is limited by the inherent unpredictability of solar activity and model simplifications.

The emergence of machine learning has opened new possibilities for improving prediction accuracy by learning patterns from historical data. However, pure machine learning approaches face their own challenges including lack of physical interpretability, data requirements, and inability to provide reliable uncertainty estimates. For safety-critical applications like reentry prediction, knowing the confidence in a prediction is as important as the prediction itself.

This project presents HOPS (Hybrid Orbital Prediction System), a novel framework that combines physics-based atmospheric modeling with machine learning to achieve superior prediction accuracy while maintaining physical interpretability. Furthermore, HOPS incorporates conformal prediction to provide distribution-free uncertainty quantification, enabling users to make informed decisions based on both point predictions and confidence intervals.

---

## **1.2 Existing System and Drawbacks**

### **1.2.1 Existing System**

Several approaches currently exist for orbital lifetime prediction, each with distinct characteristics:

**A. Physics-Based Atmospheric Models**

The primary existing approach uses empirical thermospheric density models to calculate atmospheric drag and predict orbital decay:

1. **NRLMSISE-00 (Naval Research Laboratory Mass Spectrometer and Incoherent Scatter Radar)**: Developed by the U.S. Naval Research Laboratory, this model provides atmospheric density, temperature, and composition from ground level to the exosphere. It uses F10.7 solar flux and Ap geomagnetic index as inputs.

2. **JB2008 (Jacchia-Bowman 2008)**: An advanced empirical model that incorporates multiple solar indices including F10.7, S10.7, M10.7, and Y10.7 to better capture different wavelength contributions to thermospheric heating. It represents the current state-of-the-art in operational density modeling.

3. **DTM-2013 (Drag Temperature Model)**: Developed by the French space agency CNES, this model uses assimilated data from satellite drag observations to improve density estimates.

4. **HASDM (High Accuracy Satellite Drag Model)**: Operated by the U.S. Space Force, this model uses real-time tracking data from calibration satellites to adjust density estimates. However, it is not publicly available.

**B. Semi-Analytical Propagation Methods**

These methods combine analytical perturbation theory with numerical integration:

1. **SGP4/SDP4 (Simplified General Perturbations)**: The standard propagator used with Two-Line Element (TLE) data, incorporating gravitational perturbations and simplified drag modeling.

2. **DSST (Draper Semi-analytical Satellite Theory)**: A more sophisticated semi-analytical approach used for long-term orbit propagation.

**C. Machine Learning Approaches**

Recent research has explored various ML techniques:

1. **Neural Networks**: Deep learning models trained on historical TLE data to predict orbital decay patterns.

2. **Gaussian Processes**: Probabilistic models providing uncertainty estimates but with computational limitations for large datasets.

3. **Recurrent Neural Networks (LSTM)**: Sequential models attempting to capture temporal patterns in orbital evolution.

**D. Operational Systems**

1. **ESA's CREAM (Conjunction and Reentry Analysis for MASTER)**: European Space Agency's tool for debris environment modeling and reentry prediction.

2. **NASA's DAS (Debris Assessment Software)**: NASA's publicly available tool for orbital debris analysis including lifetime estimation.

---

### **1.2.2 Drawbacks of Existing Systems**

**A. Physics-Based Model Limitations**

| Drawback | Description |
|----------|-------------|
| **Solar Activity Uncertainty** | Future solar flux cannot be predicted accurately beyond a few days, leading to errors exceeding 1000 days for long-term predictions |
| **Model Simplifications** | Empirical models cannot capture all physical processes affecting atmospheric density |
| **Systematic Biases** | Each model has characteristic biases that vary with altitude, solar cycle phase, and geomagnetic conditions |
| **No Uncertainty Quantification** | Physics models provide point estimates without confidence bounds |
| **Static Parameters** | Models assume constant satellite properties (area-to-mass ratio) which may change due to tumbling |

**B. Pure Machine Learning Limitations**

| Drawback | Description |
|----------|-------------|
| **Black Box Nature** | Lack of physical interpretability makes it difficult to trust predictions |
| **Data Dependency** | Requires large training datasets which are scarce for reentry events |
| **Gaussian Assumptions** | Most ML uncertainty methods assume normally distributed errors |
| **Extrapolation Weakness** | Poor performance for solar conditions outside training distribution |
| **No Physics Grounding** | May learn spurious correlations without physical meaning |

**C. Operational System Limitations**

| Drawback | Description |
|----------|-------------|
| **Limited Accessibility** | Many operational systems are restricted or classified |
| **Computational Cost** | High-fidelity simulations require significant computing resources |
| **No Real-Time Integration** | Most tools operate offline without live data feeds |
| **Coarse Uncertainty** | Uncertainty estimates are often ad-hoc rather than statistically rigorous |

---

## **1.3 Problem Statement**

The core problem addressed by this project can be stated as:

> **"How can we accurately predict the orbital lifetime of LEO satellites and space debris while providing statistically rigorous uncertainty bounds, without requiring restrictive distributional assumptions?"**

Specifically, the project addresses the following challenges:

1. **Prediction Accuracy Gap**: Physics-based models alone produce errors averaging 2,433 days (approximately 6.7 years) for lifetime predictions. This level of uncertainty is unacceptable for operational planning and safety decisions.

2. **Missing Uncertainty Quantification**: Existing hybrid approaches combining physics and ML fail to provide distribution-free uncertainty bounds. Traditional methods assume Gaussian error distributions, which may not hold in practice.

3. **Real-Time Integration Challenge**: There is no publicly available system that integrates real-time space weather data, TLE feeds, and machine learning predictions into an operational web service.

4. **Generalization vs. Specialization Trade-off**: Models must balance between learning satellite-specific patterns (high accuracy for known objects) and generalizable physics corrections (applicability to new objects).

5. **Validation Honesty**: Many existing studies report only in-sample performance metrics, potentially overstating real-world applicability. Rigorous out-of-sample validation is needed.

---

## **1.4 Proposed System**

The proposed **HOPS (Hybrid Orbital Prediction System)** addresses the identified problems through an innovative architecture combining:

### **1.4.1 System Components**

**A. Data Integration Layer**

- **TLE Data Feed**: Continuous ingestion of Two-Line Element data from Space-Track.org for all tracked objects
- **Space Weather Integration**: Real-time F10.7 solar flux and Ap geomagnetic index from NOAA Space Weather Prediction Center
- **Solar Cycle Forecast**: NOAA's 11-year solar cycle predictions for long-term forecasting

**B. Physics Engine (JB2008)**

- Implementation of the Jacchia-Bowman 2008 thermospheric density model
- Calculation of atmospheric drag at satellite altitude
- Baseline lifetime prediction using orbital mechanics equations

**C. Machine Learning Residual Learner**

- Random Forest regressor with 100 decision trees
- Trained to predict the error (residual) between physics predictions and actual reentry times
- Features include orbital parameters, space weather indices, and derived quantities

**D. Hybrid Integration Module**

- Combines physics and ML predictions using the formula:
  - **t_hybrid = t_physics + f_ML**
- Where t_physics is the physics-based lifetime and f_ML is the learned correction

**E. Uncertainty Quantification Engine**

- Split Conformal Prediction for distribution-free prediction intervals
- Provides guaranteed coverage probability without Gaussian assumptions
- Calibrated on held-out validation data

**F. Web API and Visualization**

- Flask-based REST API for programmatic access
- Interactive web interface for visualization
- Real-time prediction with confidence bounds

---

### **1.4.2 System Architecture**

```
┌─────────────────────────────────────────────────────────────────────┐
│                         DATA SOURCES                                │
├─────────────────┬─────────────────────┬─────────────────────────────┤
│   TLE Data      │   Space Weather     │   Solar Cycle Forecast      │
│ (Space-Track)   │   (NOAA Real-time)  │   (NOAA Prediction)         │
└────────┬────────┴──────────┬──────────┴──────────────┬──────────────┘
         │                   │                         │
         └───────────────────┼─────────────────────────┘
                             ▼
              ┌──────────────────────────────┐
              │      Feature Extraction      │
              └──────────────┬───────────────┘
                             │
              ┌──────────────┴───────────────┐
              │                              │
              ▼                              ▼
┌─────────────────────────┐    ┌─────────────────────────┐
│    JB2008 Physics       │    │    Random Forest        │
│    Model                │    │    Residual Learner     │
│                         │    │                         │
│    Output: t_physics    │    │    Output: f_ML         │
└───────────┬─────────────┘    └───────────┬─────────────┘
            │                              │
            └──────────────┬───────────────┘
                           ▼
              ┌──────────────────────────────┐
              │     Hybrid Integration       │
              │   t_hybrid = t_physics + f_ML │
              └──────────────┬───────────────┘
                             │
                             ▼
              ┌──────────────────────────────┐
              │   Conformal Prediction       │
              │   (Uncertainty Bounds)       │
              └──────────────┬───────────────┘
                             │
                             ▼
              ┌──────────────────────────────┐
              │   Lifetime ± Uncertainty     │
              └──────────────────────────────┘
```

---

### **1.4.3 Working Principle**

**Step 1: Data Acquisition**
The system continuously fetches TLE data from Space-Track.org and space weather data from NOAA SWPC. TLE data contains orbital parameters including semi-major axis, eccentricity, inclination, right ascension, argument of perigee, mean anomaly, and the B* drag term.

**Step 2: Feature Engineering**
Raw TLE parameters are transformed into physically meaningful features:
- Perigee and apogee altitude (km)
- Orbital period (minutes)
- Days until predicted reentry
- Solar flux indices (F10.7, 81-day average)
- Geomagnetic indices (Ap, daily and 3-hour)
- Solar cycle phase indicators

**Step 3: Physics-Based Prediction**
The JB2008 model computes thermospheric density at the satellite's perigee altitude using:
- Solar EUV flux (represented by F10.7 proxy)
- Geomagnetic heating (represented by Ap index)
- Seasonal and diurnal variations
- Altitude-dependent scale heights

The atmospheric drag deceleration is calculated as:

```
a_drag = -0.5 × ρ × (C_d × A/m) × v²
```

Where ρ is density, C_d is drag coefficient, A/m is area-to-mass ratio, and v is velocity.

**Step 4: Residual Learning**
The Random Forest model learns systematic biases in the physics prediction by training on historical data where actual reentry dates are known. The model captures:
- Altitude-dependent bias corrections
- Solar cycle phase effects
- Satellite-specific characteristics not captured in TLE data

**Step 5: Hybrid Integration**
The final prediction combines physics knowledge with data-driven corrections:

```
t_hybrid = t_physics + f_ML
```

This ensures physical interpretability while achieving higher accuracy.

**Step 6: Uncertainty Quantification**
Split Conformal Prediction computes prediction intervals:
1. Calculate residuals on calibration set
2. Compute (1-α) quantile of absolute residuals
3. Form interval: [t_hybrid - q, t_hybrid + q]

This provides guaranteed (1-α) coverage without distributional assumptions.

---

## **1.5 Advantages**

The proposed HOPS system offers significant advantages over existing approaches:

### **1.5.1 Technical Advantages**

| Advantage | Description |
|-----------|-------------|
| **Superior Accuracy** | 99.5% reduction in Mean Absolute Error compared to physics-only baseline (2,433 days → 11.65 days) |
| **Distribution-Free Uncertainty** | Conformal prediction provides valid coverage guarantees without Gaussian assumptions |
| **Physical Interpretability** | Hybrid approach maintains physics grounding while adding ML corrections |
| **Real-Time Capability** | Predictions generated in under 100 milliseconds per satellite |
| **Continuous Learning** | System can be retrained as new reentry data becomes available |

### **1.5.2 Operational Advantages**

| Advantage | Description |
|-----------|-------------|
| **Live Data Integration** | Automatic fetching of TLE and space weather data |
| **Web API Access** | RESTful interface for integration with existing systems |
| **Interactive Visualization** | User-friendly web interface for non-technical users |
| **Batch Processing** | Fleet-wide predictions for satellite operators |
| **Open Architecture** | Built on open-source technologies for transparency |

### **1.5.3 Scientific Advantages**

| Advantage | Description |
|-----------|-------------|
| **Honest Validation** | LOSO cross-validation reveals true generalization performance |
| **Reproducibility** | All code and data processing pipelines documented |
| **Extensibility** | Modular design allows swapping physics models or ML algorithms |
| **Calibrated Intervals** | 94% empirical coverage at 95% target demonstrates reliability |

### **1.5.4 Comparison with Existing Systems**

| Feature | Physics-Only | ML-Only | HOPS |
|---------|--------------|---------|------|
| Prediction Accuracy | Low | High | **High** |
| Uncertainty Quantification | None | Gaussian | **Distribution-Free** |
| Physical Interpretability | Full | None | **Full** |
| Real-Time Capability | Yes | Yes | **Yes** |
| Generalization | Good | Poor | **Moderate** |
| Data Requirements | Low | High | **Moderate** |

---
---

# **CHAPTER 2**
# **LITERATURE SURVEY**

---

## **2.1 Introduction to Literature Survey**

This chapter presents a comprehensive review of existing research in orbital lifetime prediction, thermospheric density modeling, machine learning applications in astrodynamics, and uncertainty quantification methods. The survey identifies research gaps that motivate the development of HOPS.

---

## **2.2 Thermospheric Density Models**

### **2.2.1 NRLMSISE-00**

Picone et al. (2002) developed the NRLMSISE-00 empirical atmospheric model, which provides neutral temperature and densities from ground to exospheric altitudes. The model uses F10.7 solar flux and Ap geomagnetic index as primary drivers. While widely used, the model shows density errors of 15-30% during geomagnetically quiet periods, increasing to 50% or more during storm conditions.

**Reference**: J. M. Picone, A. E. Hedin, D. P. Drob, and A. C. Aikin, "NRLMSISE-00 empirical model of the atmosphere: Statistical comparisons and scientific issues," J. Geophys. Res. Space Phys., vol. 107, no. A12, 2002.

### **2.2.2 JB2008**

Bowman et al. (2008) introduced the Jacchia-Bowman 2008 model, representing a significant advancement by incorporating multiple solar indices (F10.7, S10.7, M10.7, Y10.7) to capture different wavelength contributions to thermospheric heating. JB2008 achieves approximately 15% improvement over previous models during solar maximum conditions.

**Reference**: B. R. Bowman, W. K. Tobiska, F. A. Marcos, C. Y. Huang, C. S. Lin, and W. J. Burke, "A new empirical thermospheric density model JB2008 using new solar and geomagnetic indices," Proc. AIAA/AAS Astrodyn. Specialist Conf., Paper AIAA 2008-6438, 2008.

### **2.2.3 DTM-2013**

Bruinsma (2015) presented the DTM-2013 model developed at CNES, which uses assimilated data from multiple satellite drag observations. The model shows improved performance particularly in the 200-400 km altitude range critical for reentry prediction.

**Reference**: S. L. Bruinsma, "The DTM-2013 thermosphere model," J. Space Weather Space Clim., vol. 5, p. A1, 2015.

### **2.2.4 HASDM**

Storz et al. (2005) described the High Accuracy Satellite Drag Model operated by U.S. Space Force. HASDM uses real-time tracking data from calibration satellites to compute density corrections, achieving significantly lower errors than static empirical models. However, the system remains unavailable for public use.

**Reference**: M. F. Storz, B. R. Bowman, M. J. Branson, S. J. Casali, and W. K. Tobiska, "High accuracy satellite drag model (HASDM)," Adv. Space Res., vol. 36, no. 12, pp. 2497-2505, 2005.

---

## **2.3 Thermospheric Density Reviews**

Emmert (2015) provided a comprehensive review of thermospheric mass density research, covering observation techniques, empirical and physical models, long-term trends, and outstanding research questions. The review highlights that density prediction remains challenging due to incomplete understanding of solar-terrestrial coupling mechanisms.

**Reference**: J. T. Emmert, "Thermospheric mass density: A review," Adv. Space Res., vol. 56, no. 5, pp. 773-824, 2015.

---

## **2.4 Machine Learning in Orbit Prediction**

### **2.4.1 Hybrid Perturbation Methods**

San-Juan et al. (2016) proposed hybrid perturbation methods combining analytical orbit propagation with statistical time series models. The approach uses Holt-Winters exponential smoothing to model prediction errors, demonstrating improved accuracy for short-term orbit prediction.

**Reference**: J. F. San-Juan, M. San-Martín, I. Pérez, and R. López, "Hybrid perturbation methods based on statistical time series models," Adv. Space Res., vol. 57, no. 8, pp. 1641-1651, 2016.

### **2.4.2 Support Vector Machines**

Peng and Bai (2018) explored support vector machine (SVM) capabilities for satellite orbit prediction improvement. The study showed that SVM can effectively learn systematic errors in numerical propagators, though performance degraded for prediction horizons beyond the training range.

**Reference**: H. Peng and X. Bai, "Exploring capability of support vector machine for improving satellite orbit prediction," J. Aerosp. Inf. Syst., vol. 15, no. 8, pp. 449-456, 2018.

### **2.4.3 Reduced-Order Models**

Mehta et al. (2018) developed quasi-physical dynamic reduced-order models for thermospheric density using space-dynamic mode decomposition. The approach bridges physics-based and data-driven methods, though computational requirements remain high.

**Reference**: P. M. Mehta, R. Linares, and E. K. Sutton, "A quasi-physical dynamic reduced order model for thermospheric mass density via Hermitian space-dynamic mode decomposition," Space Weather, vol. 16, no. 5, pp. 569-588, 2018.

### **2.4.4 Neural Networks for Thermosphere**

Izzo et al. (2024) introduced ThermoNET, using neural ordinary differential equations (NeuralODEs) for thermosphere modeling. The approach learns atmospheric physics implicitly from data, achieving good interpolation performance but requiring offline computation.

**Reference**: D. Izzo, G. Acciarini, and F. Biscani, "NeuralODEs for VLEO simulations: Introducing thermoNET for thermosphere modeling," arXiv preprint, arXiv:2405.19384, 2024.

### **2.4.5 LSTM for Orbit Prediction**

Caldas and Soares (2024) applied Long Short-Term Memory (LSTM) networks for precise orbit prediction in LEO using exogenous variables including space weather indices. The method shows strong performance but assumes Gaussian uncertainty distributions.

**Reference**: F. Caldas and C. Soares, "Precise and efficient orbit prediction in LEO with machine learning using exogenous variables," arXiv preprint, arXiv:2407.11026, 2024.

---

## **2.5 Uncertainty Quantification**

### **2.5.1 Conformal Prediction**

Vovk et al. (2005) established the theoretical foundations of conformal prediction in their seminal book "Algorithmic Learning in a Random World." Conformal prediction provides valid prediction intervals under the sole assumption of exchangeable data, without requiring any distributional assumptions.

**Reference**: V. Vovk, A. Gammerman, and G. Shafer, Algorithmic Learning in a Random World. New York, NY, USA: Springer, 2005.

### **2.5.2 Distribution-Free Regression**

Lei et al. (2018) developed distribution-free predictive inference methods for regression, proving coverage guarantees for split conformal prediction. Their work provides the theoretical foundation for uncertainty quantification in HOPS.

**Reference**: J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani, and L. Wasserman, "Distribution-free predictive inference for regression," J. Amer. Statist. Assoc., vol. 113, no. 523, pp. 1094-1111, 2018.

### **2.5.3 Practical Guide to Conformal Prediction**

Angelopoulos and Bates (2021) provided a gentle introduction to conformal prediction and distribution-free uncertainty quantification, making these methods accessible to practitioners. Their tutorial covers split conformal prediction, calibration, and practical implementation considerations.

**Reference**: A. N. Angelopoulos and S. Bates, "A gentle introduction to conformal prediction and distribution-free uncertainty quantification," arXiv preprint, arXiv:2107.07511, 2021.

### **2.5.4 Polynomial Chaos for Collision Probability**

Jones and Doostan (2013) applied polynomial chaos expansions for satellite collision probability estimation, providing an alternative uncertainty quantification approach for orbital mechanics applications.

**Reference**: B. A. Jones and A. Doostan, "Satellite collision probability estimation using polynomial chaos expansions," Adv. Space Res., vol. 52, no. 11, pp. 1860-1875, 2013.

---

## **2.6 Physics-Informed Machine Learning**

Karniadakis et al. (2021) provided a comprehensive review of physics-informed machine learning in Nature Reviews Physics. The paper establishes the theoretical framework for combining domain knowledge with data-driven learning, directly informing the hybrid approach used in HOPS.

**Reference**: G. E. Karniadakis, I. G. Kevrekidis, L. Lu, P. Perdikaris, S. Wang, and L. Yang, "Physics-informed machine learning," Nature Reviews Physics, vol. 3, no. 6, pp. 422-440, 2021.

---

## **2.7 Space Environment and Debris**

### **2.7.1 Kessler Syndrome**

Kessler and Cour-Palais (1978) first described the collision cascading phenomenon now known as Kessler Syndrome, where debris from collisions creates more debris, potentially making certain orbital regions unusable. This foundational work motivates debris tracking and reentry prediction efforts.

**Reference**: D. J. Kessler and B. G. Cour-Palais, "Collision frequency of artificial satellites: The creation of a debris belt," J. Geophys. Res. Space Phys., vol. 83, no. A6, pp. 2637-2646, 1978.

### **2.7.2 Space Environmentalism**

Lawrence et al. (2022) presented the case for space environmentalism in Nature Astronomy, highlighting the growing urgency of sustainable space operations and debris management. Accurate lifetime prediction is identified as a key capability for responsible space stewardship.

**Reference**: A. Lawrence et al., "The case for space environmentalism," Nature Astronomy, vol. 6, no. 4, pp. 428-435, 2022.

### **2.7.3 Starlink Geomagnetic Storm Losses**

Baruah et al. (2024) analyzed the February 2022 loss of 38 Starlink satellites due to a moderate geomagnetic storm, demonstrating how space weather can dramatically affect LEO satellites. This event underscores the importance of accurate density prediction for satellite operations.

**Reference**: Y. Baruah et al., "The loss of Starlink satellites in February 2022: How moderate geomagnetic storms can adversely affect assets in low-Earth orbit," Space Weather, vol. 22, no. 2, e2023SW003716, 2024.

---

## **2.8 Classical Orbital Mechanics**

King-Hele (1987) provided the definitive treatment of satellite orbits in an atmosphere, covering theoretical foundations of orbital decay due to atmospheric drag. The book remains a fundamental reference for understanding the physics underlying lifetime prediction.

**Reference**: D. King-Hele, Satellite Orbits in an Atmosphere: Theory and Application. Glasgow, UK: Blackie, 1987. ISBN: 978-0-216-92252-5.

---

## **2.9 Machine Learning Fundamentals**

Breiman (2001) introduced the Random Forest algorithm, which combines multiple decision trees through bagging to achieve robust predictions with reduced overfitting. Random Forest is the core ML algorithm used in HOPS due to its interpretability, efficiency, and strong performance on tabular data.

**Reference**: L. Breiman, "Random forests," Mach. Learn., vol. 45, no. 1, pp. 5-32, 2001.

---

## **2.10 Recent Advances (2024-2025)**

### **2.10.1 Random Forest Atmospheric Models**

Murphy et al. (2024) developed random forest models for storm-time atmospheric density dynamics, demonstrating the effectiveness of tree-based methods for space weather applications.

**Reference**: K. R. Murphy, A. J. Halford, et al., "Understanding and modeling the dynamics of storm-time atmospheric neutral density using random forests," arXiv preprint, arXiv:2407.00137, 2024.

### **2.10.2 SHAP Analysis for Interpretability**

Bard et al. (2025) applied SHAP (SHapley Additive exPlanations) value analysis to random forest atmospheric density models, providing interpretability tools for understanding ML predictions in space weather contexts.

**Reference**: C. Bard, K. Murphy, and A. Halford, "Elucidating the grey atmosphere: SHAP value analysis of a random forest atmospheric neutral density model," arXiv preprint, arXiv:2509.26299, 2025.

### **2.10.3 Mega-Constellation Analysis**

Dyreby et al. (2025) analyzed data quality and orbital decay in mega-constellations using physics-informed machine learning, addressing challenges specific to large satellite fleets.

**Reference**: K. Dyreby, F. Caldas, and C. Soares, "Analyzing data quality and decay in mega-constellations: A physics-informed machine learning approach," arXiv preprint, arXiv:2510.11242, 2025.

---

## **2.11 Research Gaps Identified**

Based on the literature survey, the following research gaps motivate HOPS development:

| Gap | Description | HOPS Contribution |
|-----|-------------|-------------------|
| **No hybrid physics-ML for lifetime** | Existing hybrids focus on short-term propagation, not lifetime prediction | First hybrid system specifically for orbital lifetime |
| **Gaussian uncertainty assumptions** | Most ML uncertainty methods assume normal distributions | Distribution-free conformal prediction |
| **Limited validation rigor** | Many studies report only in-sample metrics | LOSO cross-validation for honest assessment |
| **No operational integration** | Research systems lack real-time data feeds | Live Space-Track and NOAA integration |
| **Missing calibration analysis** | Few studies verify uncertainty calibration | 94% empirical coverage at 95% target |

---

## **2.12 Summary**

The literature survey reveals significant progress in both physics-based atmospheric modeling and machine learning applications to orbital mechanics. However, no existing system combines these approaches specifically for lifetime prediction with distribution-free uncertainty quantification. HOPS addresses this gap by integrating JB2008 physics, Random Forest residual learning, and Split Conformal Prediction into an operational web-based system.

---
---

# **CHAPTER 3**
# **SOFTWARE REQUIREMENTS SPECIFICATION**

---

## **3.1 Introduction**

The Software Requirements Specification (SRS) document provides a comprehensive description of all requirements for the HOPS (Hybrid Orbital Prediction System) software. This document serves as a blueprint for the development team and a reference for validation testing. It covers functional requirements, non-functional requirements, hardware specifications, software dependencies, and interface descriptions.

---

## **3.2 Hardware Requirements**

The following hardware specifications are required to run HOPS:

### **3.2.1 Development and Deployment Requirements**

| Component | Minimum Requirement | Recommended |
|-----------|---------------------|-------------|
| **Processor** | Intel Core i3 / AMD Ryzen 3 | Intel Core i5 / AMD Ryzen 5 or better |
| **RAM** | 4 GB | 8 GB or more |
| **Storage** | 2 GB free space | 5 GB SSD |
| **GPU** | Not required | Not required |
| **Network** | Internet connection (1 Mbps) | Broadband (10 Mbps+) |

### **3.2.2 Operating System Requirements**

| Operating System | Version Requirements |
|------------------|---------------------|
| **Windows** | Windows 10 (64-bit) or later |
| **macOS** | macOS 10.14 (Mojave) or later |
| **Linux** | Ubuntu 18.04+, Debian 10+, Fedora 30+, CentOS 8+ |

### **3.2.3 Display Requirements**

| Component | Requirement |
|-----------|-------------|
| **Screen Resolution** | 1366 × 768 minimum, 1920 × 1080 recommended |
| **Browser Window** | 1024 × 680 minimum |
| **Color Depth** | 24-bit True Color |

---

## **3.3 Software Requirements**

### **3.3.1 Programming Language and Runtime**

| Component | Specification |
|-----------|---------------|
| **Primary Language** | Python 3.9 or later |
| **Package Manager** | pip 21.0+ or conda 4.10+ |
| **Virtual Environment** | venv or conda environment |

### **3.3.2 Backend Technologies**

| Technology | Purpose | Version |
|------------|---------|---------|
| **Flask** | Web framework for REST API | 2.0+ |
| **NumPy** | Numerical computations | 1.21+ |
| **Pandas** | Data manipulation | 1.3+ |
| **Scikit-learn** | Machine learning (Random Forest) | 1.0+ |
| **SciPy** | Scientific computing | 1.7+ |
| **Requests** | HTTP client for API calls | 2.26+ |
| **PyYAML** | Configuration file parsing | 6.0+ |

### **3.3.3 Frontend Technologies**

| Technology | Purpose | Version |
|------------|---------|---------|
| **HTML5** | Page structure | - |
| **CSS3** | Styling and layout | - |
| **JavaScript** | Client-side interactivity | ES6+ |
| **Bootstrap** | Responsive UI framework | 5.0+ |
| **Chart.js** | Data visualization | 3.0+ |
| **jQuery** | DOM manipulation | 3.6+ |

### **3.3.4 Development Tools**

| Tool | Purpose |
|------|---------|
| **Visual Studio Code** | Primary IDE |
| **Git** | Version control |
| **Postman** | API testing |
| **pytest** | Unit testing framework |
| **Black** | Code formatting |
| **pylint** | Code quality analysis |

### **3.3.5 External Data Sources**

| Source | Purpose | Access Method |
|--------|---------|---------------|
| **Space-Track.org** | TLE data | REST API (authenticated) |
| **NOAA SWPC** | Space weather data | Public REST API |
| **CelesTrak** | Supplementary orbital data | Public API |

---

## **3.4 Software Description**

### **3.4.1 Python**

Python is a high-level, interpreted programming language known for its simplicity and extensive library ecosystem. Python 3.9+ is required for HOPS due to its improved performance, type hinting capabilities, and compatibility with modern machine learning libraries. Python's scientific computing stack (NumPy, Pandas, Scikit-learn) makes it ideal for data-intensive applications like orbital prediction.

### **3.4.2 Flask**

Flask is a lightweight WSGI (Web Server Gateway Interface) web application framework for Python. It provides the foundation for HOPS's REST API, handling HTTP requests, routing, and response generation. Flask's simplicity allows rapid development while maintaining flexibility for complex applications.

### **3.4.3 Scikit-learn**

Scikit-learn is Python's premier machine learning library, providing implementations of various algorithms including Random Forest. HOPS uses Scikit-learn's RandomForestRegressor for residual learning and its model persistence utilities for saving trained models.

### **3.4.4 NumPy and Pandas**

NumPy provides efficient array operations essential for numerical computations in the JB2008 physics model. Pandas offers DataFrame structures for managing TLE data, space weather time series, and prediction results.

### **3.4.5 Bootstrap**

Bootstrap is a CSS framework enabling responsive, mobile-first web design. HOPS uses Bootstrap for its web interface, ensuring compatibility across devices and browsers without extensive custom CSS development.

### **3.4.6 Chart.js**

Chart.js is a JavaScript library for creating interactive data visualizations. HOPS uses Chart.js to display orbital decay trajectories, prediction intervals, and historical accuracy metrics.

---

## **3.5 Functional Requirements**

### **3.5.1 Data Acquisition Module**

| Requirement ID | Description | Priority |
|----------------|-------------|----------|
| FR-DA-01 | System shall fetch TLE data from Space-Track.org using authenticated API | High |
| FR-DA-02 | System shall retrieve real-time F10.7 and Ap indices from NOAA SWPC | High |
| FR-DA-03 | System shall cache data locally to reduce API calls | Medium |
| FR-DA-04 | System shall handle API failures gracefully with retry logic | High |
| FR-DA-05 | System shall validate incoming data for completeness and format | Medium |

### **3.5.2 Physics Model Module**

| Requirement ID | Description | Priority |
|----------------|-------------|----------|
| FR-PM-01 | System shall implement JB2008 thermospheric density model | High |
| FR-PM-02 | System shall calculate atmospheric drag at specified altitudes | High |
| FR-PM-03 | System shall compute orbital decay rate from drag acceleration | High |
| FR-PM-04 | System shall estimate lifetime from current epoch to reentry | High |

### **3.5.3 Machine Learning Module**

| Requirement ID | Description | Priority |
|----------------|-------------|----------|
| FR-ML-01 | System shall train Random Forest model on historical residuals | High |
| FR-ML-02 | System shall save and load trained models | High |
| FR-ML-03 | System shall generate ML correction for physics predictions | High |
| FR-ML-04 | System shall provide feature importance rankings | Medium |

### **3.5.4 Uncertainty Quantification Module**

| Requirement ID | Description | Priority |
|----------------|-------------|----------|
| FR-UQ-01 | System shall implement Split Conformal Prediction | High |
| FR-UQ-02 | System shall compute prediction intervals at specified confidence levels | High |
| FR-UQ-03 | System shall validate coverage on calibration data | Medium |

### **3.5.5 Web Interface Module**

| Requirement ID | Description | Priority |
|----------------|-------------|----------|
| FR-WI-01 | System shall provide REST API endpoints for predictions | High |
| FR-WI-02 | System shall render interactive web pages | Medium |
| FR-WI-03 | System shall display prediction results with visualizations | Medium |
| FR-WI-04 | System shall support batch predictions for multiple satellites | Medium |

---

## **3.6 Non-Functional Requirements**

### **3.6.1 Performance Requirements**

| Requirement ID | Description | Target |
|----------------|-------------|--------|
| NFR-P-01 | Single prediction response time | < 100 ms |
| NFR-P-02 | Batch prediction (100 satellites) | < 5 seconds |
| NFR-P-03 | Model training time (32K records) | < 60 seconds |
| NFR-P-04 | Web page load time | < 2 seconds |

### **3.6.2 Reliability Requirements**

| Requirement ID | Description | Target |
|----------------|-------------|--------|
| NFR-R-01 | System availability | 99% uptime |
| NFR-R-02 | Graceful degradation on API failure | Required |
| NFR-R-03 | Data backup frequency | Daily |

### **3.6.3 Scalability Requirements**

| Requirement ID | Description | Target |
|----------------|-------------|--------|
| NFR-S-01 | Concurrent users supported | 100 |
| NFR-S-02 | Maximum tracked objects | 50,000 |
| NFR-S-03 | Historical data retention | 5 years |

### **3.6.4 Security Requirements**

| Requirement ID | Description |
|----------------|-------------|
| NFR-SE-01 | API credentials stored in environment variables |
| NFR-SE-02 | Input validation on all user inputs |
| NFR-SE-03 | HTTPS for production deployment |

---

## **3.7 Interface Requirements**

### **3.7.1 API Endpoints**

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/predict` | POST | Generate lifetime prediction for single satellite |
| `/api/batch_predict` | POST | Generate predictions for multiple satellites |
| `/api/satellites` | GET | List available satellites |
| `/api/health` | GET | System health check |

### **3.7.2 Request/Response Format**

**Prediction Request:**
```json
{
    "norad_id": 25544,
    "confidence_level": 0.95
}
```

**Prediction Response:**
```json
{
    "norad_id": 25544,
    "satellite_name": "ISS (ZARYA)",
    "prediction_date": "2025-12-06",
    "lifetime_days": 2847.5,
    "lower_bound": 2532.1,
    "upper_bound": 3162.9,
    "confidence_level": 0.95,
    "physics_baseline": 3105.2,
    "ml_correction": -257.7
}
```

---

## **3.8 Data Flow Diagram**

```
                    ┌─────────────────┐
                    │      User       │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │   Web Browser   │
                    └────────┬────────┘
                             │ HTTP Request
                             ▼
┌────────────────────────────────────────────────────────────┐
│                      HOPS System                           │
├────────────────────────────────────────────────────────────┤
│                                                            │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐ │
│  │ Flask API    │───▶│ Prediction   │───▶│ Response     │ │
│  │ Router       │    │ Engine       │    │ Formatter    │ │
│  └──────────────┘    └──────┬───────┘    └──────────────┘ │
│                             │                              │
│         ┌───────────────────┼───────────────────┐         │
│         ▼                   ▼                   ▼         │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐ │
│  │ JB2008       │    │ Random       │    │ Conformal    │ │
│  │ Physics      │    │ Forest       │    │ Prediction   │ │
│  └──────────────┘    └──────────────┘    └──────────────┘ │
│         │                   │                   │         │
│         └───────────────────┼───────────────────┘         │
│                             ▼                              │
│                    ┌──────────────┐                        │
│                    │ Data Store   │                        │
│                    │ (TLE, Weather│                        │
│                    │  Models)     │                        │
│                    └──────────────┘                        │
└────────────────────────────────────────────────────────────┘
         │                                    │
         ▼                                    ▼
┌─────────────────┐                  ┌─────────────────┐
│  Space-Track    │                  │   NOAA SWPC     │
│  (TLE Data)     │                  │  (Space Weather)│
└─────────────────┘                  └─────────────────┘
```

---

## **3.9 Summary**

This chapter specified the complete hardware and software requirements for HOPS implementation. The system requires modest hardware (4GB RAM, modern processor) and uses open-source Python-based technologies. Functional requirements cover data acquisition, physics modeling, machine learning, uncertainty quantification, and web interface. Non-functional requirements ensure acceptable performance, reliability, and security for operational deployment.

---
---

# **CHAPTER 4**
# **SYSTEM DESIGN**

---

## **4.1 High Level Design**

The high-level design provides an abstract view of the HOPS system, describing the major components, their interactions, and the overall system architecture. This section covers module classification, system architecture, and data flow diagrams.

---

### **4.1.1 Module Classification**

The HOPS system is organized into six primary modules, each responsible for specific functionality:

**Module 1: Data Acquisition Module**

| Attribute | Description |
|-----------|-------------|
| **Purpose** | Fetch and preprocess data from external sources |
| **Inputs** | API credentials, NORAD IDs, date ranges |
| **Outputs** | Cleaned TLE data, space weather indices |
| **Dependencies** | Requests library, Space-Track API, NOAA API |
| **Key Functions** | fetch_tle(), fetch_space_weather(), cache_data() |

**Module 2: Feature Engineering Module**

| Attribute | Description |
|-----------|-------------|
| **Purpose** | Transform raw data into model-ready features |
| **Inputs** | Raw TLE records, space weather data |
| **Outputs** | Feature vectors for physics and ML models |
| **Dependencies** | NumPy, Pandas |
| **Key Functions** | parse_tle(), compute_orbital_elements(), merge_features() |

**Module 3: Physics Model Module (JB2008)**

| Attribute | Description |
|-----------|-------------|
| **Purpose** | Compute physics-based lifetime predictions |
| **Inputs** | Orbital parameters, solar/geomagnetic indices |
| **Outputs** | Atmospheric density, drag force, lifetime estimate |
| **Dependencies** | NumPy, SciPy |
| **Key Functions** | compute_density(), calculate_drag(), predict_lifetime() |

**Module 4: Machine Learning Module**

| Attribute | Description |
|-----------|-------------|
| **Purpose** | Learn and predict physics model residuals |
| **Inputs** | Feature vectors, historical residuals |
| **Outputs** | ML correction term (f_ML) |
| **Dependencies** | Scikit-learn |
| **Key Functions** | train_model(), predict_residual(), save_model(), load_model() |

**Module 5: Uncertainty Quantification Module**

| Attribute | Description |
|-----------|-------------|
| **Purpose** | Compute prediction intervals using conformal prediction |
| **Inputs** | Calibration residuals, confidence level |
| **Outputs** | Prediction interval bounds |
| **Dependencies** | NumPy |
| **Key Functions** | calibrate(), compute_quantile(), get_interval() |

**Module 6: Web Interface Module**

| Attribute | Description |
|-----------|-------------|
| **Purpose** | Provide REST API and web UI for users |
| **Inputs** | HTTP requests with satellite IDs |
| **Outputs** | JSON responses, HTML pages |
| **Dependencies** | Flask, Jinja2, Bootstrap |
| **Key Functions** | predict_endpoint(), render_dashboard(), health_check() |

---

**Module Dependency Diagram:**

```
┌─────────────────────────────────────────────────────────────────┐
│                        Web Interface Module                      │
│                         (Flask REST API)                         │
└─────────────────────────────┬───────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Prediction Engine (Core)                      │
├─────────────────┬─────────────────────┬─────────────────────────┤
│  Physics Model  │  Machine Learning   │  Uncertainty            │
│  Module         │  Module             │  Quantification Module  │
│  (JB2008)       │  (Random Forest)    │  (Conformal Prediction) │
└────────┬────────┴──────────┬──────────┴────────────┬────────────┘
         │                   │                       │
         └───────────────────┼───────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Feature Engineering Module                     │
└─────────────────────────────┬───────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Data Acquisition Module                       │
├─────────────────────────────┬───────────────────────────────────┤
│      Space-Track API        │         NOAA SWPC API             │
└─────────────────────────────┴───────────────────────────────────┘
```

---

### **4.1.2 System Architecture**

The HOPS system follows a **layered architecture** pattern with clear separation of concerns:

**Layer 1: Presentation Layer**
- Web browser interface for end users
- REST API endpoints for programmatic access
- Response formatting (JSON, HTML)

**Layer 2: Application Layer**
- Request routing and validation
- Business logic coordination
- Session management

**Layer 3: Domain Layer**
- Physics model implementation (JB2008)
- Machine learning model (Random Forest)
- Uncertainty quantification (Conformal Prediction)
- Hybrid integration logic

**Layer 4: Data Access Layer**
- External API clients (Space-Track, NOAA)
- Local file system access
- Model persistence (pickle/joblib)

**Layer 5: External Services**
- Space-Track.org (TLE data)
- NOAA SWPC (Space weather)
- CelesTrak (Reentry data)

---

**System Architecture Diagram:**

```
┌─────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│    ┌─────────────┐         ┌─────────────┐         ┌─────────────┐     │
│    │   Browser   │         │  Mobile App │         │  External   │     │
│    │   Client    │         │   (Future)  │         │  System     │     │
│    └──────┬──────┘         └──────┬──────┘         └──────┬──────┘     │
│           │                       │                       │             │
│           └───────────────────────┼───────────────────────┘             │
│                                   │                                     │
│                          ┌────────▼────────┐                            │
│                          │   HTTPS/REST    │                            │
│                          │   Interface     │                            │
│                          └────────┬────────┘                            │
│  ┌────────────────────────────────┼────────────────────────────────┐   │
│  │                    PRESENTATION LAYER                            │   │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐   │   │
│  │  │ Flask Router │  │ Template     │  │ JSON Serializer      │   │   │
│  │  │              │  │ Engine       │  │                      │   │   │
│  │  └──────────────┘  └──────────────┘  └──────────────────────┘   │   │
│  └────────────────────────────────┬────────────────────────────────┘   │
│                                   │                                     │
│  ┌────────────────────────────────┼────────────────────────────────┐   │
│  │                    APPLICATION LAYER                             │   │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐   │   │
│  │  │ Request      │  │ Validation   │  │ Error Handler        │   │   │
│  │  │ Handler      │  │ Service      │  │                      │   │   │
│  │  └──────────────┘  └──────────────┘  └──────────────────────┘   │   │
│  └────────────────────────────────┬────────────────────────────────┘   │
│                                   │                                     │
│  ┌────────────────────────────────┼────────────────────────────────┐   │
│  │                      DOMAIN LAYER                                │   │
│  │  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌───────────┐  │   │
│  │  │  JB2008    │  │  Random    │  │ Conformal  │  │  Hybrid   │  │   │
│  │  │  Physics   │  │  Forest    │  │ Prediction │  │ Integrator│  │   │
│  │  │  Engine    │  │  Model     │  │ Engine     │  │           │  │   │
│  │  └────────────┘  └────────────┘  └────────────┘  └───────────┘  │   │
│  └────────────────────────────────┬────────────────────────────────┘   │
│                                   │                                     │
│  ┌────────────────────────────────┼────────────────────────────────┐   │
│  │                    DATA ACCESS LAYER                             │   │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐   │   │
│  │  │ SpaceTrack   │  │ NOAA Client  │  │ Model Repository     │   │   │
│  │  │ Client       │  │              │  │ (File System)        │   │   │
│  │  └──────────────┘  └──────────────┘  └──────────────────────┘   │   │
│  └────────────────────────────────┬────────────────────────────────┘   │
│                                   │                                     │
└───────────────────────────────────┼─────────────────────────────────────┘
                                    │
        ┌───────────────────────────┼───────────────────────────┐
        │                           │                           │
        ▼                           ▼                           ▼
┌───────────────┐         ┌─────────────────┐         ┌───────────────┐
│ Space-Track   │         │   NOAA SWPC     │         │   CelesTrak   │
│ (TLE Data)    │         │ (Space Weather) │         │ (Reentry Data)│
└───────────────┘         └─────────────────┘         └───────────────┘
```

---

### **4.1.3 Data Flow Diagram**

**Level 0: Context Diagram**

```
                              ┌─────────────────┐
                              │                 │
        TLE Request           │                 │           Prediction
    ─────────────────────────▶│                 │◀────────────────────────
                              │      HOPS       │           Result
        Space Weather         │     System      │
    ─────────────────────────▶│                 │
                              │                 │           Uncertainty
        User Query            │                 │◀────────────────────────
    ─────────────────────────▶│                 │           Bounds
                              └─────────────────┘
                                      ▲
                                      │
                              ┌───────┴───────┐
                              │               │
                        ┌─────┴─────┐   ┌─────┴─────┐
                        │Space-Track│   │   NOAA    │
                        │   .org    │   │   SWPC    │
                        └───────────┘   └───────────┘
```

---

**Level 1: Detailed Data Flow Diagram**

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                                                                             │
│   ┌─────────┐                                                               │
│   │  User   │                                                               │
│   └────┬────┘                                                               │
│        │ (1) Satellite ID, Confidence Level                                 │
│        ▼                                                                    │
│   ┌─────────────────┐                                                       │
│   │ 1.0 Receive     │                                                       │
│   │ User Request    │                                                       │
│   └────────┬────────┘                                                       │
│            │ (2) Validated Request                                          │
│            ▼                                                                │
│   ┌─────────────────┐         ┌─────────────────┐                          │
│   │ 2.0 Fetch       │────────▶│  D1: TLE Cache  │                          │
│   │ TLE Data        │◀────────│                 │                          │
│   └────────┬────────┘         └─────────────────┘                          │
│            │                           ▲                                    │
│            │                           │ (3) Cached/Fresh TLE               │
│            │                  ┌────────┴────────┐                          │
│            │                  │  Space-Track    │                          │
│            │                  │  API            │                          │
│            │                  └─────────────────┘                          │
│            │ (4) TLE Parameters                                            │
│            ▼                                                                │
│   ┌─────────────────┐         ┌─────────────────┐                          │
│   │ 3.0 Fetch       │────────▶│ D2: Weather     │                          │
│   │ Space Weather   │◀────────│ Cache           │                          │
│   └────────┬────────┘         └─────────────────┘                          │
│            │                           ▲                                    │
│            │                           │ (5) F10.7, Ap Indices              │
│            │                  ┌────────┴────────┐                          │
│            │                  │  NOAA SWPC      │                          │
│            │                  │  API            │                          │
│            │                  └─────────────────┘                          │
│            │ (6) Combined Features                                          │
│            ▼                                                                │
│   ┌─────────────────┐                                                       │
│   │ 4.0 Extract     │                                                       │
│   │ Features        │                                                       │
│   └────────┬────────┘                                                       │
│            │ (7) Feature Vector                                             │
│            ├──────────────────────────┐                                    │
│            ▼                          ▼                                    │
│   ┌─────────────────┐        ┌─────────────────┐                           │
│   │ 5.0 Compute     │        │ 6.0 Predict     │                           │
│   │ Physics         │        │ ML Residual     │                           │
│   │ Lifetime        │        │                 │                           │
│   └────────┬────────┘        └────────┬────────┘                           │
│            │                          │                                     │
│            │ (8) t_physics            │ (9) f_ML                            │
│            │                          │         ┌─────────────────┐        │
│            │                          │◀────────│ D3: Trained     │        │
│            │                          │         │ Model           │        │
│            │                          │         └─────────────────┘        │
│            └──────────┬───────────────┘                                    │
│                       │ (10) t_physics, f_ML                               │
│                       ▼                                                    │
│              ┌─────────────────┐                                           │
│              │ 7.0 Integrate   │                                           │
│              │ Hybrid          │                                           │
│              │ Prediction      │                                           │
│              └────────┬────────┘                                           │
│                       │ (11) t_hybrid                                      │
│                       ▼                                                    │
│              ┌─────────────────┐        ┌─────────────────┐                │
│              │ 8.0 Compute     │◀───────│ D4: Calibration │                │
│              │ Uncertainty     │        │ Quantiles       │                │
│              │ Bounds          │        └─────────────────┘                │
│              └────────┬────────┘                                           │
│                       │ (12) Prediction ± Uncertainty                      │
│                       ▼                                                    │
│              ┌─────────────────┐                                           │
│              │ 9.0 Format      │                                           │
│              │ Response        │                                           │
│              └────────┬────────┘                                           │
│                       │ (13) JSON/HTML Response                            │
│                       ▼                                                    │
│                  ┌─────────┐                                               │
│                  │  User   │                                               │
│                  └─────────┘                                               │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

**Data Dictionary:**

| Data Flow | Description | Format |
|-----------|-------------|--------|
| (1) User Request | Satellite ID and confidence level | JSON: {norad_id, confidence} |
| (2) Validated Request | Sanitized input parameters | Internal object |
| (3) TLE Data | Two-Line Element orbital data | String (TLE format) |
| (4) TLE Parameters | Parsed orbital elements | Dict: {a, e, i, Ω, ω, M, B*} |
| (5) Space Weather | Solar and geomagnetic indices | Dict: {F10.7, Ap, date} |
| (6) Combined Features | Merged orbital and weather data | Pandas DataFrame |
| (7) Feature Vector | Model-ready numerical features | NumPy array |
| (8) t_physics | Physics-based lifetime estimate | Float (days) |
| (9) f_ML | ML residual correction | Float (days) |
| (10) Components | Physics and ML outputs | Tuple (t_physics, f_ML) |
| (11) t_hybrid | Combined prediction | Float (days) |
| (12) Bounded Prediction | Prediction with intervals | Dict: {pred, lower, upper} |
| (13) Response | Formatted output | JSON or HTML |

---

## **4.2 Detailed Design**

The detailed design provides implementation-level specifications including class structures, interactions, and behavioral models.

---

### **4.2.1 Class Diagram**

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              CLASS DIAGRAM                                  │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────┐       ┌─────────────────────────────┐
│      «interface»            │       │      «interface»            │
│      DataSource             │       │      PredictionModel        │
├─────────────────────────────┤       ├─────────────────────────────┤
│ + fetch(params): DataFrame  │       │ + predict(features): float  │
│ + validate(data): bool      │       │ + get_name(): string        │
└──────────────┬──────────────┘       └──────────────┬──────────────┘
               │                                      │
       ┌───────┴───────┐                      ┌───────┴───────┐
       │               │                      │               │
       ▼               ▼                      ▼               ▼
┌─────────────┐ ┌─────────────┐    ┌─────────────┐ ┌─────────────────┐
│SpaceTrack   │ │NOAAClient   │    │JB2008Model  │ │RandomForest     │
│Client       │ │             │    │             │ │Residual         │
├─────────────┤ ├─────────────┤    ├─────────────┤ ├─────────────────┤
│-api_key     │ │-base_url    │    │-solar_coeffs│ │-model           │
│-base_url    │ │-cache       │    │-geo_coeffs  │ │-n_estimators    │
│-session     │ │             │    │             │ │-feature_names   │
├─────────────┤ ├─────────────┤    ├─────────────┤ ├─────────────────┤
│+fetch_tle() │ │+get_f107()  │    │+density()   │ │+train()         │
│+authenticate│ │+get_ap()    │    │+drag()      │ │+predict()       │
│+parse_tle() │ │+get_forecast│    │+lifetime()  │ │+save()          │
└─────────────┘ └─────────────┘    └─────────────┘ │+load()          │
                                                   │+importance()    │
                                                   └─────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                                                                             │
│  ┌─────────────────────────────┐       ┌─────────────────────────────┐     │
│  │    FeatureExtractor         │       │    ConformalPredictor       │     │
│  ├─────────────────────────────┤       ├─────────────────────────────┤     │
│  │ -orbital_features: list     │       │ -calibration_scores: array  │     │
│  │ -weather_features: list     │       │ -alpha: float               │     │
│  ├─────────────────────────────┤       ├─────────────────────────────┤     │
│  │ +extract(tle, weather): vec │       │ +calibrate(residuals): void │     │
│  │ +compute_altitude(): float  │       │ +get_quantile(): float      │     │
│  │ +compute_period(): float    │       │ +predict_interval(): tuple  │     │
│  │ +normalize(): array         │       │ +coverage_score(): float    │     │
│  └─────────────────────────────┘       └─────────────────────────────┘     │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                      HybridPredictor                                 │   │
│  ├─────────────────────────────────────────────────────────────────────┤   │
│  │ -physics_model: JB2008Model                                          │   │
│  │ -ml_model: RandomForestResidual                                      │   │
│  │ -conformal: ConformalPredictor                                       │   │
│  │ -feature_extractor: FeatureExtractor                                 │   │
│  ├─────────────────────────────────────────────────────────────────────┤   │
│  │ +predict(norad_id, confidence): PredictionResult                     │   │
│  │ +train(historical_data): void                                        │   │
│  │ +evaluate(test_data): Metrics                                        │   │
│  │ +get_physics_contribution(): float                                   │   │
│  │ +get_ml_contribution(): float                                        │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                           │                                                 │
│                           │ uses                                            │
│                           ▼                                                 │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                      PredictionResult                                │   │
│  ├─────────────────────────────────────────────────────────────────────┤   │
│  │ +norad_id: int                                                       │   │
│  │ +satellite_name: string                                              │   │
│  │ +prediction_date: datetime                                           │   │
│  │ +lifetime_days: float                                                │   │
│  │ +lower_bound: float                                                  │   │
│  │ +upper_bound: float                                                  │   │
│  │ +confidence_level: float                                             │   │
│  │ +physics_baseline: float                                             │   │
│  │ +ml_correction: float                                                │   │
│  ├─────────────────────────────────────────────────────────────────────┤   │
│  │ +to_json(): string                                                   │   │
│  │ +to_dict(): dict                                                     │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                      FlaskApp (Web Layer)                            │   │
│  ├─────────────────────────────────────────────────────────────────────┤   │
│  │ -app: Flask                                                          │   │
│  │ -predictor: HybridPredictor                                          │   │
│  │ -config: dict                                                        │   │
│  ├─────────────────────────────────────────────────────────────────────┤   │
│  │ +predict_endpoint(): Response                                        │   │
│  │ +batch_predict(): Response                                           │   │
│  │ +health_check(): Response                                            │   │
│  │ +render_dashboard(): HTML                                            │   │
│  │ +run(host, port): void                                               │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

**Class Descriptions:**

| Class | Responsibility |
|-------|----------------|
| **DataSource** | Interface for all data providers |
| **SpaceTrackClient** | Fetches TLE data from Space-Track.org API |
| **NOAAClient** | Fetches space weather data from NOAA SWPC |
| **PredictionModel** | Interface for prediction models |
| **JB2008Model** | Implements JB2008 thermospheric density physics |
| **RandomForestResidual** | ML model for learning physics residuals |
| **FeatureExtractor** | Transforms raw data to feature vectors |
| **ConformalPredictor** | Computes prediction intervals |
| **HybridPredictor** | Orchestrates hybrid prediction pipeline |
| **PredictionResult** | Data transfer object for results |
| **FlaskApp** | Web application controller |

---

### **4.2.2 Use Case Diagram**

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              USE CASE DIAGRAM                               │
│                                   HOPS                                      │
└─────────────────────────────────────────────────────────────────────────────┘

    ┌─────────┐                                           ┌─────────┐
    │         │                                           │         │
    │ Satellite│                                          │  Admin  │
    │ Operator │                                          │         │
    │         │                                           │         │
    └────┬────┘                                           └────┬────┘
         │                                                     │
         │    ┌───────────────────────────────────────────┐   │
         │    │                                           │   │
         ├───▶│  UC1: Request Lifetime Prediction         │   │
         │    │                                           │   │
         │    └───────────────────────────────────────────┘   │
         │                        │                           │
         │                        │ «include»                 │
         │                        ▼                           │
         │    ┌───────────────────────────────────────────┐   │
         │    │                                           │   │
         ├───▶│  UC2: View Prediction with Uncertainty    │   │
         │    │                                           │   │
         │    └───────────────────────────────────────────┘   │
         │                                                    │
         │    ┌───────────────────────────────────────────┐   │
         │    │                                           │   │
         ├───▶│  UC3: Batch Predict Fleet                 │   │
         │    │                                           │   │
         │    └───────────────────────────────────────────┘   │
         │                                                    │
         │    ┌───────────────────────────────────────────┐   │
         │    │                                           │   │
         ├───▶│  UC4: View Historical Accuracy            │   │
         │    │                                           │   │
         │    └───────────────────────────────────────────┘   │
         │                                                    │
         │    ┌───────────────────────────────────────────┐   │
         │    │                                           │◀──┤
         │    │  UC5: Retrain Model                       │   │
         │    │                                           │   │
         │    └───────────────────────────────────────────┘   │
         │                                                    │
         │    ┌───────────────────────────────────────────┐   │
         │    │                                           │◀──┤
         │    │  UC6: Configure System Parameters         │   │
         │    │                                           │   │
         │    └───────────────────────────────────────────┘   │
         │                                                    │
         │    ┌───────────────────────────────────────────┐   │
         │    │                                           │◀──┤
         │    │  UC7: Monitor System Health               │   │
         │    │                                           │   │
         │    └───────────────────────────────────────────┘   │
         │                                                    │
         │                                                    │
    ┌────┴────┐                                          ┌────┴────┐
    │         │                                          │         │
    │ Space   │                                          │  NOAA   │
    │ Agency  │                                          │  SWPC   │
    │         │                                          │ (Actor) │
    └─────────┘                                          └─────────┘
```

---

**Use Case Descriptions:**

| Use Case | Actor | Description |
|----------|-------|-------------|
| **UC1: Request Lifetime Prediction** | Satellite Operator, Space Agency | User submits satellite ID to get lifetime prediction |
| **UC2: View Prediction with Uncertainty** | Satellite Operator, Space Agency | View prediction result with confidence intervals |
| **UC3: Batch Predict Fleet** | Satellite Operator | Submit multiple satellites for batch prediction |
| **UC4: View Historical Accuracy** | Satellite Operator, Space Agency | Review model performance on past predictions |
| **UC5: Retrain Model** | Admin | Trigger model retraining with new data |
| **UC6: Configure System Parameters** | Admin | Modify system settings (confidence levels, cache TTL) |
| **UC7: Monitor System Health** | Admin | Check API status, data freshness, model status |

---

### **4.2.3 Sequence Diagram**

**Sequence Diagram: Single Satellite Prediction**

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           SEQUENCE DIAGRAM                                  │
│                    Single Satellite Lifetime Prediction                     │
└─────────────────────────────────────────────────────────────────────────────┘

  ┌─────┐   ┌─────────┐   ┌──────────┐   ┌─────────┐   ┌────────┐   ┌────────┐
  │User │   │FlaskApp │   │SpaceTrack│   │  NOAA   │   │ JB2008 │   │   ML   │
  └──┬──┘   └────┬────┘   └────┬─────┘   └────┬────┘   └───┬────┘   └───┬────┘
     │           │             │              │            │            │
     │  POST /predict          │              │            │            │
     │  {norad_id: 25544}      │              │            │            │
     │──────────▶│             │              │            │            │
     │           │             │              │            │            │
     │           │  fetch_tle(25544)          │            │            │
     │           │────────────▶│              │            │            │
     │           │             │              │            │            │
     │           │  TLE data   │              │            │            │
     │           │◀────────────│              │            │            │
     │           │             │              │            │            │
     │           │  get_space_weather()       │            │            │
     │           │───────────────────────────▶│            │            │
     │           │             │              │            │            │
     │           │  F10.7, Ap indices         │            │            │
     │           │◀───────────────────────────│            │            │
     │           │             │              │            │            │
     │           │  extract_features(tle, weather)         │            │
     │           │─────────────────────────────────────────┼───────────▶│
     │           │             │              │            │            │
     │           │  compute_lifetime(features)│            │            │
     │           │────────────────────────────────────────▶│            │
     │           │             │              │            │            │
     │           │  t_physics = 2847.5 days   │            │            │
     │           │◀────────────────────────────────────────│            │
     │           │             │              │            │            │
     │           │  predict_residual(features)│            │            │
     │           │─────────────────────────────────────────────────────▶│
     │           │             │              │            │            │
     │           │  f_ML = -257.7 days        │            │            │
     │           │◀─────────────────────────────────────────────────────│
     │           │             │              │            │            │
     │           │  t_hybrid = t_physics + f_ML            │            │
     │           │  t_hybrid = 2847.5 + (-257.7) = 2589.8  │            │
     │           │             │              │            │            │
     │           │  compute_interval(t_hybrid, 0.95)       │            │
     │           │             │              │            │            │
     │           │  [2274.4, 2905.2]          │            │            │
     │           │             │              │            │            │
     │  JSON Response          │              │            │            │
     │  {lifetime: 2589.8,     │              │            │            │
     │   lower: 2274.4,        │              │            │            │
     │   upper: 2905.2}        │              │            │            │
     │◀──────────│             │              │            │            │
     │           │             │              │            │            │
  ┌──┴──┐   ┌────┴────┐   ┌────┴─────┐   ┌────┴────┐   ┌───┴────┐   ┌───┴────┐
  │User │   │FlaskApp │   │SpaceTrack│   │  NOAA   │   │ JB2008 │   │   ML   │
  └─────┘   └─────────┘   └──────────┘   └─────────┘   └────────┘   └────────┘
```

---

**Sequence Diagram: Model Training**

```
  ┌─────┐   ┌─────────┐   ┌──────────┐   ┌─────────┐   ┌────────┐   ┌────────┐
  │Admin│   │FlaskApp │   │DataLoader│   │ JB2008  │   │   ML   │   │Conformal│
  └──┬──┘   └────┬────┘   └────┬─────┘   └────┬────┘   └───┬────┘   └───┬────┘
     │           │             │              │            │            │
     │  POST /train            │              │            │            │
     │──────────▶│             │              │            │            │
     │           │             │              │            │            │
     │           │  load_historical_data()    │            │            │
     │           │────────────▶│              │            │            │
     │           │             │              │            │            │
     │           │  DataFrame (32,413 rows)   │            │            │
     │           │◀────────────│              │            │            │
     │           │             │              │            │            │
     │           │  loop: for each record     │            │            │
     │           │  ┌─────────────────────────┼────────────┼────────────┤
     │           │  │ compute_physics_lifetime│            │            │
     │           │  │────────────────────────▶│            │            │
     │           │  │                         │            │            │
     │           │  │ t_physics               │            │            │
     │           │  │◀────────────────────────│            │            │
     │           │  │                         │            │            │
     │           │  │ residual = actual - t_physics        │            │
     │           │  └─────────────────────────┼────────────┼────────────┤
     │           │             │              │            │            │
     │           │  train(features, residuals)│            │            │
     │           │─────────────────────────────────────────▶│            │
     │           │             │              │            │            │
     │           │  Model trained             │            │            │
     │           │◀─────────────────────────────────────────│            │
     │           │             │              │            │            │
     │           │  calibrate(validation_residuals)        │            │
     │           │─────────────────────────────────────────────────────▶│
     │           │             │              │            │            │
     │           │  Quantiles computed        │            │            │
     │           │◀─────────────────────────────────────────────────────│
     │           │             │              │            │            │
     │           │  save_model()              │            │            │
     │           │             │              │            │            │
     │  Training complete      │              │            │            │
     │  {accuracy: 99.5%}      │              │            │            │
     │◀──────────│             │              │            │            │
     │           │             │              │            │            │
  ┌──┴──┐   ┌────┴────┐   ┌────┴─────┐   ┌────┴────┐   ┌───┴────┐   ┌───┴────┐
  │Admin│   │FlaskApp │   │DataLoader│   │ JB2008  │   │   ML   │   │Conformal│
  └─────┘   └─────────┘   └──────────┘   └─────────┘   └────────┘   └────────┘
```

---

### **4.2.4 Activity Diagrams**

**Activity Diagram: Lifetime Prediction Process**

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           ACTIVITY DIAGRAM                                  │
│                      Lifetime Prediction Process                            │
└─────────────────────────────────────────────────────────────────────────────┘

                              ┌───────────────┐
                              │    START      │
                              └───────┬───────┘
                                      │
                                      ▼
                              ┌───────────────┐
                              │ Receive User  │
                              │ Request       │
                              └───────┬───────┘
                                      │
                                      ▼
                              ◆───────────────◆
                             ╱                 ╲
                            ╱   Valid Input?    ╲
                            ╲                   ╱
                             ╲                 ╱
                              ◆───────┬───────◆
                                 Yes  │  No
                       ┌──────────────┴──────────────┐
                       │                             │
                       ▼                             ▼
               ┌───────────────┐             ┌───────────────┐
               │ Check TLE     │             │ Return Error  │
               │ Cache         │             │ Response      │
               └───────┬───────┘             └───────┬───────┘
                       │                             │
                       ▼                             ▼
               ◆───────────────◆             ┌───────────────┐
              ╱                 ╲             │     END       │
             ╱  Cache Valid?     ╲            └───────────────┘
             ╲                   ╱
              ╲                 ╱
               ◆───────┬───────◆
                  Yes  │  No
       ┌───────────────┴───────────────┐
       │                               │
       ▼                               ▼
┌───────────────┐              ┌───────────────┐
│ Use Cached    │              │ Fetch from    │
│ TLE Data      │              │ Space-Track   │
└───────┬───────┘              └───────┬───────┘
        │                              │
        │                              ▼
        │                      ┌───────────────┐
        │                      │ Update Cache  │
        │                      └───────┬───────┘
        │                              │
        └──────────────┬───────────────┘
                       │
                       ▼
               ┌───────────────┐
               │ Fetch Space   │
               │ Weather Data  │
               └───────┬───────┘
                       │
                       ▼
               ┌───────────────┐
               │ Extract       │
               │ Features      │
               └───────┬───────┘
                       │
                       ▼
         ══════════════╪══════════════
        ║              │              ║
        ║   PARALLEL EXECUTION        ║
        ║              │              ║
         ══════════════╪══════════════
                       │
        ┌──────────────┴──────────────┐
        │                             │
        ▼                             ▼
┌───────────────┐             ┌───────────────┐
│ Compute       │             │ Predict ML    │
│ JB2008        │             │ Residual      │
│ t_physics     │             │ f_ML          │
└───────┬───────┘             └───────┬───────┘
        │                             │
        └──────────────┬──────────────┘
                       │
         ══════════════╪══════════════
        ║              │              ║
        ║   SYNCHRONIZATION           ║
        ║              │              ║
         ══════════════╪══════════════
                       │
                       ▼
               ┌───────────────┐
               │ Integrate:    │
               │ t_hybrid =    │
               │ t_physics +   │
               │ f_ML          │
               └───────┬───────┘
                       │
                       ▼
               ┌───────────────┐
               │ Compute       │
               │ Conformal     │
               │ Interval      │
               └───────┬───────┘
                       │
                       ▼
               ┌───────────────┐
               │ Format        │
               │ Response      │
               └───────┬───────┘
                       │
                       ▼
               ┌───────────────┐
               │ Return        │
               │ Prediction    │
               └───────┬───────┘
                       │
                       ▼
               ┌───────────────┐
               │     END       │
               └───────────────┘
```

---

**Activity Diagram: Model Training Process**

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           ACTIVITY DIAGRAM                                  │
│                        Model Training Process                               │
└─────────────────────────────────────────────────────────────────────────────┘

                              ┌───────────────┐
                              │    START      │
                              └───────┬───────┘
                                      │
                                      ▼
                              ┌───────────────┐
                              │ Load Training │
                              │ Configuration │
                              └───────┬───────┘
                                      │
                                      ▼
                              ┌───────────────┐
                              │ Load Historical│
                              │ TLE Dataset   │
                              └───────┬───────┘
                                      │
                                      ▼
                              ┌───────────────┐
                              │ Load Reentry  │
                              │ Ground Truth  │
                              └───────┬───────┘
                                      │
                                      ▼
                              ┌───────────────┐
                              │ Merge TLE     │
                              │ with Weather  │
                              └───────┬───────┘
                                      │
                                      ▼
                     ┌────────────────────────────────┐
                     │    LOOP: For Each Record       │
                     │    ┌───────────────────────┐   │
                     │    │                       │   │
                     │    ▼                       │   │
                     │ ┌───────────────┐          │   │
                     │ │ Compute       │          │   │
                     │ │ t_physics     │          │   │
                     │ └───────┬───────┘          │   │
                     │         │                  │   │
                     │         ▼                  │   │
                     │ ┌───────────────┐          │   │
                     │ │ Calculate     │          │   │
                     │ │ Residual =    │          │   │
                     │ │ Actual -      │          │   │
                     │ │ t_physics     │          │   │
                     │ └───────┬───────┘          │   │
                     │         │                  │   │
                     │         └──────────────────┘   │
                     └────────────────┬───────────────┘
                                      │
                                      ▼
                              ┌───────────────┐
                              │ Split Data:   │
                              │ Train (70%)   │
                              │ Cal (15%)     │
                              │ Test (15%)    │
                              └───────┬───────┘
                                      │
                                      ▼
                              ┌───────────────┐
                              │ Train Random  │
                              │ Forest on     │
                              │ Residuals     │
                              └───────┬───────┘
                                      │
                                      ▼
                              ┌───────────────┐
                              │ Calibrate     │
                              │ Conformal     │
                              │ Predictor     │
                              └───────┬───────┘
                                      │
                                      ▼
                              ┌───────────────┐
                              │ Evaluate on   │
                              │ Test Set      │
                              └───────┬───────┘
                                      │
                                      ▼
                              ◆───────────────◆
                             ╱                 ╲
                            ╱  Accuracy         ╲
                            ╲  Acceptable?      ╱
                             ╲                 ╱
                              ◆───────┬───────◆
                                 Yes  │  No
                       ┌──────────────┴──────────────┐
                       │                             │
                       ▼                             ▼
               ┌───────────────┐             ┌───────────────┐
               │ Save Model    │             │ Adjust        │
               │ to Disk       │             │ Hyperparameters│
               └───────┬───────┘             └───────┬───────┘
                       │                             │
                       ▼                             │
               ┌───────────────┐                     │
               │ Log Metrics   │                     │
               └───────┬───────┘                     │
                       │                             │
                       ▼                             │
               ┌───────────────┐                     │
               │     END       │◀────────────────────┘
               └───────────────┘
```

---

**Activity Diagram: Data Acquisition Process**

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           ACTIVITY DIAGRAM                                  │
│                       Data Acquisition Process                              │
└─────────────────────────────────────────────────────────────────────────────┘

                              ┌───────────────┐
                              │    START      │
                              └───────┬───────┘
                                      │
                                      ▼
         ══════════════════════════════════════════════
        ║                                              ║
        ║              PARALLEL SWIM LANES             ║
        ║                                              ║
         ══════════════════════════════════════════════
                       │
        ┌──────────────┴──────────────┐
        │                             │
        ▼                             ▼
┌───────────────────┐       ┌───────────────────┐
│   TLE ACQUISITION │       │ WEATHER ACQUISITION│
└───────┬───────────┘       └───────┬───────────┘
        │                           │
        ▼                           ▼
┌───────────────┐           ┌───────────────┐
│ Authenticate  │           │ Check NOAA    │
│ Space-Track   │           │ API Status    │
└───────┬───────┘           └───────┬───────┘
        │                           │
        ▼                           ▼
◆───────────────◆           ◆───────────────◆
╱                 ╲         ╱                 ╲
╲  Auth Success?  ╱         ╲  API Available? ╱
 ╲               ╱           ╲               ╱
  ◆──────┬──────◆             ◆──────┬──────◆
    Yes  │  No                  Yes  │  No
    │    │                      │    │
    │    ▼                      │    ▼
    │  ┌─────────┐              │  ┌─────────┐
    │  │ Retry   │              │  │Use Cached│
    │  │ (3x)    │              │  │ Weather │
    │  └────┬────┘              │  └────┬────┘
    │       │                   │       │
    ▼       ▼                   ▼       │
┌───────────────┐           ┌───────────────┐
│ Query TLE     │           │ Fetch F10.7   │
│ by NORAD ID   │           │ Index         │
└───────┬───────┘           └───────┬───────┘
        │                           │
        ▼                           ▼
┌───────────────┐           ┌───────────────┐
│ Parse TLE     │           │ Fetch Ap      │
│ Format        │           │ Index         │
└───────┬───────┘           └───────┬───────┘
        │                           │
        ▼                           ▼
┌───────────────┐           ┌───────────────┐
│ Validate      │           │ Validate      │
│ Orbital       │           │ Weather       │
│ Elements      │           │ Ranges        │
└───────┬───────┘           └───────┬───────┘
        │                           │
        ▼                           ▼
┌───────────────┐           ┌───────────────┐
│ Cache TLE     │           │ Cache Weather │
│ Data          │           │ Data          │
└───────┬───────┘           └───────┬───────┘
        │                           │
        └──────────────┬────────────┘
                       │
         ══════════════╪══════════════
        ║              │              ║
        ║   SYNCHRONIZATION           ║
        ║              │              ║
         ══════════════╪══════════════
                       │
                       ▼
               ┌───────────────┐
               │ Merge TLE     │
               │ and Weather   │
               │ by Timestamp  │
               └───────┬───────┘
                       │
                       ▼
               ┌───────────────┐
               │ Return        │
               │ Combined      │
               │ Dataset       │
               └───────┬───────┘
                       │
                       ▼
               ┌───────────────┐
               │     END       │
               └───────────────┘
```

---

## **4.3 Summary**

This chapter presented the complete system design for HOPS including:

- **High-Level Design**: Module classification showing 6 primary modules, layered system architecture with 5 layers, and Level 0/1 data flow diagrams
- **Detailed Design**: Class diagram with 11 classes and their relationships, use case diagram with 7 use cases for 3 actors, sequence diagrams for prediction and training flows, and activity diagrams for key processes

The design follows software engineering best practices including:
- Separation of concerns through layered architecture
- Interface-based abstraction for extensibility
- Parallel processing for performance optimization
- Clear data flow with defined interfaces

---
---

# **POSTER CONTENT**

---

## **Project Title:**
**HOPS: Hybrid Orbital Prediction System for Satellite Lifetime Monitoring Using Physics-Informed Machine Learning**

---

## **Objectives:**

1. **To develop** a hybrid prediction system combining JB2008 atmospheric physics model with Random Forest machine learning for accurate satellite orbital lifetime estimation

2. **To implement** distribution-free uncertainty quantification using Split Conformal Prediction that provides guaranteed coverage probability without Gaussian assumptions

3. **To create** a real-time web API integrating NOAA space weather data (F10.7 solar flux, Ap index) and CelesTrak TLE feeds for operational deployment

4. **To validate** prediction accuracy through rigorous Leave-One-Satellite-Out (LOSO) cross-validation on 6 satellites with confirmed reentry dates

5. **To achieve** calibrated 95% prediction intervals enabling reliable decision-making for satellite operators and space agencies

---

## **Procedure:**

1. **Data Acquisition** – Collect TLE data, NOAA space weather (F10.7, Ap), and solar cycle forecasts

2. **Feature Extraction** – Parse orbital parameters and integrate with space weather indices

3. **Physics Prediction** – Compute lifetime using JB2008 atmospheric density model → t_physics

4. **ML Correction** – Train Random Forest to learn physics model errors → f_ML

5. **Hybrid Integration** – Combine: **t_hybrid = t_physics + f_ML**

6. **Uncertainty Quantification** – Apply Split Conformal Prediction for 95% confidence bounds

7. **Output** – Generate **Lifetime ± Uncertainty (days)**

---

## **Outcomes:**

| Metric | Value |
|--------|-------|
| **Dataset** | 32,413 TLE records from 6 satellites with confirmed reentries |
| **Continuous Monitoring Accuracy** | 99.5% MAE reduction (2433 → 11.65 days) |
| **LOSO Generalization** | 11.7% improvement on unseen satellites |
| **Conformal Coverage** | 94.0% empirical at 95% target |
| **Key Satellites Validated** | UARS, ROSAT, Iridium-33, COSMOS-2251, Tiangong-1, GOCE |
| **Deployment** | Real-time Flask web API with interactive visualization |

---
---

# **PRESENTATION SCRIPT**

---

## **Opening (30 seconds)**

> "Good morning/afternoon sir/madam. I am [Your Name] and this is my teammate [Partner Name]. Today we are presenting our project **HOPS – Hybrid Orbital Prediction System** for predicting satellite lifetime.
>
> As you know, there are more than 10,000 active satellites and millions of debris pieces orbiting Earth right now. Knowing when these objects will fall back to Earth is very important for safety and space management."

---

## **Problem Statement (45 seconds)**

> "So what is the problem we are solving?
>
> Currently, scientists use physics-based models like JB2008 to predict when a satellite will reenter. But these models have a big problem – their predictions can be wrong by **more than 6 years**. Why? Because the atmosphere keeps changing due to solar activity, and physics models cannot capture all these variations.
>
> On the other hand, pure machine learning models can give good accuracy, but they don't tell us *how confident* we should be in their predictions. For safety-critical decisions, we need both – **accuracy and uncertainty bounds**."

---

## **Our Solution (60 seconds)**

> "This is where HOPS comes in. Our system combines the best of both worlds.
>
> *[Point to flowchart]*
>
> Let me explain how it works:
>
> **First**, we collect three types of data:
> - TLE data from Space-Track.org – this gives us satellite position and orbit information
> - Space weather data from NOAA – solar flux and geomagnetic indices
> - Solar cycle forecast for long-term predictions
>
> **Second**, we extract features from this data – orbital parameters like altitude, eccentricity, and drag coefficient.
>
> **Third**, this data goes into two parallel paths:
> - **JB2008 Physics Model** calculates lifetime based on atmospheric drag
> - **Random Forest ML Model** learns the errors that physics model makes
>
> **Fourth**, we combine both: **t_hybrid = t_physics + f_ML**
>
> **Finally**, we apply Conformal Prediction to give uncertainty bounds – so we can say the satellite will reenter in 100 days, plus or minus 15 days."

---

## **Results (45 seconds)**

> "Now let me share our results.
>
> We tested HOPS on **32,413 TLE records** from 6 satellites that have already reentered – like UARS, ROSAT, and Tiangong-1.
>
> *[Point to results table]*
>
> - Physics model alone had **2,433 days error** – that's almost 7 years wrong
> - Our hybrid model reduced this to just **11.65 days** – that's **99.5% improvement**
> - Our uncertainty bounds achieved **94% coverage** at 95% target level
>
> This means our predictions are not only accurate but also reliable."

---

## **Key Features (30 seconds)**

> "What makes HOPS unique?
>
> 1. **Hybrid approach** – Physics gives interpretability, ML gives accuracy
> 2. **Distribution-free uncertainty** – No Gaussian assumptions needed
> 3. **Real-time capable** – Deployed as web API with live data integration
> 4. **Honest validation** – We tested on completely unseen satellites using Leave-One-Satellite-Out method"

---

## **Limitations (20 seconds)**

> "We also want to be honest about limitations.
>
> When we tested on satellites the model has never seen before, improvement drops to around 12%. This tells us the model learns satellite-specific patterns. For brand new debris with no history, we recommend using the uncertainty bounds for decision making."

---

## **Conclusion (20 seconds)**

> "In conclusion, HOPS provides accurate lifetime predictions with quantified uncertainty for satellite operators. It combines physics knowledge with machine learning power and is ready for real-world deployment.
>
> Thank you. We are happy to answer your questions."

---

## **Expected Questions & Answers**

**Q: Why Random Forest and not Deep Learning?**
> "Sir/Madam, Random Forest works better for our dataset size of 32,000 records. Deep learning needs much more data. Also, Random Forest gives us feature importance which helps explain predictions."

**Q: What is Conformal Prediction?**
> "It is a statistical method that gives prediction intervals without assuming any distribution. If we set 95% confidence, we are guaranteed that 95% of true values will fall within our bounds."

**Q: What is JB2008?**
> "JB2008 is Jacchia-Bowman 2008 model. It calculates atmospheric density at different altitudes using solar and geomagnetic activity data. Higher density means more drag and faster decay."

**Q: What is TLE data?**
> "TLE stands for Two-Line Element. It is a standard format containing satellite orbital parameters like altitude, inclination, and eccentricity. Space-Track.org provides this data for all tracked objects."

**Q: How fast is prediction?**
> "Single prediction takes less than 100 milliseconds. Training on full dataset takes about 30 seconds on normal laptop."

**Q: Future scope?**
> "We plan to add more satellites for training, implement transfer learning for new objects, and integrate with collision avoidance systems."

---
---

# **REFERENCES**

1. J. M. Picone, A. E. Hedin, D. P. Drob, and A. C. Aikin, "NRLMSISE-00 empirical model of the atmosphere: Statistical comparisons and scientific issues," *J. Geophys. Res. Space Phys.*, vol. 107, no. A12, 2002.

2. B. R. Bowman, W. K. Tobiska, F. A. Marcos, C. Y. Huang, C. S. Lin, and W. J. Burke, "A new empirical thermospheric density model JB2008 using new solar and geomagnetic indices," *Proc. AIAA/AAS Astrodyn. Specialist Conf.*, Paper AIAA 2008-6438, 2008.

3. S. L. Bruinsma, "The DTM-2013 thermosphere model," *J. Space Weather Space Clim.*, vol. 5, p. A1, 2015.

4. M. F. Storz, B. R. Bowman, M. J. Branson, S. J. Casali, and W. K. Tobiska, "High accuracy satellite drag model (HASDM)," *Adv. Space Res.*, vol. 36, no. 12, pp. 2497-2505, 2005.

5. J. T. Emmert, "Thermospheric mass density: A review," *Adv. Space Res.*, vol. 56, no. 5, pp. 773-824, 2015.

6. J. F. San-Juan, M. San-Martín, I. Pérez, and R. López, "Hybrid perturbation methods based on statistical time series models," *Adv. Space Res.*, vol. 57, no. 8, pp. 1641-1651, 2016.

7. H. Peng and X. Bai, "Exploring capability of support vector machine for improving satellite orbit prediction," *J. Aerosp. Inf. Syst.*, vol. 15, no. 8, pp. 449-456, 2018.

8. P. M. Mehta, R. Linares, and E. K. Sutton, "A quasi-physical dynamic reduced order model for thermospheric mass density via Hermitian space-dynamic mode decomposition," *Space Weather*, vol. 16, no. 5, pp. 569-588, 2018.

9. V. Vovk, A. Gammerman, and G. Shafer, *Algorithmic Learning in a Random World*. New York, NY, USA: Springer, 2005.

10. J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani, and L. Wasserman, "Distribution-free predictive inference for regression," *J. Amer. Statist. Assoc.*, vol. 113, no. 523, pp. 1094-1111, 2018.

11. A. N. Angelopoulos and S. Bates, "A gentle introduction to conformal prediction and distribution-free uncertainty quantification," *arXiv preprint*, arXiv:2107.07511, 2021.

12. G. E. Karniadakis, I. G. Kevrekidis, L. Lu, P. Perdikaris, S. Wang, and L. Yang, "Physics-informed machine learning," *Nature Reviews Physics*, vol. 3, no. 6, pp. 422-440, 2021.

13. D. J. Kessler and B. G. Cour-Palais, "Collision frequency of artificial satellites: The creation of a debris belt," *J. Geophys. Res. Space Phys.*, vol. 83, no. A6, pp. 2637-2646, 1978.

14. A. Lawrence et al., "The case for space environmentalism," *Nature Astronomy*, vol. 6, no. 4, pp. 428-435, 2022.

15. L. Breiman, "Random forests," *Mach. Learn.*, vol. 45, no. 1, pp. 5-32, 2001.

16. D. King-Hele, *Satellite Orbits in an Atmosphere: Theory and Application*. Glasgow, UK: Blackie, 1987. ISBN: 978-0-216-92252-5.

17. F. Caldas and C. Soares, "Precise and efficient orbit prediction in LEO with machine learning using exogenous variables," *arXiv preprint*, arXiv:2407.11026, 2024.

18. D. Izzo, G. Acciarini, and F. Biscani, "NeuralODEs for VLEO simulations: Introducing thermoNET for thermosphere modeling," *arXiv preprint*, arXiv:2405.19384, 2024.

19. Y. Baruah et al., "The loss of Starlink satellites in February 2022: How moderate geomagnetic storms can adversely affect assets in low-Earth orbit," *Space Weather*, vol. 22, no. 2, e2023SW003716, 2024.

20. B. A. Jones and A. Doostan, "Satellite collision probability estimation using polynomial chaos expansions," *Adv. Space Res.*, vol. 52, no. 11, pp. 1860-1875, 2013.

---
