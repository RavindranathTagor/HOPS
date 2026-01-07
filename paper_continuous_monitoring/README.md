# HOLP: Hybrid Orbital Lifetime Predictor

## Paper Overview

This folder contains the IEEE conference paper presenting **HOLP** (Hybrid Orbital Lifetime Predictor), a physics-ML system for **continuous monitoring** of tracked LEO objects.

## Key Message

> "For satellites you're already tracking, HOLP achieves **99% improvement** in prediction accuracy. This is a **monitoring tool** optimized for operational satellite fleet management."

## Paper Structure

| File | Description |
|------|-------------|
| `main.tex` | Complete IEEE-format LaTeX paper |
| `references.bib` | BibTeX references with DOI/URL hyperlinks |
| `figures/` | 8 publication-quality figures |

## Key Results

| Metric | Physics Only | HOLP | Improvement |
|--------|-------------|------|-------------|
| MAE (days) | 1564.14 | 15.58 | **99.0%** |
| RMSE (days) | 2014.82 | 24.38 | **98.8%** |
| R² Score | -0.37 | 0.9963 | — |
| 95% Coverage | N/A | 94.3% | ✓ |

## Figures

1. **fig1_system_architecture** - Hybrid architecture diagram
2. **fig2_continuous_monitoring** - Prediction convergence concept
3. **fig3_per_satellite_performance** - Per-satellite MAE breakdown
4. **fig4_conformal_calibration** - Uncertainty calibration curve
5. **fig5_solar_robustness** - Solar cycle sensitivity
6. **fig6_realtime_integration** - Real-time data workflow
7. **fig7_case_study_tiangong1** - TIANGONG-1 monitoring case study
8. **fig8_summary_table** - Visual summary of results

## Compilation

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Target Venues

1. **IEEE Transactions on Aerospace and Electronic Systems** (Primary)
2. **AIAA SpaceOps Conference**
3. **Advances in Space Research**
4. **Journal of Spacecraft and Rockets**

## Citation

```bibtex
@article{author2025holp,
  title={HOLP: Hybrid Orbital Lifetime Predictor for Continuous Monitoring and Prediction of Tracked LEO Objects},
  author={Author Name},
  journal={IEEE Transactions on Aerospace and Electronic Systems},
  year={2025}
}
```
