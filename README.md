# Probabilistic PV Forecasting — Amazonian Tropical Climate

**Companion code for:**

> Bruno Gonçalves de Oliveira (2025). *Probabilistic Interval Forecasting of
> Photovoltaic Generation via Irradiance-Regime-Stratified Quantile Regression
> in the Amazonian Tropical Climate*. Applied Energy (under review).

---

## Overview

This repository contains the full reproducible pipeline for a two-stage
probabilistic photovoltaic (PV) generation forecasting framework evaluated on
six years (2018–2023) of hourly data from a 10.08 kWp rooftop system in
Tucuruí, Pará, Brazil.

**Stage 1 — Hybrid deterministic model**
A dynamic-gating MLP/XGBoost ensemble that assigns each forecast hour to the
most appropriate learner based on a data-driven irradiance threshold.
Achieves MAE = 729 Wh, R² = 0.77 on the held-out test set (27.4% improvement
over persistence).

**Stage 2 — Regime-stratified quantile regression**
LightGBM quantile models trained separately for three irradiance regimes
(tertile-defined). Stratification raises PICP by 5.6 pp while *simultaneously*
reducing PINAW from 0.297 → 0.261. A scalar post-processing factor
(λ = 1.169) aligns empirical coverage with the 80% nominal target
(final PICP = 79.3%, PINAW = 0.306).

---

## Repository Structure

```
.
├── dados/                          # Raw and processed data
│   └── OpenMeteo_wh.csv            # Hourly meteorological + PV data (2018–2023)
├── modelos/
│   ├── preprocessamento.py         # VIF-based feature selection & data splitting
│   ├── feature_selection.py        # Variance Inflation Factor analysis
│   ├── hibrido_mlp_xgb_robusto.py  # Stage 1: hybrid MLP/XGBoost model
│   ├── analisar_regimes_pos_vif_sem_leak.py  # Stage 2: regime-stratified quantile models
│   └── solar_forecast_clean.py     # End-to-end inference pipeline
├── artigo/
│   ├── manuscript_elsevier.tex     # LaTeX manuscript (Overleaf-ready)
│   ├── references.bib              # BibTeX references
│   ├── cover_letter.tex            # Submission cover letter
│   ├── gerar_figuras_artigo.py     # Reproduces all 5 manuscript figures
│   └── figs/                       # Generated figures (PDF + PNG)
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Clone and install dependencies

```bash
git clone https://github.com/brunoserv/projeto-solar.git
cd pv-forecast-amazon
pip install -r requirements.txt
```

### 2. Data

Meteorological data are fetched automatically from the
[Open-Meteo API](https://open-meteo.com) (free, no registration required).
The PV generation records are included in `dados/OpenMeteo_wh.csv`.

### 3. Run the pipeline

```bash
# Feature selection (VIF)
python modelos/feature_selection.py

# Train Stage 1 — Hybrid model
python modelos/hibrido_mlp_xgb_robusto.py

# Train Stage 2 — Regime-stratified quantile regression
python modelos/analisar_regimes_pos_vif_sem_leak.py

# Reproduce manuscript figures
python artigo/gerar_figuras_artigo.py
```

---

## Key Results

| Metric | Value |
|--------|-------|
| Hybrid MAE (test set) | 729 Wh |
| Hybrid R² (test set) | 0.77 |
| MAE gain over persistence | 27.4% |
| PICP — global quantile (pre-stratification) | 73.7% |
| PICP — regime-stratified (pre-calibration) | 74.7% |
| PICP — calibrated (λ = 1.169) | **79.3%** |
| PINAW — global quantile | 0.297 |
| PINAW — regime-stratified (pre-calibration) | 0.261 |
| PINAW — calibrated | 0.306 |

Nominal coverage target: **80%**

---

## System Specifications

| Parameter | Value |
|-----------|-------|
| Location | Tucuruí, Pará, Brazil (3°46'59.7"S, 49°39'57.9"W) |
| Capacity | 10.08 kWp |
| Modules | 32 × Jinko Solar 315 Wp |
| Inverter | Fronius Primo 8.2-1 |
| Climate | Equatorial humid (Köppen Am) |
| Data period | Jan 2018 – Dec 2023 |
| Hourly records | 28,326 |
| Predictors (post-VIF) | 6 (solar radiation, surface pressure, dew-point, wind gust, wind speed, min. temperature) |

---

## Citation

If you use this code or dataset, please cite:

```bibtex
@article{Oliveira2025pvforecast,
  author  = {Oliveira, Bruno Gonçalves de},
  title   = {Probabilistic Interval Forecasting of Photovoltaic Generation
             via Irradiance-Regime-Stratified Quantile Regression in the
             Amazonian Tropical Climate},
  journal = {Applied Energy},
  year    = {2025},
  note    = {Under review}
}
```

---

## Data Availability

Meteorological data are freely available via the
[Open-Meteo API](https://open-meteo.com)
(Zippenfenig, 2023, doi:[10.5281/zenodo.7970649](https://doi.org/10.5281/zenodo.7970649)).
PV generation data and all model code are available in this repository.
The archived version of this repository will be deposited on Zenodo upon
acceptance (DOI to be updated).

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Contact

**Bruno Gonçalves de Oliveira**
Graduate Program in Applied Computing (PPGCA), UFPA
brunoserv@hotmail.com
