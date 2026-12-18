# EcoFire XGBoost — Wildfire Ignition Risk Engine

Machine learning pipeline for binary wildfire ignition risk prediction in **Torres Vedras, Portugal**, combining official **ICNF** historical wildfire records, **Open-Meteo** historical meteorological telemetry, terrain topography, and **10m Sentinel-2 NDVI** vegetation indices extracted via **Google Earth Engine**.

---

## Architecture & Data Pipeline

```text
ICNF Wildfire Logs (2001–2022)
   │  └─ scripts/clean_icnf_2017_2022.py         (remove false alarms & missing coordinates)
   ▼
Paired Negative Sampling (Open-Meteo Archive API)
   │  └─ scripts/build_torres_vedras_dataset.py  (same coordinates/topography, verified non-fire dates)
   ▼
Sentinel-2 Surface Reflectance NDVI (Google Earth Engine)
   │  └─ scripts/extract_sentinel2_ndvi.py       (COPERNICUS/S2_SR_HARMONIZED, (B8-B4)/(B8+B4), <30% cloud)
   ▼
Anti-Leakage Filtering & Stratified XGBoost Training
   │  └─ scripts/train_model.py                  (5-fold Stratified CV + hold-out evaluation + JSON export)
   ▼
Error Auditing & CLI Scoring
   ├─ scripts/evaluate_errors.py                 (False Negative / False Positive analysis -> reports/error_analysis.csv)
   └─ scripts/predict.py                         (single-point CLI risk & alert tier inference)
```

---

## Dataset & Features

- **Region of Interest:** Torres Vedras municipality, Lisbon District, Portugal.
- **Processed Master Dataset:** `dados_processados/DATASET_MASTER_XGBOOST.csv`
- **Anti-Leakage Safeguard:** `67` incomplete records with missing `Temp_Celsius` / `Vento_Velocidade` occurred exclusively in positive ICNF logs (`Risco = 1`) and were dropped prior to training to prevent missingness leakage.
- **Clean Samples:** `962` complete records — `499` wildfire ignitions (`51.9%`) and `463` non-fire controls (`48.1%`).

| Feature | Unit / Range | Source | Description |
|---|---|---|---|
| `NDVI` | `[-1.0, 1.0]` | Sentinel-2 (`B8`, `B4`) via GEE | Most recent cloud-filtered (`<30%`) vegetation dryness index within 30 days prior to the event at 10m resolution |
| `Elevacao` | meters | ICNF | Mean terrain altitude at ignition coordinates |
| `Inclinacao` | degrees | ICNF | Mean terrain slope at ignition coordinates |
| `Temp_Celsius` | °C | ICNF / Open-Meteo | Ambient temperature |
| `Vento_Velocidade` | km/h | ICNF / Open-Meteo | Wind speed |

---

## Evaluation Results

All metrics below are generated reproducibly by `python scripts/train_model.py` and persisted in [`reports/metrics.json`](reports/metrics.json).

### 5-Fold Stratified Cross-Validation (`n = 962`)

| Metric | Mean ± Std |
|---|---|
| **ROC-AUC** | **0.8764 ± 0.0265** |
| **PR-AUC** | **0.9018 ± 0.0172** |
| **F1-Score** | **0.8034 ± 0.0283** |
| **Accuracy** | **0.8015 ± 0.0291** |
| **Precision** | **0.8265 ± 0.0315** |
| **Recall** | **0.7816 ± 0.0275** |

### Stratified Hold-Out Test Set (`20%`, `n = 193`)

- **ROC-AUC:** `0.8862` | **PR-AUC:** `0.9123` | **Brier Score:** `0.1357`

| Decision Threshold | Accuracy | Precision | Recall | F1-Score | TN / FP / FN / TP | Operational Focus |
|---|---|---|---|---|---|---|
| `0.50` (Balanced) | 80.8% | 83.9% | 78.0% | 0.8083 | `78 / 15 / 22 / 78` | Balanced precision & recall |
| **`0.35` (Safety-Oriented)** | **78.8%** | **75.7%** | **87.0%** | **0.8093** | **`65 / 28 / 13 / 87`** | **Reduces missed wildfires (FN) by 41%** |

### Feature Importance (XGBoost Gain)

| Rank | Feature | Gain Share |
|---|---|---|
| 1 | `Vento_Velocidade` | `41.3%` |
| 2 | `Temp_Celsius` | `21.6%` |
| 3 | `Elevacao` | `13.5%` |
| 4 | `NDVI` | `12.7%` |
| 5 | `Inclinacao` | `10.9%` |

---

## Quickstart

### 1. Install Dependencies

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Train & Evaluate the Model

```bash
python scripts/train_model.py
python scripts/evaluate_errors.py
```

This trains the XGBoost classifier, runs 5-fold Stratified CV + hold-out evaluation, exports the portable native model to `modelos/ecofire_xgb.json`, and generates `reports/metrics.json` and `reports/error_analysis.csv`.

### 3. Run Single-Point Risk Inference (CLI)

```bash
python scripts/predict.py --ndvi 0.25 --elevation 120 --slope 14 --temp 34 --wind 18
```

Example output:
```text
Wildfire Risk Probability : 74.3%
Alert Tier                : HIGH
```

*(Optional)* To re-run Sentinel-2 NDVI extraction from scratch, authenticate with Google Earth Engine and set `GEE_PROJECT_ID`:
```bash
export GEE_PROJECT_ID=your-gee-project-id
python scripts/extract_sentinel2_ndvi.py
```

---

## Repository Structure

```text
EcoFireXGBoost/
├── dados/                               # Raw ICNF telemetry & Torres Vedras paired dataset
├── dados_processados/
│   ├── DATASET_MASTER_XGBOOST.csv       # Sentinel-2 NDVI + terrain + weather master table
│   └── icnf_2017_2022_limpo.csv         # Cleaned ICNF 2017–2022 national logs
├── modelos/
│   └── ecofire_xgb.json                 # Trained portable XGBoost JSON model
├── reports/
│   ├── metrics.json                     # Reproducible CV & hold-out metrics
│   └── error_analysis.csv               # Detailed FN/FP inspection table
├── scripts/
│   ├── clean_icnf_2017_2022.py          # ICNF raw log ingestion & filtering
│   ├── build_torres_vedras_dataset.py   # Open-Meteo paired negative sampling
│   ├── extract_sentinel2_ndvi.py        # Google Earth Engine Sentinel-2 NDVI pipeline
│   ├── train_model.py                   # Anti-leakage cleaning, 5-fold CV, hold-out & export
│   ├── evaluate_errors.py               # False Negative / False Positive breakdown
│   └── predict.py                       # Single-point wildfire risk CLI
├── requirements.txt
└── README.md
```

---

## Engineering Notes & Future Improvements

- **Meteorological Source Harmonization:** Positive samples (`Risco = 1`) use weather values recorded at ignition time in ICNF logs, while negative control samples (`Risco = 0`) use daily max weather from Open-Meteo Archive sampled 180 days prior. Future iterations should query Open-Meteo identically for both classes and add same-season negative sampling to eliminate seasonal/source covariate shift.
- **Temporal Hold-Out Validation:** Preserving ignition timestamps inside `DATASET_MASTER_XGBOOST.csv` will allow strict forward-chaining validation (e.g., training on 2017–2020 and testing on 2021–2022).
- **Additional Telemetry:** Incorporating relative humidity, 7-day cumulative precipitation, and Fire Weather Index (FWI) components.

---

## Author

**Guilherme Puga** — BSc in Computer Engineering · MSc Student in Applied AI & Computing (Lisbon, Portugal)
