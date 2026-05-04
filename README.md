# AQI Predictor

A leakage-aware machine learning project for predicting Indian air quality categories from city-day pollutant measurements.

## Team Members

- Aarya Umesh Bhutkar - 1237397982
- Nishant Jaywant Hire - 1237584610
- Prathamesh Rajesh Panchal - 1237264667
- Vardhan Rohit Patil - 1237213590

## Problem Statement

Air pollution varies across cities, seasons, and pollutant sources. This project predicts `AQI_Bucket`, the categorical air quality class, from measured pollutant concentrations in Indian cities. The task is a supervised multi-class classification problem with six classes: `Good`, `Satisfactory`, `Moderate`, `Poor`, `Very Poor`, and `Severe`.

The final model must be useful without directly using numeric `AQI`, because `AQI_Bucket` is derived from `AQI`. Including `AQI` in the feature matrix produces a misleading perfect score and is treated as target leakage.

## Dataset Description

The project uses the Air Quality Data in India city-day dataset for 2015-2020. The uploaded dataset file is `data/city_day.csv`.

Main columns:

- Identifiers: `City`, `Date`
- Pollutants: `PM2.5`, `PM10`, `NO`, `NO2`, `NOx`, `NH3`, `CO`, `SO2`, `O3`, `Benzene`, `Toluene`, `Xylene`
- Label-related columns: `AQI`, `AQI_Bucket`

Dataset snapshot from the uploaded file:

- Rows: 29,531
- Columns: 16
- Cities: 26
- Date range: 2015-01-01 to 2020-07-01
- Target: `AQI_Bucket`

## Objective

The objective is to build and evaluate a safe AQI bucket classifier that:

1. Predicts `AQI_Bucket` from pollutant and context features.
2. Excludes numeric `AQI` from all valid model inputs.
3. Optimizes macro-F1 instead of only raw accuracy because the target classes are imbalanced.
4. Compares random, time-aware, and city-holdout validation setups.
5. Saves results, plots, and a trained final model for final reporting.

## Methodology

The project evolved from a Checkpoint 1 baseline into a Checkpoint 2 leakage-aware and class-balanced system.

Checkpoint 1 used a simpler pipeline with global interpolation, pollutant-only features, and baseline models such as Random Forest, Gradient Boosting, AdaBoost, and Gaussian Naive Bayes. The best Checkpoint 1 baseline was Random Forest with 82.50% accuracy and approximately 0.795 macro-F1.

Checkpoint 2 improved the pipeline by adding:

- City-wise interpolation
- Median fallback for remaining numeric missing values
- Expanded pollutant feature set
- City, Year, Month, and Season features
- Explicit leakage audit
- Removal of numeric AQI from safe model features
- SMOTENC class balancing on the training split only
- Confusion matrix and per-class recall analysis
- Macro-F1 as the primary model-selection metric

## Preprocessing Steps

The final preprocessing pipeline is implemented in `src/preprocessing.py`:

1. Load `city_day.csv`.
2. Parse `Date` into datetime format.
3. Sort rows by `City` and `Date`.
4. Apply city-wise interpolation for numeric columns.
5. Apply median fallback for remaining numeric missing values.
6. Fill missing `AQI_Bucket` labels from numeric `AQI` when needed.
7. Drop rows with invalid or missing target labels.
8. Add time features.

Important: `AQI` is used only for label handling or audit purposes. It is never selected as an input feature for valid models.

## Feature Engineering

The final safe feature set includes:

- Pollutants: `PM2.5`, `PM10`, `NO`, `NO2`, `NOx`, `NH3`, `CO`, `SO2`, `O3`, `Benzene`, `Toluene`, `Xylene`
- Spatial context: `City`
- Time context: `Year`, `Month`, `Season`

Ablation studies compare:

- Pollutant-only features
- Pollutants plus City
- Pollutants plus Time
- Pollutants plus City plus Time
- With and without BTX features (`Benzene`, `Toluene`, `Xylene`)
- With and without SMOTENC
- With and without `class_weight`

## Models Tested

The training script compares the following safe models by default or through the optional boosting flag:

- Random Forest
- Tuned Random Forest using `RandomizedSearchCV`
- ExtraTrees
- SMOTENC + Random Forest
- Gradient Boosting (optional: `--include-boosting`)
- HistGradientBoosting (optional: `--include-boosting`)

The main metric is macro-F1. Accuracy and weighted-F1 are reported as secondary metrics.

## Leakage Audit

Numeric `AQI` is not a valid model input because `AQI_Bucket` is directly derived from `AQI`. Checkpoint 2 showed that adding numeric `AQI` to the feature matrix produced:

- Accuracy: 100%
- Macro-F1: 1.00

This result is invalid because it is target leakage, not true predictive performance. Therefore, all valid experiments exclude `AQI` from `X`. The safe feature selector in `src/features.py` raises an error if `AQI` appears in the model feature list.

## Best Model from Checkpoint 2

The best safe Checkpoint 2 model is currently:

**SMOTENC + Random Forest**

Checkpoint 2 performance:

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| SMOTENC + Random Forest | 82.26% | 0.803 | 0.823 |

Per-class performance from Checkpoint 2:

| Class | Recall | F1 | Support |
|---|---:|---:|---:|
| Good | 0.821 | 0.772 | 313 |
| Satisfactory | 0.849 | 0.855 | 2024 |
| Moderate | 0.835 | 0.836 | 2037 |
| Poor | 0.728 | 0.724 | 672 |
| Very Poor | 0.774 | 0.797 | 563 |
| Severe | 0.869 | 0.837 | 298 |

## Results Generated by This Repository

After running the final training script, generated outputs are saved in `results/`:

- `metrics_summary.csv`
- `validation_summary.csv`
- `ablation_summary.csv`
- `classification_report.csv`
- `confusion_matrix.png`
- `macro_f1_comparison.png`
- `accuracy_comparison.png`
- `per_class_recall.png`
- `feature_importance.png`
- `ablation_results_chart.png`

Run the project to regenerate the final local results:

```bash
python -m src.train --data-path data/city_day.csv
```

For a faster smoke test:

```bash
python -m src.train --data-path data/city_day.csv --quick
```

To include boosted models in the comparison, add:

```bash
python -m src.train --data-path data/city_day.csv --include-boosting
```

## Key Findings

- The Checkpoint 1 Random Forest baseline was strong, but class imbalance remained a concern.
- Checkpoint 2 improved the system with city-wise preprocessing, richer features, leakage controls, and class balancing.
- Macro-F1 is more informative than raw accuracy because AQI classes are imbalanced.
- SMOTENC improves rare-class recall, especially for `Good` and `Severe`, while keeping accuracy above 82%.
- Most remaining errors occur between adjacent AQI categories such as `Satisfactory` vs. `Moderate` and `Poor` vs. `Very Poor`.

## Error Analysis

The model primarily confuses neighboring AQI categories. This is expected because adjacent buckets can have very similar pollutant profiles near AQI boundary values. For example, days near the boundary between `Satisfactory` and `Moderate` may have pollutant values that look very similar even if the final AQI bucket changes.

After SMOTENC balancing, extreme classes such as `Good` and `Severe` improve compared with the original baseline. Remaining improvements should focus on boundary-sensitive features, time-aware validation, city generalization, and careful tuning.

## How to Run the Project

1. Clone or download this repository.
2. Create and activate a virtual environment.
3. Install dependencies.
4. Place `city_day.csv` in the `data/` folder.
5. Run the training script or notebook.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.train --data-path data/city_day.csv
```

On Windows PowerShell:

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.train --data-path data/city_day.csv
```

## Repository Structure

```text
AQI-Predictor/
|
|-- README.md
|-- requirements.txt
|-- .gitignore
|
|-- data/
|   |-- README.md
|   `-- city_day.csv
|
|-- notebooks/
|   `-- AQI_Predictor_Final.ipynb
|
|-- src/
|   |-- __init__.py
|   |-- preprocessing.py
|   |-- features.py
|   |-- train.py
|   |-- evaluate.py
|   `-- utils.py
|
|-- models/
|   `-- README.md
|
|-- results/
|   |-- metrics_summary.csv
|   |-- ablation_summary.csv
|   |-- classification_report.csv
|   |-- confusion_matrix.png
|   |-- macro_f1_comparison.png
|   |-- accuracy_comparison.png
|   |-- per_class_recall.png
|   `-- feature_importance.png
|
`-- report_assets/
    `-- figures_for_report/
```

## Final Report Note

The final report should cite the public GitHub repository link and include the leakage audit. The report should clearly distinguish valid safe-model results from invalid experiments that include numeric `AQI`.

## Future Work

- Tune models further using macro-F1 and per-class recall.
- Add stricter time-based validation to better simulate forecasting.
- Expand city-holdout testing to evaluate geographic generalization.
- Investigate boundary-sensitive features for adjacent AQI categories.
- Compare calibrated boosted models if they improve safe macro-F1.
- Consider external meteorological features such as temperature, humidity, wind speed, and rainfall if available.
