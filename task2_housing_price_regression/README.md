# Task 2 — Housing Price Prediction (OLS / Ridge / Lasso)

[![Difficulty](https://img.shields.io/badge/difficulty-beginner-green)](#)
[![Dataset](https://img.shields.io/badge/dataset-California%20Housing%20(20,640)-blue)](#)
[![R²](https://img.shields.io/badge/R%C2%B2-0.636-success)](#)

Continuous regression on median house values: feature engineering, missing
value imputation, categorical encoding, and a three-way model comparison
tuned with `GridSearchCV` — plus residual error analysis.

## Pipeline

1. Load `data/housing.csv` (20,640 districts)
2. Engineered features: `rooms_per_household`, `bedrooms_per_room`,
   `population_per_household`, `log_population`
3. `total_bedrooms` nulls (207 rows) imputed with the median inside the
   pipeline — never before the split
4. Correlation heatmap for multicollinearity check
5. `OneHotEncoder` for `ocean_proximity` + `StandardScaler` for numerics
   via `ColumnTransformer`
6. `LinearRegression` (OLS), `Ridge` (L2), `Lasso` (L1) — alpha tuned with
   `GridSearchCV` over 13 values (`logspace(-3, 3)`), 5-fold CV, RMSE scoring
7. RMSE / MAE / R² benchmark + predicted-vs-actual + residual analysis

## Results

| Model | RMSE | MAE | R² |
|-------|------|-----|-----|
| OLS (Linear Regression) | 69,043 | 49,645 | 0.636 |
| Ridge (L2), α=1.0 | 69,050 | 49,652 | 0.636 |
| Lasso (L1), α=3.16 | 69,046 | 49,648 | 0.636 |

All three land at R² ≈ 0.64 on this split — once `ocean_proximity` is encoded,
the linear models are nearly equivalent and regularization adds little.
Adding the categorical feature moved R² from 0.628 → 0.636.

## Charts

### Correlation heatmap

![Correlation heatmap](charts/correlation_heatmap.png)

### Predicted vs actual — all three models

![Predicted vs actual](charts/predicted_vs_actual.png)

### Residual analysis (best model)

![Residual analysis](charts/residual_analysis.png)

### Metric summary (CSV)

`charts/regression_summary.csv`

## Key learning

"Boring" preprocessing is where the points are. The residual plot — not the
R² alone — tells you whether a model is honest or just memorizing the mean.

## Run

```bash
pip install -r ../../requirements.txt
python main.py
```

Output is written to `charts/` alongside `data/housing.csv`.
