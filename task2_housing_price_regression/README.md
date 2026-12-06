# Task 2 — Housing Price Prediction (OLS / Ridge / Lasso)

Continuous regression on the California Housing dataset (`median_house_value`).

## Pipeline

1. Load `data/housing.csv`
2. Impute `total_bedrooms` nulls (median strategy inside pipeline)
3. Feature engineering: `rooms_per_household`, `bedrooms_per_room`,
   `population_per_household`, `log_population`
4. Correlation heatmap
5. `OneHotEncoder` for `ocean_proximity` + `StandardScaler` for numeric
   features via `ColumnTransformer` + `Pipeline`
6. `LinearRegression` (OLS), `Ridge` (L2), `Lasso` (L1) — alpha tuned with
   `GridSearchCV` (13 alphas, 5-fold CV, RMSE scoring)
7. RMSE / MAE / R² comparison + predicted-vs-actual + residual analysis

## Results

| Model | RMSE | MAE | R² |
|---|---|---|---|
| OLS | 69,043 | 49,645 | 0.636 |
| Ridge | 69,050 | 49,652 | 0.636 |
| Lasso | 69,046 | 49,648 | 0.636 |

All three models land around R² ≈ 0.64 on this split; OLS edges out the
regularized variants once `ocean_proximity` is one-hot encoded.

## Charts (`charts/`)

- `correlation_heatmap.png`
- `predicted_vs_actual.png` — all three models
- `residual_analysis.png` — best model residuals vs predicted + distribution
- `regression_summary.csv`

## Run

```bash
python main.py
```
