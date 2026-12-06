"""
Task 2 - Real Estate Housing Price Prediction (Ridge & Lasso Regression)
==========================================================================
Continuous regression modeling with:
  - California Housing dataset (median_house_value target)
  - Null imputation + correlation heatmap
  - Feature engineering (rooms/bedrooms per household, log population)
  - Standardization
  - OLS vs Ridge (L2) vs Lasso (L1) tuned via GridSearchCV
  - RMSE / MAE / R^2 comparison
  - Predicted-vs-actual and residual analysis plots
"""

import os
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sns.set_theme(style="whitegrid")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHART_DIR = os.path.join(BASE_DIR, "charts")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)

HOUSING_URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
HOUSING_CSV = os.path.join(DATA_DIR, "housing.csv")

# ---------------------------------------------------------------- 1. Load data
if not os.path.exists(HOUSING_CSV):
    urllib.request.urlretrieve(HOUSING_URL, HOUSING_CSV)

df = pd.read_csv(HOUSING_CSV)
print(f"Dataset shape: {df.shape}")
print(df.head())
print("\nMissing values:\n", df.isna().sum()[df.isna().sum() > 0])

# ------------------------------------------------- 2. Feature engineering
df = df.copy()
df["rooms_per_household"] = df["total_rooms"] / df["households"]
df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
df["population_per_household"] = df["population"] / df["households"]
df["log_population"] = np.log1p(df["population"])

feature_cols = [
    "median_income",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "latitude",
    "longitude",
    "rooms_per_household",
    "bedrooms_per_room",
    "population_per_household",
    "log_population",
]
categorical_cols = ["ocean_proximity"]
X = df[feature_cols + categorical_cols]
y = df["median_house_value"]

# ------------------------------------------------- 3. Correlation heatmap
corr = df[feature_cols + ["median_house_value"]].corr()
plt.figure(figsize=(12, 10))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "correlation_heatmap.png"), dpi=150)
plt.close()

# ------------------------------------------- 4. Split + preprocessing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# numeric features: impute median -> standardize
numeric_pipe = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)
preprocessor = ColumnTransformer(
    [
        ("num", numeric_pipe, feature_cols),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_cols,
        ),
    ]
)

# ------------------------------------------------- 5. Model comparison
alphas = np.logspace(-3, 3, 13)

models = {
    "OLS (Linear Regression)": (
        LinearRegression(),
        {},
    ),
    "Ridge (L2)": (
        Ridge(),
        {"regressor__alpha": alphas},
    ),
    "Lasso (L1)": (
        Lasso(max_iter=5000),
        {"regressor__alpha": alphas},
    ),
}

results = {}
for name, (estimator, param_grid) in models.items():
    pipe = Pipeline(
        [("preprocess", preprocessor), ("regressor", estimator)]
    )
    if param_grid:
        search = GridSearchCV(
            pipe, param_grid, cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1
        )
        search.fit(X_train, y_train)
        best = search.best_estimator_
        best_params = search.best_params_
    else:
        pipe.fit(X_train, y_train)
        best = pipe
        best_params = {}

    y_pred = best.predict(X_test)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    results[name] = {
        "model": best,
        "y_pred": y_pred,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "best_params": best_params,
    }

    print(f"\n===== {name} =====")
    print(f"Best params: {best_params}")
    print(f"RMSE: {rmse:,.0f} | MAE: {mae:,.0f} | R^2: {r2:.4f}")

# --------------------------------------------- 6. Metrics summary table
summary = pd.DataFrame(
    {
        name: {"RMSE": r["rmse"], "MAE": r["mae"], "R^2": r["r2"]}
        for name, r in results.items()
    }
).T
print("\n===== Regression Summary =====")
print(summary.round(2))
summary.round(4).to_csv(os.path.join(CHART_DIR, "regression_summary.csv"))

# ------------------------------------------------ 7. Predicted vs actual
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (name, r) in zip(axes, results.items()):
    ax.scatter(y_test, r["y_pred"], alpha=0.4, s=10)
    lim = [y_test.min(), y_test.max()]
    ax.plot(lim, lim, "r--", lw=1.5)
    ax.set_title(f"{name}\nR²={r['r2']:.3f}, RMSE={r['rmse']:,.0f}")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
fig.suptitle("Predicted vs Actual Median House Value", fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(CHART_DIR, "predicted_vs_actual.png"), dpi=150)
plt.close(fig)

# ----------------------------------------- 8. Residual analysis (best model)
best_name = min(results, key=lambda k: results[k]["rmse"])
best = results[best_name]
residuals = y_test - best["y_pred"]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].scatter(best["y_pred"], residuals, alpha=0.4, s=10)
axes[0].axhline(0, color="r", ls="--")
axes[0].set_title(f"{best_name} - Residuals vs Predicted")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Residual")

sns.histplot(residuals, kde=True, ax=axes[1])
axes[1].set_title(f"{best_name} - Residual Distribution")
axes[1].set_xlabel("Residual")
fig.tight_layout()
fig.savefig(os.path.join(CHART_DIR, "residual_analysis.png"), dpi=150)
plt.close(fig)

print(f"\nBest model: {best_name}")
print("Charts saved to:", CHART_DIR)
