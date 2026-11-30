"""
Task 3 - Predictive Customer Churn Classifier (Random Forest & XGBoost)
==========================================================================
Solve class imbalance and optimize ROC-AUC:
  - Telco Customer Churn dataset
  - TotalCharges -> numeric, null handling
  - OneHotEncoder for categoricals (via ColumnTransformer)
  - SMOTE balancing on the training fold
  - RandomForestClassifier + XGBClassifier
  - ROC-AUC curves, confusion matrix, top-10 feature importances
"""

import os
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    auc,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

sns.set_theme(style="whitegrid")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHART_DIR = os.path.join(BASE_DIR, "charts")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)

CHURN_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
CHURN_CSV = os.path.join(DATA_DIR, "Telco-Customer-Churn.csv")

# ---------------------------------------------------------------- 1. Load data
if not os.path.exists(CHURN_CSV):
    urllib.request.urlretrieve(CHURN_URL, CHURN_CSV)

df = pd.read_csv(CHURN_CSV)
print(f"Dataset shape: {df.shape}")
print(df.head())
print("\nClass distribution:\n", df["Churn"].value_counts())

# ------------------------------------------- 2. Cleaning + feature prep
df = df.copy()
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

df = df.drop(columns=["customerID"])
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
numeric_cols.remove("Churn")
print(f"\nCategorical: {len(categorical_cols)} | Numeric: {len(numeric_cols)}")

X = df.drop(columns=["Churn"])
y = df["Churn"]

preprocessor = ColumnTransformer(
    [
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_cols,
        ),
        ("num", StandardScaler(), numeric_cols),
    ]
)

feature_names = (
    preprocessor.fit(X)
    .named_transformers_["cat"]
    .get_feature_names_out(categorical_cols).tolist()
    + numeric_cols
)
X_processed = preprocessor.transform(X)
print(f"Processed feature matrix: {X_processed.shape}")

# ------------------------------------------------- 3. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y, test_size=0.25, random_state=42, stratify=y
)

# ------------------------------------------- 4. SMOTE on training data
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
print(f"\nAfter SMOTE - train: {X_train_sm.shape[0]}, "
      f"class counts: {np.bincount(y_train_sm)}")

# ------------------------------------------------- 5. Models + CV scoring
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=12, class_weight="balanced",
        random_state=42, n_jobs=-1,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        eval_metric="logloss", random_state=42, n_jobs=-1,
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}
for name, model in models.items():
    # CV ROC-AUC on SMOTE-balanced train set
    cv_scores = cross_val_predict(
        model, X_train_sm, y_train_sm, cv=cv, method="predict_proba"
    )[:, 1]
    cv_auc = roc_auc_score(y_train_sm, cv_scores)

    model.fit(X_train_sm, y_train_sm)
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    test_auc = roc_auc_score(y_test, y_prob)
    acc = (y_pred == y_test).mean()

    results[name] = {
        "model": model,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "cv_auc": cv_auc,
        "test_auc": test_auc,
        "accuracy": acc,
    }

    print(f"\n===== {name} =====")
    print(f"CV ROC-AUC (train): {cv_auc:.4f} | Test ROC-AUC: {test_auc:.4f} | "
          f"Test Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["No", "Yes"]))

# ------------------------------------------------- 6. ROC curves
plt.figure(figsize=(8, 6))
for name, r in results.items():
    fpr, tpr, _ = roc_curve(y_test, r["y_prob"])
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {r['test_auc']:.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Customer Churn")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "roc_curves.png"), dpi=150)
plt.close()

# ------------------------------------------------- 7. Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (name, r) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, r["y_pred"])
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["No", "Yes"], yticklabels=["No", "Yes"], ax=ax,
    )
    ax.set_title(f"{name} (AUC={r['test_auc']:.3f})")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
fig.suptitle("Confusion Matrices", fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(CHART_DIR, "confusion_matrices.png"), dpi=150)
plt.close(fig)

# ------------------------------------------- 8. Top-10 feature importances
best_name = max(results, key=lambda k: results[k]["test_auc"])
importances = results[best_name]["model"].feature_importances_
feat_imp = (
    pd.DataFrame({"feature": feature_names, "importance": importances})
    .sort_values("importance", ascending=False)
    .head(10)
)

plt.figure(figsize=(10, 6))
sns.barplot(data=feat_imp, x="importance", y="feature", palette="viridis")
plt.title(f"Top 10 Feature Importances - {best_name}")
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "feature_importances.png"), dpi=150)
plt.close()

feat_imp.to_csv(os.path.join(CHART_DIR, "top10_feature_importances.csv"), index=False)
print(f"\nBest model by test ROC-AUC: {best_name} "
      f"(AUC={results[best_name]['test_auc']:.4f})")
print("Charts saved to:", CHART_DIR)
