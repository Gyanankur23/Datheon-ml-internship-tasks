"""
Task 1 - Multi-Class Benchmark Classification Pipeline (Iris)
=============================================================
End-to-end classification pipeline:
  - Load Iris dataset
  - Exploratory pairplot
  - StandardScaler normalization
  - 80/20 train/test split
  - Logistic Regression + Decision Tree
  - Accuracy / Precision / Recall / F1 benchmark
  - Confusion matrix heatmap + decision boundary plot
"""

import os
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sns.set_theme(style="whitegrid")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHART_DIR = os.path.join(BASE_DIR, "charts")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)

IRIS_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
IRIS_CSV = os.path.join(DATA_DIR, "iris.csv")

# ---------------------------------------------------------------- 1. Load data
if not os.path.exists(IRIS_CSV):
    urllib.request.urlretrieve(IRIS_URL, IRIS_CSV)

df = pd.read_csv(IRIS_CSV)
print(f"Dataset shape: {df.shape}")
print(df.head())
print("\nClass distribution:\n", df["species"].value_counts())

feature_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
X = df[feature_cols].values
y = df["species"].values

# ------------------------------------------------- 2. Exploratory pairplot
pairplot = sns.pairplot(df, hue="species", corner=True)
pairplot.fig.suptitle("Iris Pairplot by Species", y=1.02)
pairplot.savefig(os.path.join(CHART_DIR, "pairplot.png"), dpi=150, bbox_inches="tight")
plt.close()

# --------------------------------------- 3. Scaling + 80/20 train/test split
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ------------------------------------------------ 4. Train the two models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results[name] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted"),
        "recall": recall_score(y_test, y_pred, average="weighted"),
        "f1": f1_score(y_test, y_pred, average="weighted"),
        "y_pred": y_pred,
        "model": model,
    }

    print(f"\n===== {name} =====")
    print(classification_report(y_test, y_pred))

# --------------------------------------- 5. Benchmark comparison table
summary = pd.DataFrame(
    {
        name: {
            "Accuracy": r["accuracy"],
            "Precision": r["precision"],
            "Recall": r["recall"],
            "F1-Score": r["f1"],
        }
        for name, r in results.items()
    }
).T
print("\n===== Benchmark Summary =====")
print(summary.round(4))
summary.round(4).to_csv(os.path.join(CHART_DIR, "benchmark_summary.csv"))

# -------------------------------------------------- 6. Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (name, r) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, r["y_pred"])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=np.unique(y),
        yticklabels=np.unique(y),
        ax=ax,
    )
    ax.set_title(f"{name}\nAccuracy = {r['accuracy']:.3f}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
fig.suptitle("Confusion Matrices", fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(CHART_DIR, "confusion_matrices.png"), dpi=150)
plt.close(fig)

# --------------------------------------- 7. Decision boundary (petal features)
# encode string labels as ints for contourf
species_codes = {s: i for i, s in enumerate(sorted(df["species"].unique()))}
code_names = {i: s for s, i in species_codes.items()}
y_train_c = np.array([species_codes[s] for s in y_train])
y_test_c = np.array([species_codes[s] for s in y_test])

X_2d = X_scaled[:, 2:4]  # petal_length, petal_width
X_train_2d, X_test_2d = X_train[:, 2:4], X_test[:, 2:4]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (name, r) in zip(axes, results.items()):
    # refit on 2 features for a clean boundary plot
    clf = models[name].__class__(**models[name].get_params())
    clf.fit(X_train_2d, y_train_c)

    xx, yy = np.meshgrid(
        np.linspace(X_2d[:, 0].min() - 0.5, X_2d[:, 0].max() + 0.5, 300),
        np.linspace(X_2d[:, 1].min() - 0.5, X_2d[:, 1].max() + 0.5, 300),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    preds = clf.predict(grid).reshape(xx.shape).astype(float)

    ax.contourf(xx, yy, preds, alpha=0.3, cmap="viridis", levels=3)
    scatter = ax.scatter(
        X_test_2d[:, 0], X_test_2d[:, 1], c=y_test_c, cmap="viridis",
        edgecolors="k", vmin=0, vmax=2,
    )
    ax.set_title(f"{name} - Decision Boundary (petal features)")
    ax.set_xlabel("petal_length (scaled)")
    ax.set_ylabel("petal_width (scaled)")
    ax.legend(
        handles=[
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=cmap_color,
                       markersize=8, label=code_names[i])
            for i, cmap_color in zip(range(3), sns.color_palette("viridis", 3))
        ],
        title="Species",
    )
fig.tight_layout()
fig.savefig(os.path.join(CHART_DIR, "decision_boundaries.png"), dpi=150)
plt.close(fig)

print("\nCharts saved to:", CHART_DIR)
