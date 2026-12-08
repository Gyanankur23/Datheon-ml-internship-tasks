# Task 1 — Multi-Class Benchmark Classification (Iris)

[![Difficulty](https://img.shields.io/badge/difficulty-beginner-green)](#)
[![Dataset](https://img.shields.io/badge/dataset-Iris%20(150%20samples)-blue)](#)
[![Accuracy](https://img.shields.io/badge/accuracy-0.933-success)](#)

End-to-end supervised classification pipeline on the Iris dataset —
feature scaling, stratified splitting, two model families benchmarked on
accuracy / precision / recall / F1, with confusion matrices and decision
boundary visualizations.

## Pipeline

1. Load `data/iris.csv` (seaborn-data mirror)
2. Exploratory pairplot by species
3. `StandardScaler` normalization
4. 80/20 stratified train/test split (120 train / 30 test)
5. `LogisticRegression` + `DecisionTreeClassifier`
6. Full `classification_report` + confusion matrix heatmaps
7. 2-D decision boundary plots on petal features

## Results

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | 0.933 | 0.933 | 0.933 | 0.933 |
| Decision Tree | 0.933 | 0.933 | 0.933 | 0.933 |

Both models misclassify only `versicolor` ↔ `virginica` boundary cases —
expected, since those two species overlap on sepal measurements.

## Charts

### Pairplot — species separation

![Iris pairplot](charts/pairplot.png)

### Confusion matrices

![Confusion matrices](charts/confusion_matrices.png)

### Decision boundaries (petal features)

![Decision boundaries](charts/decision_boundaries.png)

### Metric summary (CSV)

`charts/benchmark_summary.csv`

## Key learning

Scaling must happen *after* the train/test split — fitting the scaler on all
data leaks test-set statistics into training. The decision boundary plot is
worth more than any single metric for understanding where a classifier fails.

## Run

```bash
pip install -r ../../requirements.txt
python main.py
```

Output is written to `charts/` alongside `data/iris.csv`.
