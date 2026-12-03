# Task 1 — Multi-Class Benchmark Classification (Iris)

End-to-end classification pipeline on the Iris dataset.

## Pipeline

1. Load `data/iris.csv` (seaborn-data mirror)
2. Exploratory pairplot by species
3. `StandardScaler` normalization
4. 80/20 stratified train/test split
5. `LogisticRegression` + `DecisionTreeClassifier`
6. Accuracy / precision / recall / F1 benchmark
7. Confusion matrix heatmaps + 2-D decision boundary plots (petal features)

## Results

Both models: **Accuracy = Precision = Recall = F1 = 0.933** on the 30-sample test set.

## Charts (`charts/`)

- `pairplot.png` — feature distributions per species
- `confusion_matrices.png` — per-model heatmaps
- `decision_boundaries.png` — petal feature decision regions
- `benchmark_summary.csv` — metric table

## Run

```bash
python main.py
```
