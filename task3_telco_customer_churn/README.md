# Task 3 — Customer Churn Classifier (Random Forest & XGBoost)

[![Difficulty](https://img.shields.io/badge/difficulty-intermediate-orange)](#)
[![Dataset](https://img.shields.io/badge/dataset-Telco%20Churn%20(7,043)-blue)](#)
[![ROC--AUC](https://img.shields.io/badge/test%20ROC--AUC-0.836-success)](#)

Binary churn prediction on the IBM Telco Customer Churn dataset under severe
class imbalance (~27% positives) — OneHot encoding, SMOTE balancing, and two
gradient/ensemble learners benchmarked with stratified cross-validation.

## Pipeline

1. Load `data/Telco-Customer-Churn.csv` (7,043 customers)
2. `TotalCharges` → numeric via `pd.to_numeric(errors="coerce")` + median fill;
   drop `customerID`; `Churn` Yes/No → 1/0
3. `ColumnTransformer`: `OneHotEncoder` on 15 categoricals +
   `StandardScaler` on numerics → **45 features**
4. 75/25 stratified split → `SMOTE` on the **training fold only**
   (rebalances ~1,400/3,880 → 3,880/3,880)
5. `RandomForestClassifier` (300 trees, `class_weight="balanced"`) and
   `XGBClassifier` (300 rounds, lr=0.05), 5-fold stratified CV ROC-AUC
6. ROC curves, confusion matrices, top-10 feature importances

## Results

| Model | CV ROC-AUC (train) | Test ROC-AUC | Test Accuracy |
|-------|--------------------|--------------|---------------|
| Random Forest | 0.922 | **0.836** | 0.772 |
| XGBoost | 0.936 | 0.832 | 0.781 |

Both models clear the **0.80 ROC-AUC target**. Top churn drivers:
`tenure`, `Contract` type, `MonthlyCharges`, `TotalCharges`, `OnlineSecurity`.

## Charts

### ROC curves

![ROC curves](charts/roc_curves.png)

### Confusion matrices

![Confusion matrices](charts/confusion_matrices.png)

### Top-10 feature importances

![Feature importances](charts/feature_importances.png)

### Feature importance table (CSV)

`charts/top10_feature_importances.csv`

## Key learning

Check class distribution first — always. A model that always predicts
"no churn" posts a decent accuracy while being useless. SMOTE belongs on the
train fold only; applying it before the split leaks synthetic samples into
evaluation.

## Run

```bash
pip install -r ../../requirements.txt
python main.py
```

Output is written to `charts/` alongside `data/Telco-Customer-Churn.csv`.
