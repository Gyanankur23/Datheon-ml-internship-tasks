# Task 3 — Customer Churn Classifier (Random Forest & XGBoost)

Binary churn prediction on the IBM Telco Customer Churn dataset with class
imbalance handling.

## Pipeline

1. Load `data/Telco-Customer-Churn.csv`
2. `TotalCharges` → numeric (`coerce` + median fill); drop `customerID`;
   encode `Churn` Yes/No → 1/0
3. `OneHotEncoder` for 15 categorical features + `StandardScaler` for numeric
   via `ColumnTransformer` → 45 features
4. 75/25 stratified split → `SMOTE` on the training fold (rebalances the
   ~1400/3880 class split to 3880/3880)
5. `RandomForestClassifier` (300 trees, `class_weight="balanced"`) and
   `XGBClassifier` (300 rounds, lr=0.05), 5-fold stratified CV ROC-AUC
6. ROC curves, confusion matrices, top-10 feature importances

## Results

| Model | CV ROC-AUC | Test ROC-AUC | Test Accuracy |
|---|---|---|---|
| Random Forest | 0.922 | **0.836** | 0.772 |
| XGBoost | 0.936 | 0.832 | 0.781 |

Both exceed the 0.80 ROC-AUC target. Top churn drivers: `tenure`,
`Contract` type, `MonthlyCharges`, `TotalCharges`, `OnlineSecurity`.

## Charts (`charts/`)

- `roc_curves.png`
- `confusion_matrices.png`
- `feature_importances.png`
- `top10_feature_importances.csv`

## Run

```bash
python main.py
```
