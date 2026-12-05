# Datheon ML Internship — Task Pack

Machine Learning & Data Science internship tasks: supervised predictive modeling,
preprocessing, and classification/regression benchmarking.

## Tasks

| Folder | Task | Dataset | Models | Key Metric |
|---|---|---|---|---|
| `task1_iris_multiclass_classification/` | Task 1 — Multi-class benchmark classification | Iris | Logistic Regression, Decision Tree | Acc / P / R / F1 = 0.933 |
| `task2_housing_price_regression/` | Task 2 — Housing price regression | California Housing | OLS, Ridge (L2), Lasso (L1) + GridSearchCV | R² ≈ 0.63, RMSE ≈ 69.8k |
| `task3_telco_customer_churn/` | Task 3 — Customer churn prediction | IBM Telco Churn | Random Forest, XGBoost + SMOTE | Test ROC-AUC ≈ 0.836 |
| `task4_sentiment_reviews_nlp/` | Task 4 — Sentiment classification | NLTK movie_reviews | Multinomial NB, Logistic Regression + TF-IDF | Accuracy ≈ 0.828 |

## Layout

Each task folder contains:

- `main.py` — full pipeline (load → preprocess → train → evaluate → charts)
- `data/` — downloaded dataset
- `charts/` — generated evaluation charts (confusion matrices, ROC curves,
  residual plots, feature importances) and metric summary CSVs

## Setup

```bash
pip install pandas scikit-learn seaborn matplotlib imbalanced-learn xgboost nltk
python -c "import nltk; nltk.download('movie_reviews')"
```

Run any task:

```bash
python task1_iris_multiclass_classification/main.py
```
