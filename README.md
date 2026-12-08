# Datheon ML Internship — Task Pack

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-orange?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![pandas](https://img.shields.io/badge/pandas-2.2-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.2-black?logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-black?logo=vercel)](https://datheon-ml-demo.vercel.app)
[![Tasks](https://img.shields.io/badge/tasks-4%2F4%20complete-success)](#results-at-a-glance)

End-to-end machine learning pipelines built for the **Datheon Machine Learning &
Data Science Internship** task pack: supervised classification, regression with
regularization, imbalanced ensemble learning, and NLP sentiment analysis —
each with reproducible code, evaluation charts, and documented results.

**Live interactive demo:** <https://datheon-ml-demo.vercel.app>
(source in [`site/`](site/))

---

## Results at a glance

| # | Task | Dataset | Models | Headline metric |
|---|------|---------|--------|-----------------|
| 1 | [Multi-class classification](task1_iris_multiclass_classification/) | Iris | Logistic Regression, Decision Tree | **0.933** accuracy / F1 |
| 2 | [Housing price regression](task2_housing_price_regression/) | California Housing | OLS, Ridge (L2), Lasso (L1) + GridSearchCV | **R² = 0.636**, RMSE ≈ $69k |
| 3 | [Customer churn prediction](task3_telco_customer_churn/) | IBM Telco Churn | Random Forest, XGBoost + SMOTE | **ROC-AUC = 0.836** |
| 4 | [Sentiment classification](task4_sentiment_reviews_nlp/) | NLTK movie_reviews | Multinomial NB, Logistic Regression + TF-IDF | **0.828** accuracy |

## Architecture

Every task follows the same pipeline shape:

```
raw CSV  →  clean & encode  →  feature engineering  →  train/val split
        →  model(s) + CV   →  metrics + charts  →  README
```

- **Task 1** — `StandardScaler` → 80/20 stratified split → `LogisticRegression`,
  `DecisionTreeClassifier` → classification report + confusion matrices +
  decision boundary plots.
- **Task 2** — median imputation, ratio/log features, `OneHotEncoder` for
  `ocean_proximity`, `StandardScaler` → `LinearRegression`, `Ridge`, `Lasso`
  tuned via `GridSearchCV` (13 alphas, 5-fold CV, RMSE scoring) → predicted-vs-actual
  and residual analysis.
- **Task 3** — `TotalCharges` coercion, `OneHotEncoder` (45 features), `SMOTE`
  on the train fold only → `RandomForestClassifier` (300 trees) and
  `XGBClassifier` → ROC curves, confusion matrices, top-10 feature importances.
- **Task 4** — regex/HTML cleaning, stopword removal, `TfidfVectorizer`
  (5,000 features, 1–2 grams) → `MultinomialNB`, `LogisticRegression` →
  accuracy benchmarks + `predict_sentiment()` live helper. The trained model
  is exported to JSON and runs in-browser on the demo site.

## Repository layout

```
├── task1_iris_multiclass_classification/
│   ├── main.py          # full pipeline
│   ├── data/            # iris.csv
│   └── charts/          # pairplot, confusion matrices, decision boundaries
├── task2_housing_price_regression/
│   ├── main.py
│   ├── data/            # housing.csv
│   └── charts/          # heatmap, predicted-vs-actual, residuals
├── task3_telco_customer_churn/
│   ├── main.py
│   ├── data/            # Telco-Customer-Churn.csv
│   └── charts/          # ROC curves, confusion matrices, importances
├── task4_sentiment_reviews_nlp/
│   ├── main.py
│   ├── data/            # sentiment_reviews.csv (demo inputs)
│   └── charts/          # confusion matrices, predictions CSV
├── site/                # static demo site (Three.js + live sentiment model)
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt

# Task 4 only — download the NLTK review corpus once
python -c "import nltk; nltk.download('movie_reviews')"
```

Run any task:

```bash
python task1_iris_multiclass_classification/main.py
python task2_housing_price_regression/main.py
python task3_telco_customer_churn/main.py
python task4_sentiment_reviews_nlp/main.py
```

## Tech stack

| Area | Libraries |
|------|-----------|
| Data | pandas, NumPy |
| Modeling | scikit-learn (LogReg, DecisionTree, Linear/Ridge/Lasso, RF, metrics, TF-IDF) |
| Imbalance | imbalanced-learn (SMOTE) |
| Gradient boosting | XGBoost |
| NLP corpus | NLTK `movie_reviews` |
| Visualization | Matplotlib, Seaborn |
| Demo site | Three.js, vanilla JS |

## Notes

- Task 4's provided `sentiment_reviews.csv` has only 10 rows — used for the
  `predict_sentiment()` demo. Training/evaluation uses the NLTK
  `movie_reviews` corpus (2,000 labeled reviews).
- Task 3 exceeds the 0.80 ROC-AUC target on both models (RF 0.836, XGB 0.832).

---

*Built for the Datheon Machine Learning & Data Science Internship.*
