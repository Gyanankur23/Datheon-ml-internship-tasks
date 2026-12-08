# Task 4 — Sentiment Classification on Reviews (TF-IDF)

[![Difficulty](https://img.shields.io/badge/difficulty-intermediate-orange)](#)
[![Dataset](https://img.shields.io/badge/dataset-NLTK%20movie__reviews%20(2,000)-blue)](#)
[![Accuracy](https://img.shields.io/badge/accuracy-0.828-success)](#)

NLP text-classification pipeline: raw review text → cleaning → TF-IDF
embeddings → Multinomial Naive Bayes vs Logistic Regression, plus a
`predict_sentiment()` helper for live inference.

## Pipeline

1. Corpus: NLTK `movie_reviews` — 2,000 labeled positive/negative reviews.
   The provided `data/sentiment_reviews.csv` has only 10 rows (too small to
   train on), so it is used for the `predict_sentiment()` demo instead.
2. Preprocessing: lowercase, HTML-tag strip, punctuation removal, whitespace
   collapse; English stopword removal inside the vectorizer
3. `TfidfVectorizer(max_features=5000, ngram_range=(1,2), min_df=2)`
4. `MultinomialNB(alpha=0.5)` + `LogisticRegression`
5. 75/25 stratified split → accuracy benchmarks + confusion matrices
6. `predict_sentiment()` — returns label, confidence, and per-class
   probabilities; demonstrated on the provided CSV and custom phrases
7. `site/tools/export_sentiment_model.py` exports the trained weights to
   JSON so the model runs live in the browser on the demo site

## Results

| Model | Accuracy |
|-------|----------|
| Multinomial Naive Bayes | 0.812 |
| Logistic Regression | **0.828** |

`predict_sentiment()` on the provided reviews (Logistic Regression):

| Review | Actual | Predicted | Confidence |
|--------|--------|-----------|------------|
| 1 | positive | positive | 0.54 |
| 2 | negative | negative | 0.61 |
| 3 | neutral | positive | 0.57 |
| 4 | positive | positive | 0.64 |
| 5 | negative | positive | 0.54 |
| 6 | positive | positive | 0.53 |
| 7 | negative | negative | 0.50 |
| 8 | positive | positive | 0.61 |
| 9 | negative | positive | 0.52 |
| 10 | positive | positive | 0.67 |

The model was trained on movie-review language, so product-review phrasing is
a domain shift — confidences stay near 0.5, which is the model being honest.

## Charts

### Confusion matrices

![Confusion matrices](charts/confusion_matrices.png)

### Prediction log (CSV)

`charts/local_reviews_predictions.csv`

### Accuracy summary (CSV)

`charts/accuracy_summary.csv`

## Key learning

Small data forces honest decisions: 10 labeled reviews cannot train a real
model, so the corpus and the demo set were separated deliberately. TF-IDF +
linear models remain a strong, interpretable baseline for text classification.

## Setup & run

```bash
pip install -r ../../requirements.txt
python -c "import nltk; nltk.download('movie_reviews')"
python main.py
```

Output is written to `charts/`; demo inputs live in `data/sentiment_reviews.csv`.
