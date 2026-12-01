# Task 4 — Sentiment Classification on Reviews (TF-IDF)

NLP text-classification pipeline.

## Pipeline

1. Corpus: NLTK `movie_reviews` — 2000 labeled positive/negative reviews.
   (The provided `sentiment_reviews.csv` has only 10 rows, too small to train
   on; it is used for the `predict_sentiment()` demo instead.)
2. Preprocessing: lowercase, HTML-tag strip, punctuation removal, whitespace
   collapse; English stopword removal in the vectorizer
3. `TfidfVectorizer(max_features=5000, ngram_range=(1,2), min_df=2)`
4. `MultinomialNB(alpha=0.5)` + `LogisticRegression`
5. 75/25 stratified split, accuracy benchmarks, confusion matrices
6. `predict_sentiment()` — live inference helper returning label +
   probabilities; demonstrated on `sentiment_reviews.csv` and custom phrases

## Results

| Model | Accuracy |
|---|---|
| Multinomial Naive Bayes | 0.812 |
| Logistic Regression | **0.828** |

## Charts (`charts/`)

- `confusion_matrices.png`
- `local_reviews_predictions.csv` — predictions on the provided CSV
- `accuracy_summary.csv`

## Setup

```bash
pip install nltk
python -c "import nltk; nltk.download('movie_reviews')"
```

## Run

```bash
python main.py
```
