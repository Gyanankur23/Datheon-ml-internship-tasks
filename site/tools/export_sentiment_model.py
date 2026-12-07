"""
Export the trained Task-4 sentiment model to JSON for in-browser inference.

Replicates sklearn's TfidfVectorizer + LogisticRegression math in plain JS:
  tf      = raw token/ngram counts
  tfidf   = tf * idf  (smooth idf: ln((1+n)/(1+df)) + 1)
  vector  = l2-normalized tfidf
  score   = coef . vector + intercept   ->  sigmoid -> probability
"""

import json
import os
import re
from collections import Counter

import nltk
from nltk.corpus import movie_reviews
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "..", "assets", "sentiment_model.json")


def clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()


# ---- corpus (same as task4 main.py) ----
documents = [
    (movie_reviews.words(f), cat)
    for cat in movie_reviews.categories()
    for f in movie_reviews.fileids(cat)
]
X_text = [clean_text(" ".join(w)) for w, _ in documents]
y = [1 if cat == "pos" else 0 for _, cat in documents]

# ---- train vectorizer + classifier on full data ----
vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2,
)
X_tfidf = vectorizer.fit_transform(X_text)
clf = LogisticRegression(max_iter=1000, random_state=42)
clf.fit(X_tfidf, y)

# vocabulary_: term -> column index
vocab = {term: int(idx) for term, idx in vectorizer.vocabulary_.items()}
model = {
    "vocab": vocab,
    "idf": vectorizer.idf_.tolist(),
    "coef": clf.coef_[0].tolist(),
    "intercept": float(clf.intercept_[0]),
    "stop_words": sorted(ENGLISH_STOP_WORDS),
    "ngram_range": list(vectorizer.ngram_range),
    "max_features": int(vectorizer.max_features or 0),
}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(model, f)

size_kb = os.path.getsize(OUT) / 1024
print(f"Exported {len(vocab)} terms -> {OUT} ({size_kb:.0f} KB)")
