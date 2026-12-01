"""
Task 4 - NLP Sentiment Classification on Customer Reviews (TF-IDF)
====================================================================
Text classification pipeline:
  - Corpus: NLTK movie_reviews (2000 labeled pos/neg reviews)
    The provided sentiment_reviews.csv has only 10 rows - too small to train
    on - so it is used for the predict_sentiment() demo instead.
  - Text preprocessing: lowercase, strip HTML/punctuation, stopword removal
  - TF-IDF vectorization (max_features=5000)
  - Multinomial Naive Bayes + Logistic Regression
  - Accuracy benchmarks + predict_sentiment() helper for live input
"""

import os
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from nltk.corpus import movie_reviews
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

sns.set_theme(style="whitegrid")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHART_DIR = os.path.join(BASE_DIR, "charts")
os.makedirs(CHART_DIR, exist_ok=True)

REVIEWS_CSV = os.path.join(BASE_DIR, "data", "sentiment_reviews.csv")

# ------------------------------------------------- 1. Load the review corpus
print("Loading NLTK movie_reviews corpus ...")
documents = [(movie_reviews.words(fileids), cat)
             for cat in movie_reviews.categories()
             for fileids in movie_reviews.fileids(cat)]

X_text = [" ".join(words) for words, _ in documents]
y = np.array([1 if cat == "pos" else 0 for _, cat in documents])  # 0=neg, 1=pos
print(f"Corpus size: {len(X_text)} reviews")
print("Label counts:", Counter(y))

# ------------------------------------------- 2. Text preprocessing
def clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)          # strip HTML tags
    text = re.sub(r"[^a-zA-Z\s]", " ", text)      # strip punctuation/symbols
    text = re.sub(r"\s+", " ", text).strip()      # collapse whitespace
    return text.lower()

X_clean = [clean_text(t) for t in X_text]

# ------------------------------------------------- 3. TF-IDF vectorization
vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2,
)
X_tfidf = vectorizer.fit_transform(X_clean)
print(f"TF-IDF matrix shape: {X_tfidf.shape}")

X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.25, random_state=42, stratify=y
)

# ------------------------------------------------- 4. Train both classifiers
models = {
    "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = {"model": model, "y_pred": y_pred, "accuracy": acc}

    print(f"\n===== {name} =====")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred,
                                target_names=["negative", "positive"]))

# --------------------------------------------- 5. Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (name, r) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, r["y_pred"])
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Greens",
        xticklabels=["negative", "positive"],
        yticklabels=["negative", "positive"], ax=ax,
    )
    ax.set_title(f"{name} (acc={r['accuracy']:.3f})")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
fig.suptitle("Sentiment Classification - Confusion Matrices", fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(CHART_DIR, "confusion_matrices.png"), dpi=150)
plt.close(fig)

# --------------------------------- 6. predict_sentiment() helper
BEST = max(results, key=lambda k: results[k]["accuracy"])
best_model = results[BEST]["model"]
LABEL_NAMES = {0: "negative", 1: "positive"}

def predict_sentiment(text: str) -> dict:
    """Predict sentiment for a raw review string."""
    vec = vectorizer.transform([clean_text(text)])
    pred = int(best_model.predict(vec)[0])
    proba = best_model.predict_proba(vec)[0]
    return {
        "text": text,
        "predicted": LABEL_NAMES[pred],
        "confidence": float(max(proba)),
        "probabilities": {
            LABEL_NAMES[0]: float(proba[0]),
            LABEL_NAMES[1]: float(proba[1]),
        },
    }

# ------------------------------------------ 7. Demo on local reviews CSV
print(f"\n===== predict_sentiment() demo ({BEST}) =====")
if os.path.exists(REVIEWS_CSV):
    reviews = pd.read_csv(REVIEWS_CSV)
    demo_rows = []
    for _, row in reviews.iterrows():
        out = predict_sentiment(row["review_text"])
        # only positive/negative labels can be scored against the binary model
        match = "n/a" if row["sentiment"] == "neutral" else (
            out["predicted"] == row["sentiment"]
        )
        demo_rows.append(
            {
                "review_id": row["review_id"],
                "actual_label": row["sentiment"],
                "predicted": out["predicted"],
                "correct": match,
                "confidence": round(out["confidence"], 3),
                "review_text": row["review_text"],
            }
        )
        print(f"[{row['review_id']:>2}] actual={row['sentiment']:<8} "
              f"predicted={out['predicted']:<8} conf={out['confidence']:.2f}")

    pd.DataFrame(demo_rows).to_csv(
        os.path.join(CHART_DIR, "local_reviews_predictions.csv"), index=False
    )

# interactive-style demo on custom phrases
print("\n===== Custom phrase tests =====")
for phrase in [
    "This product is amazing, I love it so much!",
    "Worst purchase ever, completely broken on arrival.",
    "It is okay, nothing great but does the job.",
]:
    out = predict_sentiment(phrase)
    print(f"'{phrase}' -> {out['predicted']} ({out['confidence']:.2f})")

# ------------------------------------------------- 8. Accuracy summary
summary = pd.DataFrame(
    {name: {"Accuracy": r["accuracy"]} for name, r in results.items()}
).T
print("\n===== Benchmark Summary =====")
print(summary.round(4))
summary.round(4).to_csv(os.path.join(CHART_DIR, "accuracy_summary.csv"))
print("Charts saved to:", CHART_DIR)
