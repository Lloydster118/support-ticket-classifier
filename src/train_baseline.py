"""
Train a TF-IDF + Logistic Regression baseline for ticket routing.

This is the classic, fast, interpretable approach. It trains in seconds and
sets the bar that any heavier model has to beat.

Run:
    python src/train_baseline.py
"""

import json
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA = "data/tickets.csv"
MODEL_OUT = "models/baseline_tfidf_logreg.joblib"
REPORT_OUT = "reports/baseline_metrics.json"


def main():
    df = pd.read_csv(DATA)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["category"], test_size=0.2, stratify=df["category"],
        random_state=42,
    )

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, C=4.0)),
    ])

    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    report = classification_report(y_test, preds, output_dict=True)
    print(classification_report(y_test, preds))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, preds))

    joblib.dump(pipe, MODEL_OUT)
    with open(REPORT_OUT, "w") as f:
        json.dump({"accuracy": report["accuracy"],
                   "macro_f1": report["macro avg"]["f1-score"],
                   "per_class": {k: v for k, v in report.items()
                                 if k not in ("accuracy", "macro avg", "weighted avg")}},
                  f, indent=2)
    print(f"\nSaved model to {MODEL_OUT}")
    print(f"Accuracy: {report['accuracy']:.3f}  Macro-F1: {report['macro avg']['f1-score']:.3f}")


if __name__ == "__main__":
    main()
