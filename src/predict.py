"""
Load the trained baseline model and predict the category of a new ticket.

Used by both the command line and the Streamlit app so there is one place that
defines how a prediction is made.
"""

import joblib

BASELINE_PATH = "models/baseline_tfidf_logreg.joblib"


def load_baseline(path=BASELINE_PATH):
    return joblib.load(path)


def predict_one(model, text):
    """Return (predicted_category, {category: probability})."""
    pred = model.predict([text])[0]
    probs = model.predict_proba([text])[0]
    classes = model.classes_
    return pred, dict(zip(classes, probs))


if __name__ == "__main__":
    import sys
    model = load_baseline()
    msg = " ".join(sys.argv[1:]) or "I was charged twice this month, please refund me."
    pred, probs = predict_one(model, msg)
    print(f"Ticket: {msg}")
    print(f"Predicted: {pred}")
    for c, p in sorted(probs.items(), key=lambda x: -x[1]):
        print(f"  {c:10s} {p:.2%}")
