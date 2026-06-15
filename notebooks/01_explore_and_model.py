# %% [markdown]
# # Support Ticket Classifier — EDA and Modelling
#
# This notebook walks through the project end to end: load the data, look at it,
# train the TF-IDF + Logistic Regression baseline, and compare it against a
# fine-tuned DistilBERT model. The goal is to route incoming support messages to
# the right team automatically.

# %%
import json
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

pd.set_option("display.max_colwidth", 80)

# %% [markdown]
# ## 1. Load and inspect the data

# %%
df = pd.read_csv("../data/tickets.csv")
print(df.shape)
df.head(10)

# %% [markdown]
# How balanced are the categories? Real inboxes are never perfectly even.

# %%
counts = df["category"].value_counts()
print(counts)
counts.plot(kind="bar", title="Tickets per category")
plt.tight_layout()
plt.show()

# %% [markdown]
# Message length is a quick sanity check — most support tickets are short.

# %%
df["length"] = df["text"].str.len()
df["length"].plot(kind="hist", bins=30, title="Ticket length (characters)")
plt.tight_layout()
plt.show()
print(df.groupby("category")["length"].mean().round(1))

# %% [markdown]
# ## 2. Train / test split
#
# Stratified so each category keeps its proportion in both sets.

# %%
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["category"], test_size=0.2, stratify=df["category"], random_state=42)
print(len(X_train), "train,", len(X_test), "test")

# %% [markdown]
# ## 3. Baseline: TF-IDF + Logistic Regression
#
# TF-IDF turns each message into a sparse vector of word/bigram importances;
# logistic regression then learns a linear boundary between categories. It is
# fast, interpretable, and a strong baseline for short-text classification.

# %%
pipe = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english")),
    ("clf", LogisticRegression(max_iter=1000, C=4.0)),
])
pipe.fit(X_train, y_train)
preds = pipe.predict(X_test)
print(classification_report(y_test, preds))

# %%
ConfusionMatrixDisplay.from_predictions(y_test, preds, xticks_rotation=45)
plt.tight_layout()
plt.show()

# %% [markdown]
# The confusion matrix shows where the model slips up — mostly Billing vs
# Technical and the odd Complaint, which makes sense because an angry billing
# message reads a lot like a complaint.

# %% [markdown]
# ## 4. Which words drive each category?
#
# Because logistic regression is linear, we can read off the most influential
# words per class — useful for explaining the model to a non-technical team.

# %%
import numpy as np
vec = pipe.named_steps["tfidf"]
clf = pipe.named_steps["clf"]
feature_names = np.array(vec.get_feature_names_out())
for i, label in enumerate(clf.classes_):
    top = np.argsort(clf.coef_[i])[-8:][::-1]
    print(f"{label:10s}:", ", ".join(feature_names[top]))

# %% [markdown]
# ## 5. DistilBERT comparison
#
# DistilBERT is a smaller, faster BERT. Fine-tuning it (see
# `src/train_transformer.py`) gives a contextual model that understands word
# order, unlike bag-of-words TF-IDF. The saved metrics are loaded below.

# %%
comparison = json.load(open("../reports/model_comparison.json"))
pd.DataFrame({
    "Baseline (TF-IDF + LogReg)": comparison["baseline_tfidf_logreg"],
    "DistilBERT": {k: comparison["distilbert"][k] for k in ("accuracy", "macro_f1")},
}).T

# %% [markdown]
# ## 6. Takeaway
#
# DistilBERT edges out the baseline by under one point of accuracy and macro-F1.
# On this dataset the simple model is effectively as good while being far
# cheaper to train and serve (it loads instantly and needs no GPU). For a real
# support queue I would ship the baseline first and only reach for the
# transformer if the categories grew more nuanced or the messages got longer.
