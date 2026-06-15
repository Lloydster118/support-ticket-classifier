"""
Fine-tune DistilBERT for ticket routing and compare it to the baseline.

DistilBERT is a smaller, faster version of BERT. Fine-tuning it on this dataset
shows whether a modern transformer beats the simple TF-IDF baseline. On a small,
fairly clean dataset like this one the gap is usually small, which is itself a
useful finding: the cheap model is often good enough.

Run (CPU is fine for a quick run; a GPU is much faster):
    python src/train_transformer.py --epochs 2 --sample 3000
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

DATA = "data/tickets.csv"
REPORT_OUT = "reports/transformer_metrics.json"
MODEL_DIR = "models/distilbert-tickets"
MODEL_NAME = "distilbert-base-uncased"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--sample", type=int, default=0, help="0 = use all rows")
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    df = pd.read_csv(DATA)
    if args.sample:
        df = df.sample(args.sample, random_state=42).reset_index(drop=True)

    labels = sorted(df["category"].unique())
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}
    df["label"] = df["category"].map(label2id)

    train_df, test_df = train_test_split(
        df, test_size=0.2, stratify=df["label"], random_state=42)

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tok(batch["text"], truncation=True, padding="max_length", max_length=64)

    train_ds = Dataset.from_pandas(train_df[["text", "label"]]).map(tokenize, batched=True)
    test_ds = Dataset.from_pandas(test_df[["text", "label"]]).map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(labels), id2label=id2label, label2id=label2id)

    def metrics(eval_pred):
        logits, y = eval_pred
        preds = np.argmax(logits, axis=1)
        return {"accuracy": accuracy_score(y, preds),
                "macro_f1": f1_score(y, preds, average="macro")}

    targs = TrainingArguments(
        output_dir=MODEL_DIR,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=50,
        report_to="none",
        seed=42,
    )

    trainer = Trainer(model=model, args=targs, train_dataset=train_ds,
                      eval_dataset=test_ds, compute_metrics=metrics)
    trainer.train()
    final = trainer.evaluate()
    print(final)

    trainer.save_model(MODEL_DIR)
    tok.save_pretrained(MODEL_DIR)
    with open(REPORT_OUT, "w") as f:
        json.dump({"accuracy": final["eval_accuracy"],
                   "macro_f1": final["eval_macro_f1"],
                   "epochs": args.epochs,
                   "n_rows": len(df)}, f, indent=2)
    print(f"\nSaved transformer to {MODEL_DIR}")
    print(f"Accuracy: {final['eval_accuracy']:.3f}  Macro-F1: {final['eval_macro_f1']:.3f}")


if __name__ == "__main__":
    main()
