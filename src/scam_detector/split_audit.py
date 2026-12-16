"""Measure historical train overlap and rescore existing predictions without matches."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .evaluate import DATA, RESULTS, score


def normalized(text):
    return text.str.strip().str.lower()


def overlap(train, held):
    matches = normalized(held.text).isin(normalized(train.text))
    return matches, {
        "total_rows": len(held),
        "exact_matches": int(held.text.isin(train.text).sum()),
        "normalized_matches": int(matches.sum()),
        "positive_matches": int(held.label[matches].sum()),
        "negative_matches": int((held.label[matches] == 0).sum()),
    }


def summarize(rows):
    metrics = score(rows.label, rows.prob)
    return {
        "n": len(rows),
        "positives": int(rows.label.sum()),
        "true_positives": int(((rows.prob >= 0.5) & (rows.label == 1)).sum()),
        "recall": metrics["recall"],
        "f1": metrics["f1"],
    }


def audit(processed=DATA, predictions=RESULTS / "preds"):
    def read(name):
        return pd.read_csv(processed / f"{name}.csv", keep_default_na=False)

    train, val, test = read("train"), read("val"), read("test_old")
    _, val_counts = overlap(train, val)
    matches, test_counts = overlap(train, test)
    models = {}
    for model in ("baseline", "lstm", "bert"):
        pred = pd.read_csv(predictions / f"{model}_test_old.csv", keep_default_na=False)
        if not pred[["text", "label"]].equals(test[["text", "label"]]):
            raise ValueError(f"{model} predictions differ from the historical test rows or order")
        if not pred.prob.between(0, 1).all():
            raise ValueError(f"Invalid scores for {model}")
        models[model] = {
            "all": summarize(pred),
            "excluding_matches": summarize(pred.loc[~matches]),
        }
    return {
        "normalization": "Strip outer whitespace and lowercase only. Count held-out rows matching training.",
        "scope": "Historical training only, fixed saved scores at 0.50. No refitting or validation reselection.",
        "train_rows": len(train),
        "validation": val_counts,
        "test": test_counts,
        "models": models,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, help="Optional aggregate JSON destination")
    args = parser.parse_args()
    result = json.dumps(audit(args.processed), indent=2) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    print(result, end="")
