"""Shared helpers: load the processed data and score a model on all test sets."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

TEST_SETS = {
    "test_old": "Old scams (held out)",
    "test_2023": "Real scams 2022-23",
    "test_2026": "AI-written 2026",
}


def load(name):
    return pd.read_csv(DATA / f"{name}.csv")


def score(y_true, y_pred):
    """Recall = share of scams caught. False alarm rate = share of normal texts flagged."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {"n": int(len(y_true)), "recall": float(recall_score(y_true, y_pred, zero_division=0))}
    if (y_true == 0).any():  # the 2022-23 set has scams only
        out["false_alarm_rate"] = float(y_pred[y_true == 0].mean())
        out["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
        out["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    return out


def evaluate(predict, model_name):
    """Run predict(list_of_texts) -> array of 0/1 on every test set, print and save."""
    results = {}
    print(f"\n{model_name}")
    print(f"{'test set':24s} {'recall':>7s} {'false alarm':>12s} {'F1':>6s}")
    for name, label in TEST_SETS.items():
        df = load(name)
        r = score(df["label"], predict(df["text"].tolist()))
        results[name] = r
        fa = f"{r['false_alarm_rate']:.1%}" if "false_alarm_rate" in r else "-"
        f1 = f"{r['f1']:.3f}" if "f1" in r else "-"
        print(f"{label:24s} {r['recall']:7.1%} {fa:>12s} {f1:>6s}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{model_name}.json").write_text(json.dumps(results, indent=2))
    return results
