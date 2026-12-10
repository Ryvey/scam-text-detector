"""Shared helpers: load data, pick the training regime, score a model on every test set."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

TEST_SETS = {
    "test_old": "Old scams (held out)",
    "test_2023": "Real scams 2023",
    "test_2026": "AI-written 2026",
}


def load(name):
    return pd.read_csv(DATA / f"{name}.csv")


def build_training(updated=False, synthetic=False):
    """Old training data, optionally plus real 2022 scams and/or LLM-written modern legit texts."""
    parts, suffix = [load("train")], ""
    if updated:
        parts.append(load("update_2022"))
        suffix += "_updated"
    if synthetic:
        parts.append(pd.read_csv(ROOT / "data" / "synthetic_legit_train.csv"))
        suffix += "_synth"
    return pd.concat(parts, ignore_index=True), suffix


def training_data():
    """Pick the training set from command-line flags.

    (no flag)      old data only
    --updated      + real 2022 scams
    --synthetic    + LLM-written modern legitimate texts (data/synthetic_legit_train.csv)
    """
    return build_training("--updated" in sys.argv, "--synthetic" in sys.argv)


def score(y_true, prob, threshold=0.5):
    """Recall = share of scams caught. False alarm rate = share of normal texts flagged."""
    y_true, prob = np.asarray(y_true), np.asarray(prob)
    y_pred = (prob >= threshold).astype(int)
    out = {"n": int(len(y_true)), "recall": float(recall_score(y_true, y_pred, zero_division=0))}
    if (y_true == 0).any():  # the 2023 set has scams only
        out["false_alarm_rate"] = float(y_pred[y_true == 0].mean())
        out["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
        out["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
        out["roc_auc"] = float(roc_auc_score(y_true, prob))
    return out


def evaluate(predict_proba, model_name):
    """predict_proba(list_of_texts) -> scam probabilities. Prints, and saves scores and predictions."""
    results = {}
    (RESULTS / "preds").mkdir(parents=True, exist_ok=True)
    print(f"\n{model_name}")
    print(f"{'test set':24s} {'recall':>7s} {'false alarm':>12s} {'F1':>6s}")
    for name, label in TEST_SETS.items():
        df = load(name)
        df["prob"] = predict_proba(df["text"].tolist())
        df.to_csv(RESULTS / "preds" / f"{model_name}_{name}.csv", index=False)
        r = score(df["label"], df["prob"])
        results[name] = r
        fa = f"{r['false_alarm_rate']:.1%}" if "false_alarm_rate" in r else "-"
        f1 = f"{r['f1']:.3f}" if "f1" in r else "-"
        print(f"{label:24s} {r['recall']:7.1%} {fa:>12s} {f1:>6s}")
    (RESULTS / f"{model_name}.json").write_text(json.dumps(results, indent=2))
    return results
