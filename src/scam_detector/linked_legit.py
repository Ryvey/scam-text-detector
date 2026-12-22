"""Do the updated models flag normal texts just because they contain a link?

Run:  uv run python -m scam_detector.linked_legit            (score the saved models)
      uv run python -m scam_detector.linked_legit --retrain  (add linked normal texts and retrain)

The first test uses 40 normal texts that all contain a link. The second trains
each model twice per seed: on the updated data, and on the same data plus
60 other normal texts with links (data/linked_legit_train.csv).
"""
import json
import sys

import numpy as np
import pandas as pd

from .evaluate import RESULTS, ROOT, build_training, load, score
from .links import has_link, without_links

TEST = ROOT / "data" / "linked_legit_test.csv"
EXTRA = ROOT / "data" / "linked_legit_train.csv"
OUT = RESULTS / "linked_legit_retrain.json"
SEEDS = {"baseline": [0], "lstm": [1, 2, 3, 4, 5], "bert": [1, 2, 3]}


def score_saved():
    """Score each text with and without its link, using the saved models."""
    from .inference import NAMES, VARIANTS, explain_batch, predictor
    df = pd.read_csv(TEST)
    first, example = df.text[0], {"text": df.text[0], "edited": without_links(df.text[0]), "scores": [{}, {}]}
    for suffix in VARIANTS:
        for name in NAMES:
            predict = predictor(name, suffix)
            df[name + suffix] = predict(df.text.tolist())
            df[name + suffix + "_removed"] = predict(df.text.map(without_links).tolist())
            for i, info in enumerate(explain_batch(predict, [first, example["edited"]])):
                example["scores"][i][name + suffix] = info
    (RESULTS / "linked_example.json").write_text(json.dumps(example, indent=2) + "\n")
    df.to_csv(RESULTS / "linked_legit.csv", index=False, lineterminator="\n")
    print((df.select_dtypes("number").drop(columns="label") >= 0.5).sum())


def fit(name, train, val, seed):
    if name == "baseline":
        from .baseline import build_model
        model = build_model().fit(train.text, train.label)
        return lambda texts: model.predict_proba(texts)[:, 1]
    if name == "lstm":
        from . import lstm
        model, vocab, _ = lstm.train_model(train, val, seed=seed, verbose=False)
        return lambda texts: lstm.predict_proba(model, vocab, texts)
    from . import bert
    model, tokenizer, _ = bert.train_model(train, val, seed=seed, mixed=True)
    return lambda texts: bert.predict_proba(model, tokenizer, texts)


def retrain(names):
    updated, _ = build_training(updated=True, synthetic=True)
    arms = {"updated": updated,
            "plus_linked_normal": pd.concat([updated, pd.read_csv(EXTRA)], ignore_index=True)}
    val, test = load("val"), load("test_2026")
    linked_normal = pd.read_csv(TEST).text.tolist()
    linked_scam = (test.label == 1) & test.text.map(has_link)
    edited = test.text[linked_scam].map(without_links).tolist()

    rows = json.loads(OUT.read_text()) if OUT.exists() else []
    for name in names:
        rows = [r for r in rows if r["model"] != name]
        for seed in SEEDS[name]:
            for arm, train in arms.items():
                predict = fit(name, train, val, seed)
                prob = np.asarray(predict(test.text.tolist()))
                row = {"model": name, "seed": seed, "arm": arm,
                       "linked_normal_flagged": int((np.asarray(predict(linked_normal)) >= 0.5).sum()),
                       "linked_scams_caught": int((prob[linked_scam] >= 0.5).sum()),
                       "edited_scams_caught": int((np.asarray(predict(edited)) >= 0.5).sum()),
                       "recall_2023": score(np.ones(len(load("test_2023"))),
                                            predict(load("test_2023").text.tolist()))["recall"],
                       **score(test.label, prob)}
                rows.append(row)
                OUT.write_text(json.dumps(rows, indent=2) + "\n")
                print(row, flush=True)


if __name__ == "__main__":
    if "--retrain" in sys.argv:
        retrain([n for n in SEEDS if n in sys.argv] or list(SEEDS))
    else:
        score_saved()
