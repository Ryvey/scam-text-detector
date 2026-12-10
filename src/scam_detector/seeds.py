"""Train the BiLSTM with 5 different random seeds in each training regime,
to see how much of the difference between regimes is just luck.

Run:  uv run python -m scam_detector.seeds    (about 10 minutes on CPU)
"""

import json

from scam_detector.evaluate import RESULTS, TEST_SETS, build_training, load, score
from scam_detector.lstm import predict_proba, train_model

REGIMES = {"old only": (False, False), "+ synthetic legit": (False, True),
           "+ 2022 scams": (True, False), "+ both": (True, True)}
SEEDS = [1, 2, 3, 4, 5]


def main():
    val, tests = load("val"), {name: load(name) for name in TEST_SETS}
    out, by_seed = {}, {}
    for regime, (updated, synthetic) in REGIMES.items():
        train, _ = build_training(updated, synthetic)
        out[regime] = []
        for seed in SEEDS:
            model, vocab, _ = train_model(train, val, seed=seed, verbose=False)
            run = {}
            for name, df in tests.items():
                prob = predict_proba(model, vocab, df["text"].tolist())
                run[name] = score(df["label"], prob)
                if name == "test_2026":  # keep per-message scores for the by-type breakdown
                    by_seed[(regime, seed)] = prob
            out[regime].append(run)
            print(regime, seed, f"2026 recall {run['test_2026']['recall']:.2f}",
                  f"false alarm {run['test_2026']['false_alarm_rate']:.2f}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "lstm_seeds.json").write_text(json.dumps(out, indent=2))
    probs = tests["test_2026"].copy()
    for (regime, seed), prob in by_seed.items():
        probs[f"{regime} | seed {seed}"] = prob
    probs.to_csv(RESULTS / "lstm_seeds_test_2026.csv", index=False)


if __name__ == "__main__":
    main()
