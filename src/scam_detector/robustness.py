"""Exploratory matched-seed BiLSTMs. Change only the 2022 training messages."""
import json
import numpy as np
import torch

from .evaluate import RESULTS, build_training, load, score
from .links import has_link, without_links
from .lstm import train_model, predict_proba
from .seeds import SEEDS


def mask_training_links(train, start, stop, seed):
    """Keep the same row count, labels, order and class weights in both arms."""
    data = train.copy()
    positions = np.random.default_rng(seed).choice(np.arange(start, stop),
                                                    size=(stop - start) // 2, replace=False)
    data.loc[positions, "text"] = data.loc[positions, "text"].map(without_links)
    return data


def main():
    torch.set_num_threads(min(torch.get_num_threads(), 3))
    train, _ = build_training(True, True)
    start = len(load("train"))
    end = start + len(load("update_2022"))
    val, test = load("val"), load("test_2026")
    mask = (test.label == 1) & test.text.map(has_link)
    stripped = test.loc[mask, "text"].map(without_links).tolist()
    inputs = test.text.tolist() + stripped
    rows = []
    for seed in SEEDS:
        for arm in ["intact", "remove_half"]:
            data = train if arm == "intact" else mask_training_links(train, start, end, seed)
            model, vocab, hist = train_model(data, val, seed=seed, verbose=False)
            prob = predict_proba(model, vocab, inputs)
            original, edited = prob[:len(test)], prob[len(test):]
            row = dict(seed=seed, arm=arm, epoch=1 + int(np.argmax([h["val_f1"] for h in hist])),
                       n_pairs=len(edited), n_edited_train=0 if arm == "intact" else (end-start)//2,
                       linked_recall=float((original[mask] >= .5).mean()),
                       stripped_recall=float((edited >= .5).mean()),
                       **score(test.label, original))
            rows.append(row)
            print(row, flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "robustness.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
