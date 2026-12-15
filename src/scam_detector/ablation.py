"""Save paired predictions, uncertainty and word effects for the offline demo."""
import json
import numpy as np
import pandas as pd

from .evaluate import ROOT, RESULTS
from .links import has_link, without_links
from .inference import VARIANTS, NAMES, predictor, explain_batch

PRESETS = ["USPS Informed Delivery: your item", "You have unclaimed rewards", "Hi Mom, I dropped",
           "Reminder: Your appointment with Dr. Patel", "Running 10 min late"]


def paired_summary(before, after):
    a = np.asarray(before) >= .5
    b = np.asarray(after) >= .5
    changes = b.astype(int) - a.astype(int)
    rng = np.random.default_rng(42)
    draws = rng.choice(changes, (10000, len(a))).mean(axis=1)
    return dict(n=len(a), before=int(a.sum()), after=int(b.sum()),
                lost=int((a & ~b).sum()), gained=int((~a & b).sum()),
                delta=float(changes.mean()), ci=np.quantile(draws, [.025, .975]).tolist())


def main():
    df = pd.read_csv(ROOT / "data/ai_written_2026.csv")
    paired = df[(df.label == 1) & df.text.map(has_link)].copy()
    paired["edited"] = paired.text.map(without_links)
    if (paired.edited == "").any():
        raise ValueError("A URL-only example would produce empty input.")
    indexes = [next(i for i, t in enumerate(df.text) if t.startswith(prefix)) for prefix in PRESETS]
    samples = df.text.iloc[indexes].to_list()
    texts = list(dict.fromkeys(samples + [without_links(t) for t in samples]))
    demo = {t: {} for t in texts}
    summary = {}
    for suffix in VARIANTS:
        for model in NAMES:
            name = model + suffix
            p = predictor(model, suffix)
            raw = pd.read_csv(RESULTS / "preds" / f"{name}_test_2026.csv")
            if not raw.text.equals(df.text) or not raw.label.equals(df.label):
                raise ValueError(f"{name} uses different test data.")
            original = p(paired.text.to_list())
            if not np.allclose(raw.prob.loc[paired.index], original, atol=1e-4):
                raise ValueError(f"Saved scores for {name} disagree with the checkpoint. Rerun evaluation.")
            edited = p(paired.edited.to_list())
            paired[name] = original
            paired[name + "_removed"] = edited
            summary[name] = paired_summary(original, edited)
            for text, info in zip(texts, explain_batch(p, texts)):
                demo[text][name] = info
            print(name, summary[name], flush=True)
    by_id = {str(i): demo[df.text.iloc[i]] for i in indexes}
    for i in indexes:
        if i in paired.index:
            by_id[f"{i}_edited"] = demo[paired.at[i, "edited"]]
    paired.to_csv(RESULTS / "paired_links.csv", index_label="test_index", lineterminator="\n")
    for key, value in [("link_effect", summary), ("examples", dict(indices=indexes, cases=by_id))]:
        (RESULTS / f"{key}.json").write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
