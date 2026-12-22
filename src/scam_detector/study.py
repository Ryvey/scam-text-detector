"""Align saved predictions by exact message and assemble all dashboard data."""
from functools import lru_cache
from hashlib import sha256
import json

import pandas as pd
from sklearn.metrics import roc_curve
from .evaluate import ROOT, RESULTS, TEST_SETS, score
from .inference import NAMES
from .links import has_link, without_links

REGIMES = {"": "Historical only", "_synth": "Add legitimate texts",
           "_updated": "Add 2022 scams", "_updated_synth": "Add both"}
KEYS = [model + suffix for suffix in REGIMES for model in NAMES]


def read_json(name):
    return json.loads((RESULTS / (name + ".json")).read_text(encoding="utf-8"))


@lru_cache(maxsize=3)
def aligned(test):
    """Preserve source files. Drop only unmatched gateway texts, never by score."""
    frames = {}
    for key in KEYS:
        frame = pd.read_csv(RESULTS / "preds" / f"{key}_{test}.csv")
        if frame.text.duplicated().any() or not frame.prob.between(0, 1).all():
            raise ValueError(f"Duplicate rows or invalid scores for {key} on {test}")
        frames[key] = frame.set_index("text")
    ref = frames[KEYS[0]]
    common = set.intersection(*(set(f.index) for f in frames.values()))
    if test == "test_2023":
        if len(common) < .95 * max(map(len, frames.values())):
            raise ValueError("Gateway snapshots differ substantially. Rebuild all predictions.")
    elif any(len(f) != len(common) for f in frames.values()):
        raise ValueError(f"Different message sets for {test}")
    out = ref.loc[ref.index.isin(common)].drop(columns="prob")
    for key, frame in frames.items():
        f = frame.loc[out.index]
        if not f[out.columns].equals(out):
            raise ValueError(f"Inconsistent labels or categories in {key}")
    for key, frame in frames.items():
        out[key] = frame.loc[out.index, "prob"]
    if test == "test_2023":
        out = out.sort_index()
    if test == "test_2026":
        synth = pd.read_csv(ROOT / "data/ai_written_2026.csv").set_index("text")
        if not synth.equals(out[synth.columns]):
            raise ValueError("Synthetic data changed. Regenerate results.")
    return out.reset_index()


def preds(key, test):
    d = aligned(test)
    cols = ["text", "label"] + (["category"] if "category" in d else [])
    return d[cols + [key]].rename(columns={key: "prob"}).copy()


def metrics(d, prob):
    m = score(d.label, prob)
    yes = prob >= .5
    m["tp"] = int((yes & (d.label == 1)).sum())
    m["fp"] = int((yes & (d.label == 0)).sum())
    m["positive"] = int(d.label.sum())
    if "roc_auc" in m:
        fpr, tpr, _ = roc_curve(d.label, prob)
        m["roc"] = list(zip(fpr.round(5), tpr.round(5)))
    return m


def linked_normal():
    """Normal texts that contain a link: counts for the saved models, then the retraining runs."""
    d = pd.read_csv(RESULTS / "linked_legit.csv")
    cols = [c for c in d if c not in ("text", "label", "category") and not c.endswith("_removed")]
    saved = {c: dict(flagged=int((d[c] >= .5).sum()), removed=int((d[c + "_removed"] >= .5).sum())) for c in cols}
    return dict(n=len(d), saved=saved, runs=read_json("linked_legit_retrain"), example=read_json("linked_example"))


def collect():
    sets = {}
    for name in TEST_SETS:
        d = aligned(name)
        stats = {k: metrics(d, d[k]) for k in KEYS}
        stats["rule"] = metrics(d, d.text.map(has_link).astype(int))
        sets[name] = stats
    synth = aligned("test_2026")
    paired = pd.read_csv(RESULTS / "paired_links.csv").set_index("test_index")
    examples = read_json("examples")
    records = []
    for i, row in synth.iterrows():
        ex = dict(text=row.text, label=row.label, category=row.category,
                  scores={k: float(row[k]) for k in KEYS})
        if i in paired.index:
            p = paired.loc[i]
            if p.text != row.text or p.edited != without_links(row.text):
                raise ValueError("Paired scores no longer match the test messages.")
            ex["edited"] = p.edited
            ex["after"] = {k[:-8]: float(p[k]) for k in p.index if k.endswith("_removed")}
            if any(abs(ex["scores"][k] - float(p[k])) > 1e-4 for k in ex["after"]):
                raise ValueError("Run the paired experiment with the latest checkpoints.")
        records.append(ex)
    # The published study uses numeric case identifiers and score arrays only.
    # Do not export message bodies or the training vocabulary.
    for i, record in enumerate(records):
        record.pop("text")
        record.pop("edited", None)
        record["id"] = i
    return dict(sets=sets, records=records, presets=examples["indices"], cases=examples["cases"],
                linked_normal=linked_normal(), links=read_json("link_effect"), trials=read_json("robustness"),
                history={k: read_json(k + "_history") for k in KEYS if not k.startswith("baseline")})


def main():
    data = collect()
    sets = data["sets"]
    manifest = {}
    for test, stats in sets.items():
        manifest[test] = dict(n=stats["rule"]["n"],
                              sha256=sha256(json.dumps(sorted(aligned(test).text)).encode()).hexdigest(),
                              scores={k: {m: v for m, v in s.items() if m != "roc"} for k, s in stats.items()})
    (RESULTS / "aligned.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for key in KEYS + ["rule"]:
        print(key, *(round(sets[test][key]["recall"], 4) for test in TEST_SETS))
    print(pd.DataFrame(data["trials"]).groupby("arm").mean().T)
    print("Aligned split sizes", {k: v["n"] for k, v in manifest.items()})


if __name__ == "__main__":
    main()
