"""Check the inference export against the study's recorded model outputs."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

from .runtime import BUNDLES, NAMES, predict

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(folder):
    start = perf_counter()
    pairs = {r["text"]: r for r in rows(ROOT / "results/paired_links.csv")}
    total = 0
    for suffix, tag in BUNDLES.items():
        snapshots = [rows(ROOT / f"results/preds/{k}{suffix}_test_2026.csv") for k in NAMES]
        errors = dict.fromkeys(NAMES, 0.0)
        for index, records in enumerate(zip(*snapshots, strict=True)):
            text = records[0]["text"]
            assert all(r["text"] == text for r in records)
            outputs = predict(text, suffix, folder)
            for key, record in zip(NAMES, records):
                comparisons = [(float(record["prob"]), outputs[0]["models"][key]["score"])]
                if text in pairs:
                    assert outputs[1]["text"] == pairs[text]["edited"]
                    comparisons.append((float(pairs[text][key + suffix + "_removed"]),
                                        outputs[1]["models"][key]["score"]))
                for expected, actual in comparisons:
                    err = abs(expected - actual)
                    errors[key] = max(errors[key], err)
                    if err > 1e-4 or (expected >= 0.5) != (actual >= 0.5):
                        raise ValueError(f"{tag} case {index} {key}: expected {expected}, got {actual}")
                    total += 1
        print(tag, "max absolute errors", errors, flush=True)
    print(total, "predictions verified in", round(perf_counter() - start, 1), "seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT / "models/serve")
    check(parser.parse_args().folder)
