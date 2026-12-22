"""Run the whole project from start to finish.

Run:  uv run python -m scam_detector.run_all              (everything, DistilBERT included)
      uv run python -m scam_detector.run_all --skip-bert  (skip the slow DistilBERT runs)
      uv run python -m scam_detector.run_all --bert-only  (data + the four DistilBERT runs only)
"""

import os
import subprocess
import sys

REGIMES = [[], ["--synthetic"], ["--updated"], ["--updated", "--synthetic"]]


def run(module, *flags):
    print(f"\n=== {module} {' '.join(flags)} ===", flush=True)
    subprocess.run([sys.executable, "-m", f"scam_detector.{module}", *flags], check=True)


def main():
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "3")
    run("data")
    if "--bert-only" in sys.argv:
        for flags in REGIMES:
            run("bert", *flags)
        print("BERT only. Run the full study before rebuilding the dashboard.")
        return
    models = ["baseline", "lstm"] + ([] if "--skip-bert" in sys.argv else ["bert"])
    for model in models:
        for flags in REGIMES:
            run(model, *flags)
    run("seeds")
    if "--skip-bert" in sys.argv:
        print("Partial run only. Skipping comparisons with previously saved BERT outputs.")
        return
    run("robustness")
    run("ablation")
    run("linked_legit")
    run("linked_legit", "--retrain")
    run("study")
    run("analysis")
    run("dashboard")


if __name__ == "__main__":
    main()
