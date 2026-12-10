"""Run the whole project from start to finish.

Run:  uv run python -m scam_detector.run_all              (everything, DistilBERT included)
      uv run python -m scam_detector.run_all --skip-bert  (skip the slow DistilBERT runs)
      uv run python -m scam_detector.run_all --bert-only  (data + the four DistilBERT runs only)
"""

import subprocess
import sys

REGIMES = [[], ["--synthetic"], ["--updated"], ["--updated", "--synthetic"]]


def run(module, *flags):
    print(f"\n=== {module} {' '.join(flags)} ===", flush=True)
    subprocess.run([sys.executable, "-m", f"scam_detector.{module}", *flags], check=True)


def main():
    run("data")
    if "--bert-only" in sys.argv:
        for flags in REGIMES:
            run("bert", *flags)
        return
    models = ["baseline", "lstm"] + ([] if "--skip-bert" in sys.argv else ["bert"])
    for model in models:
        for flags in REGIMES:
            run(model, *flags)
    run("seeds")
    run("analysis")


if __name__ == "__main__":
    main()
