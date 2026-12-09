"""Baseline: tf-idf word features + logistic regression.

Run:  uv run python -m scam_detector.baseline
"""

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from scam_detector.evaluate import MODELS, evaluate, load


def main():
    train = load("train")
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(class_weight="balanced", max_iter=1000),
    )
    model.fit(train["text"], train["label"])

    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODELS / "baseline.joblib")
    evaluate(model.predict, "baseline")


if __name__ == "__main__":
    main()
