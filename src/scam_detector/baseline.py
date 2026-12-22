"""Baseline: tf-idf word features + logistic regression.

Run:  uv run python -m scam_detector.baseline             (old data only)
      uv run python -m scam_detector.baseline --updated   (old data + 2022 scams)
"""

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from scam_detector.evaluate import MODELS, evaluate, training_data


def build_model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(class_weight="balanced", max_iter=1000),
    )


def main():
    train, suffix = training_data()
    model = build_model()
    model.fit(train["text"], train["label"])

    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODELS / f"baseline{suffix}.joblib")
    evaluate(lambda texts: model.predict_proba(texts)[:, 1], f"baseline{suffix}")


if __name__ == "__main__":
    main()
