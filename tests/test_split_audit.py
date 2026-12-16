import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scam_detector.split_audit import audit, overlap


class SplitAuditTest(unittest.TestCase):
    def test_normalization_keeps_inner_spaces_and_punctuation(self):
        train = pd.DataFrame({"text": ["Try again!"]})
        held = pd.DataFrame({"text": ["Try again!", " TRY AGAIN! ", "Try  again!", "Try again"],
                             "label": [1, 0, 1, 0]})
        mask, counts = overlap(train, held)
        self.assertEqual(mask.tolist(), [True, True, False, False])
        self.assertEqual(counts["exact_matches"], 1)
        self.assertEqual(counts["normalized_matches"], 2)
        self.assertEqual(counts["negative_matches"], 1)

    def test_paired_exclusion_and_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = pd.DataFrame({"text": ["ONE"], "label": [1]})
            pred = pd.DataFrame({"text": ["one", "two", "three"], "label": [1, 1, 0],
                                 "prob": [0.5, 0.1, 0.2]})
            train.to_csv(root / "train.csv", index=False)
            for split in ("val", "test_old"):
                pred[["text", "label"]].to_csv(root / f"{split}.csv", index=False)
            for model in ("baseline", "lstm", "bert"):
                pred.to_csv(root / f"{model}_test_old.csv", index=False)
            scores = audit(root, root)["models"]["bert"]
            self.assertEqual(scores["all"]["recall"], 0.5)
            self.assertEqual(scores["excluding_matches"]["recall"], 0.0)
            pred.iloc[::-1].to_csv(root / "bert_test_old.csv", index=False)
            with self.assertRaisesRegex(ValueError, "order"):
                audit(root, root)
