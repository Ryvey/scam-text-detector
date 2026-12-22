import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scam_detector.ablation import paired_summary
from scam_detector.evaluate import ROOT, RESULTS, score, TEST_SETS
from scam_detector.inference import analyze, explain_batch
from scam_detector.links import has_link, without_links
from scam_detector.study import aligned, collect, KEYS, read_json


class StudyTests(unittest.TestCase):
    def test_link_rule(self):
        self.assertEqual(without_links("Try example.org/abc"), "Try")
        self.assertEqual(without_links("Visit https://example.test/x now"), "Visit  now")
        self.assertFalse(has_link("Your balance is $8.50."))
        self.assertTrue(has_link("WWW.EXAMPLE.ORG"))

    def test_single_class(self):
        self.assertEqual(score([1, 1], [.5, .2]), {"n": 2, "recall": .5})

    def test_guardrails(self):
        for message in ["", "   ", "x" * 601, "hello " * 81]:
            with self.assertRaises(ValueError):
                analyze(message, "")
        with self.assertRaises(ValueError):
            analyze("hi", "../")
        with patch("scam_detector.inference.available", return_value=[]):
            with self.assertRaisesRegex(ValueError, "checkpoints"):
                analyze("hi", "")

    def test_single_word(self):
        self.assertEqual(len(explain_batch(lambda x: [.01] * len(x), ["Hi"])[0]["effects"]), 1)

    def test_source_metrics(self):
        for test in TEST_SETS:
            for key in KEYS:
                df = pd.read_csv(RESULTS / "preds" / f"{key}_{test}.csv")
                for metric, value in score(df.label, df.prob).items():
                    self.assertAlmostEqual(read_json(key)[test][metric], value, places=5)

    def test_alignment(self):
        for test in TEST_SETS:
            d = aligned(test)
            self.assertEqual(len(d), read_json("aligned")[test]["n"])
            for k in KEYS:
                original = pd.read_csv(RESULTS / "preds" / f"{k}_{test}.csv").set_index("text")
                self.assertTrue(np.allclose(original.loc[d.text, "prob"], d[k]))
                self.assertAlmostEqual(score(d.label, d[k])["recall"],
                                       read_json("aligned")[test]["scores"][k]["recall"])
        self.assertTrue(aligned("test_2023").text.map(has_link).all())

    def test_synthetic_split_and_pairs(self):
        synthetic = aligned("test_2026")
        extra = pd.read_csv(ROOT / "data/synthetic_legit_train.csv")
        self.assertTrue(set(synthetic.text).isdisjoint(extra.text))
        linked = synthetic[(synthetic.label == 1) & synthetic.text.map(has_link)]
        pairs = pd.read_csv(RESULTS / "paired_links.csv")
        self.assertEqual(list(linked.text), list(pairs.text))
        for key, expected in read_json("link_effect").items():
            actual = paired_summary(pairs[key], pairs[key + "_removed"])
            self.assertEqual(expected, actual)

    def test_paired_training(self):
        trials = pd.DataFrame(read_json("robustness"))
        self.assertEqual(len(trials), 10)
        self.assertTrue((trials.groupby(["seed", "arm"]).size() == 1).all())
        self.assertTrue((trials.groupby("seed").size() == 2).all())
        self.assertEqual(set(trials.arm), {"intact", "remove_half"})

    def test_linked_normal(self):
        test = pd.read_csv(ROOT / "data/linked_legit_test.csv")
        extra = pd.read_csv(ROOT / "data/linked_legit_train.csv")
        self.assertTrue(test.text.map(has_link).all() and extra.text.map(has_link).all())
        self.assertTrue((test.label == 0).all() and (extra.label == 0).all())
        self.assertTrue(set(test.text).isdisjoint(extra.text))
        self.assertEqual(list(pd.read_csv(RESULTS / "linked_legit.csv").text), list(test.text))
        runs = pd.DataFrame(read_json("linked_legit_retrain"))
        self.assertTrue((runs.groupby(["model", "seed"]).arm.nunique() == 2).all())

    def test_bundle(self):
        html = (ROOT / "ScamScope.html").read_text(encoding="utf-8")
        payload = html.split('type="application/json">')[1].split("</script>")[0]
        data = json.loads(payload)
        self.assertNotIn("portable", data)
        self.assertTrue(all("text" not in row for row in data["records"]))
        self.assertEqual(data, json.loads(json.dumps(collect())))
        for path in ("dashboard.js", "style.css"):
            self.assertIn((ROOT / "web" / path).read_text(encoding="utf-8"), html)


if __name__ == "__main__":
    unittest.main()
