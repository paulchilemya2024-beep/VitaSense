import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from test_data import fixture, write_fixture
from vitasense.baseline import run_baselines
from vitasense.cv import load_training, stratified_folds
from vitasense.data import prepare
from vitasense.metrics import evaluate
from vitasense.models import MixedNaiveBayes
from vitasense.schema import LABELS, TIERS

class BaselineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        source = self.root / "input.csv"
        write_fixture(source, fixture())
        self.processed = self.root / "processed"
        prepare(source, self.processed)

    def test_metrics_and_confusion(self):
        metric = evaluate(list(LABELS), list(LABELS))
        self.assertEqual(metric["macro_f1"], 1)
        self.assertEqual(metric["accuracy"], 1)
        metric = evaluate(list(LABELS), [LABELS[0]] * len(LABELS))
        self.assertAlmostEqual(metric["accuracy"], .2)
        self.assertAlmostEqual(metric["balanced_accuracy"], .2)
        self.assertEqual(metric["confusion_matrix"][1][0], 1)

    def test_folds_reproducible_disjoint_stratified(self):
        y = [c for c in LABELS for i in range(11)]
        splits = stratified_folds(y)
        self.assertEqual(splits, stratified_folds(y))
        coverage = []
        for tr, va in splits:
            self.assertFalse(set(tr) & set(va))
            self.assertEqual(set(tr) | set(va), set(range(len(y))))
            self.assertEqual(set(y[i] for i in va), set(LABELS))
            coverage.extend(va)
        self.assertEqual(sorted(coverage), list(range(len(y))))

    def test_manifest_rejects_tampered_ids(self):
        p = self.processed / "train.csv"
        data = p.read_text().splitlines()
        data[1] = data[1].replace(data[1].split(",")[0]+",", "999999,", 1)
        p.write_text("\n".join(data)+"\n")
        with self.assertRaisesRegex(ValueError, "locked manifest"):
            load_training(self.processed)

    def test_nb_unseen_category(self):
        m = MixedNaiveBayes(["diet_type", "bmi"], balanced=True)
        m.fit([{"diet_type":"Vegan","bmi":20},{"diet_type":"Omnivore","bmi":31}], ["a","b"])
        self.assertEqual(m.predict([{"diet_type":"Unknown","bmi":20}]), ["a"])

    def test_end_to_end_without_test_file(self):
        # A baseline run must be possible without even having test.csv present.
        (self.processed / "test.csv").unlink()
        out = self.root / "report"
        report = run_baselines(self.processed, out)
        self.assertEqual(len(report["experiments"]), 12)
        self.assertFalse(report["metadata"]["holdout_evaluated"])
        with (out / "oof_predictions.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 12 * 40)
        self.assertEqual(len({(r["tier"], r["model"], r["row_id"]) for r in rows}), len(rows))
        self.assertTrue((out / "summary.csv").is_file())
        self.assertTrue((out / "report.md").is_file())
        with self.assertRaises(FileExistsError):
            run_baselines(self.processed, out, tiers=["lifestyle"])

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("numpy","pandas","sklearn")),
                         "optional ML dependencies unavailable")
    def test_sklearn_end_to_end(self):
        report = run_baselines(self.processed, self.root / "sklearn", engine="sklearn", tiers=["lifestyle"])
        self.assertEqual(len(report["experiments"]), 7)
        self.assertFalse(report["metadata"]["holdout_evaluated"])

if __name__ == "__main__":
    unittest.main()

