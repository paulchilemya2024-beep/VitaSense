import json
import tempfile
import unittest
from pathlib import Path

from vitasense.benchmark import recommend, run_benchmark
from vitasense.data import prepare
from test_data import fixture, write_fixture


class BenchmarkTests(unittest.TestCase):
    def test_decision_rule(self):
        def r(name, f1, a, b):
            return {"strategy": name, "metrics": {"macro_f1": f1, "per_class": {
                "Night_Blindness": {"recall": a}, "Scurvy": {"recall": b}}}}
        self.assertEqual(recommend([r("high", .8, .4, .8), r("balanced", .6, .6, .6)]), "balanced")
        self.assertEqual(recommend([r("high", .8, .2, .8), r("worst", .5, .4, .4)]), "worst")
        with self.assertRaises(ValueError):
            recommend([])

    def test_aggregate_and_no_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/"fixture.csv"
            write_fixture(source, fixture())
            processed = root/"processed"
            prepare(source, processed)
            (processed/"test.csv").unlink()
            output = root/"benchmark"
            summary = run_benchmark(processed, output, engine="stdlib", candidate_limit=1)
            self.assertFalse(summary["holdout_evaluated"])
            self.assertEqual(summary["training_records"], 40)
            self.assertEqual({r["strategy"] for r in summary["records"]},
                             {"mixed_nb_macro_f1", "mixed_nb_minority_recall"})
            raw = (output/"aggregate.json").read_text()
            self.assertNotIn("row_id", raw)
            self.assertNotIn("validation_row_ids", raw)
            self.assertEqual(json.loads(raw), summary)
            self.assertTrue((output/"aggregate.md").exists())
            with self.assertRaises(FileExistsError):
                run_benchmark(processed, output, engine="stdlib")

if __name__ == "__main__":
    unittest.main()
