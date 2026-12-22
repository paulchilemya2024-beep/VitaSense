import tempfile
import unittest
from pathlib import Path
from test_data import fixture,write_fixture
from vitasense.data import prepare
from vitasense.final_eval import freeze_protocol
from vitasense.minority import candidates,choose_minority,run_minority
from vitasense.models import MixedNaiveBayes
from vitasense.schema import LABELS

class MinorityTests(unittest.TestCase):
    def test_constrained_selection(self):
        scores=[{"macro_f1":.75,"rare_recall":{"a":.2,"b":.8}},
                {"macro_f1":.70,"rare_recall":{"a":.56,"b":.6}},
                {"macro_f1":.69,"rare_recall":{"a":.7,"b":.7}}]
        self.assertEqual(choose_minority(scores,.55),1)
        self.assertEqual(choose_minority(scores,.8),2)
        self.assertEqual(len(candidates()),12)
    def test_rare_prior_adjustment(self):
        y=list(LABELS)
        x=[{"age":20+i} for i in range(len(y))]
        base=MixedNaiveBayes(["age"],prior_power=0).fit(x,y)
        rare=MixedNaiveBayes(["age"],prior_power=0,rare_multiplier=2).fit(x,y)
        self.assertAlmostEqual(sum(rare.prior.values()),1)
        self.assertGreater(rare.prior["Scurvy"],base.prior["Scurvy"])
        self.assertGreater(rare.prior["Night_Blindness"],base.prior["Night_Blindness"])
    def test_nested_fixture_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            src=root/"src.csv";write_fixture(src,fixture())
            processed=root/"processed";prepare(src,processed)
            (processed/"test.csv").unlink()
            r=run_minority(processed,root/"report",outer_folds=3,inner_folds=2)
            self.assertFalse(r["metadata"]["holdout_evaluated"])
            self.assertEqual(set(r["summary"]),{"fixed_balanced","macro_f1","minority_recall"})
            self.assertTrue(all(len(f["candidate_scores"])==12 for f in r["fold_details"]))
            self.assertEqual(sum(v["support"] for v in r["summary"]["minority_recall"]["per_class"].values()),40)
            frozen=freeze_protocol(processed,root/"frozen",tier="symptoms",folds=3,
                calibration_folds=2,tuning_report=root/"report/minority_tuning_report.json",
                minority_objective=True)
            self.assertEqual(frozen["selection_policy"],"minority_recall")
            self.assertFalse(frozen["independent_holdout_evaluated"])
            self.assertFalse((processed/"holdout_receipt.json").exists())

