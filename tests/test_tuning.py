import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_data import fixture, write_fixture
from vitasense.advanced_models import class_weights, candidate_space
from vitasense.baseline import run_baselines
from vitasense.cv import load_training, stratified_folds
from vitasense.data import prepare
from vitasense.tuning import choose_candidate, run_tuning, search_inner
from vitasense.schema import TARGET

class TuningTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        source=self.root/"source.csv"
        write_fixture(source,fixture())
        self.processed=self.root/"processed"
        prepare(source,self.processed)

    def test_weights(self):
        y=["a"]*9+["b"]
        self.assertEqual(class_weights(y,0.0),[1.0]*10)
        w=class_weights(y,1.0)
        self.assertAlmostEqual(sum(w[:9]),w[-1])
        self.assertAlmostEqual(sum(w),len(y))
        self.assertGreater(class_weights(y,.5)[-1],1)

    def test_candidate_spaces(self):
        self.assertEqual(len(candidate_space("stdlib")["mixed_nb"]),8)
        self.assertEqual(sum(map(len,candidate_space("advanced").values())),16)
        with self.assertRaises(ValueError):
            candidate_space("invalid")

    def test_macro_f1_primary_rare_recall_tiebreaker(self):
        candidates=[
            {"macro_f1":0.6,"rare_recall":{"a":0.6,"b":0.6}},
            {"macro_f1":0.7,"rare_recall":{"a":0.1,"b":0.7}},
            {"macro_f1":0.7,"rare_recall":{"a":0.2,"b":0.3}},
        ]
        self.assertEqual(choose_candidate(candidates),2)

    def test_search_never_sees_outer_validation(self):
        rows,_=load_training(self.processed)
        x=[{"age":r["age"]} for r in rows]
        y=[r[TARGET] for r in rows]
        tr,va=stratified_folds(y,5,42)[0]
        allowed={x[i]["age"] for i in tr}
        banned={x[i]["age"] for i in va}
        observations=[]

        class Spy:
            def fit(self,x,y):
                self.train={r["age"] for r in x}
                self.label=y[0]
                self.assertions()
            def assertions(self):
                assert self.train <= allowed and not self.train & banned
            def predict(self,x):
                validation={r["age"] for r in x}
                assert validation <= allowed and not validation & banned
                assert not validation & self.train
                observations.append(validation)
                return [self.label]*len(x)

        with patch("vitasense.tuning.build_model",side_effect=lambda *args:Spy()):
            scores,best=search_inner("mixed_nb",[{}],["age"],x,y,tr,3,42,None)
        self.assertEqual(len(scores),1)
        self.assertEqual(best,0)
        self.assertEqual(set.union(*observations),allowed)

    def test_end_to_end_and_baseline_link(self):
        baseline_dir=self.root/"baseline"
        run_baselines(self.processed,baseline_dir,tiers=["lifestyle","labs"])
        (self.processed/"test.csv").unlink()
        out=self.root/"nested"
        report=run_tuning(self.processed,out,tiers=["lifestyle","labs"],candidate_limit=2,
                          baseline_report=baseline_dir/"report.json")
        self.assertFalse(report["metadata"]["holdout_evaluated"])
        self.assertEqual(len(report["experiments"]),2)
        self.assertEqual(len(report["baseline_comparison"]),2)
        for rec in report["experiments"]:
            self.assertEqual(len(rec["outer_selections"]),5)
            self.assertEqual(sum(v["support"] for v in rec["pooled_outer_oof"]["per_class"].values()),40)
            self.assertTrue(all(len(s["inner_candidates"])==2 for s in rec["outer_selections"]))
        with (out/"outer_oof_predictions.csv").open(newline="") as handle:
            predictions=list(csv.DictReader(handle))
        self.assertEqual(len(predictions),80)
        self.assertEqual(len({(r["tier"],r["family"],r["row_id"]) for r in predictions}),80)
        with self.assertRaises(FileExistsError):
            run_tuning(self.processed,out,tiers=["lifestyle"],candidate_limit=1)
        with self.assertRaisesRegex(ValueError,"does not match"):
            run_tuning(self.processed,self.root/"mismatch",tiers=["lifestyle"],candidate_limit=1,
                       seed=17,baseline_report=baseline_dir/"report.json")

    @unittest.skipUnless(all(importlib.util.find_spec(k) for k in ("numpy","pandas","sklearn","xgboost","catboost")),
                         "optional advanced ML dependencies unavailable")
    def test_advanced_integration(self):
        report=run_tuning(self.processed,self.root/"advanced",engine="advanced",
                          tiers=["lifestyle"],outer_folds=3,inner_folds=2,candidate_limit=1)
        self.assertEqual({r["family"] for r in report["experiments"]},{"mixed_nb","xgboost","catboost"})

if __name__=="__main__":
    unittest.main()
