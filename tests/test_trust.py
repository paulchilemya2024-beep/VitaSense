import csv
import importlib.util
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_data import fixture,write_fixture
from vitasense.analysis import subgroup_metrics,error_pairs
from vitasense.calibration import probabilities,fit_temperature,calibration_metrics,coverage_curve
from vitasense.cv import load_training,stratified_folds
from vitasense.data import prepare
from vitasense.metrics import evaluate
from vitasense.models import MixedNaiveBayes
from vitasense.schema import LABELS,TARGET
from vitasense.trust import calibration_oof,run_trust
from vitasense.tuning import run_tuning

class TrustTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        source=self.root/"data.csv"
        write_fixture(source,fixture())
        self.processed=self.root/"processed"
        prepare(source,self.processed)

    def test_probability_stability_and_order(self):
        p=probabilities([10000,9999,-10000],2)
        self.assertAlmostEqual(sum(p),1)
        self.assertGreater(p[0],p[1])
        self.assertGreater(p[1],p[2])
        with self.assertRaises(ValueError):
            probabilities([1,2],0)

    def test_calibration_grid_includes_identity(self):
        y=[LABELS[0],LABELS[1],LABELS[0]]
        logits=[[10,0,0,0,0],[10,0,0,0,0],[10,0,0,0,0]]
        fitted=fit_temperature(logits,y)
        self.assertLessEqual(fitted["calibration_log_loss"],fitted["uncalibrated_log_loss"]+1e-12)
        self.assertGreater(fitted["temperature"],1)
        m=calibration_metrics(y,[[1,0,0,0,0],[0,1,0,0,0],[1,0,0,0,0]])
        self.assertEqual(m["top_label_ece"],0)
        self.assertEqual(m["multiclass_brier_sum"],0)
        self.assertAlmostEqual(m["multiclass_log_loss"],0)

    def test_coverage_curve(self):
        p=[[.8,.2,0,0,0],[.6,.4,0,0,0]]
        curve=coverage_curve([LABELS[0],LABELS[1]],p,thresholds=(0,.7,.9))
        self.assertEqual(curve[0]["accepted_accuracy"],.5)
        self.assertEqual(curve[1]["coverage"],.5)
        self.assertEqual(curve[1]["accepted_accuracy"],1)
        self.assertIsNone(curve[2]["accepted_accuracy"])

    def test_exact_nb_log_odds(self):
        features=("age","diet_type")
        x=[{"age":20,"diet_type":"Vegan"},{"age":22,"diet_type":"Vegan"},
           {"age":40,"diet_type":"Omnivore"},{"age":42,"diet_type":"Omnivore"}]
        m=MixedNaiveBayes(features).fit(x,["a","a","b","b"])
        scores=m.log_scores(x[:1])[0]
        detail=m.explain_pair(x[0],"a","b")
        self.assertAlmostEqual(detail["total_log_odds"],scores[0]-scores[1],places=8)
        self.assertAlmostEqual(detail["prior_log_odds"]+sum(detail["feature_log_odds"].values()),
                               detail["total_log_odds"])

    def test_small_subgroup_suppression_and_errors(self):
        rows,_=load_training(self.processed)
        y=[r[TARGET] for r in rows]
        pred=[LABELS[0]]*len(y)
        groups=subgroup_metrics(rows,y,pred,min_group=100,min_class=10)
        self.assertTrue(all(g["suppressed"] and "accuracy" not in g for g in groups))
        groups=subgroup_metrics(rows,y,pred,min_group=1,min_class=100)
        self.assertTrue(all(g["balanced_accuracy"] is None for g in groups))
        self.assertEqual(sum(e["count"] for e in error_pairs(evaluate(y,pred))),32)

    def test_calibration_never_uses_outer_validation(self):
        rows,_=load_training(self.processed)
        y=[r[TARGET] for r in rows]
        x=[{"age":r["age"]} for r in rows]
        tr,va=stratified_folds(y,5)[0]
        allowed={x[i]["age"] for i in tr}
        observed=[]
        class Spy:
            classes=list(LABELS)
            def fit(self,x,y):
                self.fit_ages={r["age"] for r in x}
                assert self.fit_ages<=allowed
            def log_scores(self,x):
                vals={r["age"] for r in x}
                assert vals<=allowed and not vals & self.fit_ages
                observed.extend(vals)
                return [[0.0]*len(LABELS) for _ in x]
        with patch("vitasense.trust.build_model",side_effect=lambda *args:Spy()):
            calibration_oof(x,y,tr,["age"],"mixed_nb",{},3,42,None)
        self.assertEqual(set(observed),allowed)
        self.assertEqual(len(observed),len(tr))

    def test_end_to_end_tuned_calibration_without_holdout(self):
        tune=self.root/"tuned"
        run_tuning(self.processed,tune,tiers=["symptoms"],candidate_limit=2)
        (self.processed/"test.csv").unlink()
        out=self.root/"trust"
        report=run_trust(self.processed,out,tuning_report=tune/"nested_report.json",min_group=2,min_class=2)
        self.assertFalse(report["metadata"]["holdout_evaluated"])
        self.assertEqual(len(report["fold_calibration"]),5)
        self.assertEqual(len(report["nb_local_contrast_examples"]),10)
        self.assertEqual(len(report["nb_global_contrast_importance"]),19)
        with (out/"oof_probabilities.csv").open(newline="") as handle:
            p=list(csv.DictReader(handle))
        self.assertEqual(len(p),40)
        self.assertEqual(len({r["row_id"] for r in p}),40)
        for r in p:
            self.assertAlmostEqual(sum(float(r[f"calibrated_{c}"]) for c in LABELS),1.0)
            self.assertAlmostEqual(sum(float(r[f"raw_{c}"]) for c in LABELS),1.0)
        with self.assertRaises(FileExistsError):
            run_trust(self.processed,out)
        with self.assertRaisesRegex(ValueError,"does not match"):
            run_trust(self.processed,self.root/"mismatch",seed=9,tuning_report=tune/"nested_report.json")

    @unittest.skipUnless(all(importlib.util.find_spec(k) for k in ("numpy","shap")),
                         "optional SHAP dependencies unavailable")
    def test_shap_integrated(self):
        report=run_trust(self.processed,self.root/"shap",tier="lifestyle",use_shap=True)
        self.assertEqual(report["shap_sample_count"],10)
        self.assertEqual(len(report["shap_global_importance"]),10)
        self.assertTrue(all(abs(r["additivity_residual"])<1e-5 for r in report["shap_samples"]))

    @unittest.skipUnless(all(importlib.util.find_spec(k) for k in ("numpy","pandas","sklearn","xgboost","catboost")),
                         "optional advanced ML dependencies unavailable")
    def test_advanced_calibration(self):
        for family in ("xgboost","catboost"):
            result=run_trust(self.processed,self.root/family,tier="lifestyle",family=family,
                             folds=3,calibration_folds=2)
            self.assertFalse(result["metadata"]["holdout_evaluated"])
            self.assertEqual(result["nb_global_contrast_importance"],[])

if __name__=="__main__":
    unittest.main()
