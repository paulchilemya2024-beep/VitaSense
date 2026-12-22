import json
import tempfile
import unittest
from pathlib import Path

from test_data import fixture,write_fixture
from vitasense.data import prepare
from vitasense.final_eval import freeze_protocol,evaluate_holdout
from vitasense.tuning import run_tuning

class FinalEvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.source=self.root/"input.csv"
        write_fixture(self.source,fixture())
        self.processed=self.root/"processed"
        prepare(self.source,self.processed)
        self.frozen=self.root/"freeze"

    def freeze(self):
        return freeze_protocol(self.processed,self.frozen,tier="lifestyle",folds=3,calibration_folds=2)

    def test_freeze_without_test_file(self):
        (self.processed/"test.csv").unlink()
        p=self.freeze()
        self.assertFalse(p["independent_holdout_evaluated"])
        self.assertEqual(len(p["protocol_id"]),64)
        self.assertFalse((self.processed/"holdout_receipt.json").exists())
        with self.assertRaises(FileExistsError):
            self.freeze()

    def test_confirm_and_one_time_holdout(self):
        p=self.freeze()
        pfile=self.frozen/"protocol.json"
        out=self.root/"evaluation"
        with self.assertRaisesRegex(ValueError,"exact frozen"):
            evaluate_holdout(self.processed,self.source,pfile,out,"wrong")
        self.assertFalse((self.processed/"holdout_receipt.json").exists())
        result=evaluate_holdout(self.processed,self.source,pfile,out,p["protocol_id"])
        self.assertEqual(result["heldout_records"],10)
        self.assertEqual(result["training_records"],40)
        self.assertTrue(result["independent_holdout_evaluated"])
        receipt=json.loads((self.processed/"holdout_receipt.json").read_text())
        self.assertEqual(receipt["state"],"completed")
        with self.assertRaises(FileExistsError):
            evaluate_holdout(self.processed,self.source,pfile,self.root/"new_out",p["protocol_id"])
        with self.assertRaises(FileExistsError):
            freeze_protocol(self.processed,self.root/"new_freeze",tier="lifestyle")

    def test_protocol_tamper(self):
        p=self.freeze()
        path=self.frozen/"protocol.json"
        p["temperature"]=2.123
        path.write_text(json.dumps(p))
        with self.assertRaisesRegex(ValueError,"integrity"):
            evaluate_holdout(self.processed,self.source,path,self.root/"result",p["protocol_id"])
        self.assertFalse((self.processed/"holdout_receipt.json").exists())

    def test_source_fingerprint_guard(self):
        p=self.freeze()
        self.source.write_bytes(self.source.read_bytes()+b"\n")
        with self.assertRaisesRegex(ValueError,"source fingerprint"):
            evaluate_holdout(self.processed,self.source,self.frozen/"protocol.json",self.root/"result",p["protocol_id"])
        self.assertFalse((self.processed/"holdout_receipt.json").exists())

    def test_modified_training_rows_rejected_after_claim(self):
        path=self.processed/"train.csv"
        lines=path.read_text().splitlines()
        cols=lines[0].split(",")
        vals=lines[1].split(",")
        vals[cols.index("age")]="999"
        lines[1]=",".join(vals)
        path.write_text("\n".join(lines)+"\n")
        p=self.freeze()
        with self.assertRaisesRegex(ValueError,"differs from original"):
            evaluate_holdout(self.processed,self.source,self.frozen/"protocol.json",self.root/"result",p["protocol_id"])
        receipt=json.loads((self.processed/"holdout_receipt.json").read_text())
        self.assertEqual(receipt["state"],"failed_after_claim")

    def test_auto_select_matching_nested_report(self):
        tuning=self.root/"nested"
        run_tuning(self.processed,tuning,tiers=["lifestyle"],outer_folds=3,inner_folds=2,candidate_limit=2)
        p=freeze_protocol(self.processed,self.frozen,tier="lifestyle",family="auto",folds=3,
                          calibration_folds=2,tuning_report=tuning/"nested_report.json")
        self.assertEqual(p["family"],"mixed_nb")
        self.assertEqual(len(p["candidate_results"]),2)
        self.assertTrue(p["selection_evidence"])

if __name__=="__main__":
    unittest.main()
