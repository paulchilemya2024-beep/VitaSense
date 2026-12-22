import importlib.util
import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import urlopen,Request

from test_data import fixture,write_fixture
from vitasense.api import dispatch,make_server,create_app,LIMIT
from vitasense.artifacts import read_artifact,restore_model
from vitasense.calibration import probabilities
from vitasense.cv import load_training
from vitasense.data import prepare
from vitasense.final_eval import freeze_protocol
from vitasense.models import MixedNaiveBayes
from vitasense.registry import register,list_runs,export_mlflow
from vitasense.schema import TARGET

class ServingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root=Path(cls.tmp.name)
        raw=cls.root/"fixture.csv"
        write_fixture(raw,fixture())
        cls.processed=cls.root/"processed"
        prepare(raw,cls.processed)
        (cls.processed/"test.csv").unlink()
        cls.plan=freeze_protocol(cls.processed,cls.root/"freeze",tier="symptoms",folds=3,calibration_folds=2)
        cls.protocol=cls.root/"freeze/protocol.json"
        cls.registry=cls.root/"registry"
        cls.path=register(cls.processed,cls.protocol,cls.registry)
        cls.model=read_artifact(cls.path)

    def test_registry_idempotent_and_portable(self):
        again=register(self.processed,self.protocol,self.registry)
        self.assertEqual(again,self.path)
        self.assertEqual(len(list_runs(self.registry)),1)
        self.assertFalse((self.processed/"holdout_receipt.json").exists())
        self.assertFalse(self.model.info["holdout_evaluated"])

    def test_serialization_prediction_parity(self):
        rows,_=load_training(self.processed)
        features=self.plan["features"]
        fit=MixedNaiveBayes(features,**self.plan["selected_params"])
        fit.fit([{k:r[k] for k in features} for r in rows],[r[TARGET] for r in rows])
        example=self.model.example()
        before=probabilities(fit.log_scores([example])[0],self.plan["temperature"])
        after=list(self.model.predict(example)["dataset_label_probabilities"].values())
        for a,b in zip(before,after):
            self.assertAlmostEqual(a,b,places=12)

    def test_artifact_tamper_rejected(self):
        doc=json.loads(self.path.read_text())
        doc["temperature"]=33
        with self.assertRaisesRegex(ValueError,"integrity"):
            restore_model(doc)

    def test_request_validation(self):
        example=self.model.example()
        payload=lambda x:json.dumps({"features":x}).encode()
        self.assertEqual(dispatch(self.model,"POST","/predict",payload(example))[0],200)
        self.assertEqual(dispatch(self.model,"POST","/predict",payload({**example,"disease_diagnosis":"Healthy"}))[0],422)
        self.assertEqual(dispatch(self.model,"POST","/predict",payload({**example,"age":True}))[0],422)
        self.assertEqual(dispatch(self.model,"POST","/predict",payload({**example,"age":10000}))[0],422)
        self.assertEqual(dispatch(self.model,"POST","/predict",payload({**example,"bmi":float("nan")}))[0],400)
        self.assertEqual(dispatch(self.model,"POST","/predict",b'{"features":{},"features":{}}')[0],400)
        self.assertEqual(dispatch(self.model,"POST","/predict",b"x"*(LIMIT+1))[0],413)
        self.assertEqual(dispatch(self.model,"GET","/missing")[0],404)

    def test_prediction_probability_and_notice(self):
        p=self.model.predict(self.model.example())
        self.assertAlmostEqual(sum(p["dataset_label_probabilities"].values()),1)
        self.assertIn("Not a medical diagnosis",p["notice"])
        self.assertEqual(p["artifact_id"],self.model.doc["artifact_id"])
        e=p["explanation"]
        self.assertAlmostEqual(e["prior_log_odds"]+sum(e["feature_log_odds"].values()),e["total_log_odds"])

    def test_actual_loopback_http(self):
        server=make_server(self.model,0)
        worker=threading.Thread(target=server.serve_forever,daemon=True)
        worker.start()
        base=f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(base+"/health",timeout=5) as response:
                self.assertEqual(json.load(response)["status"],"ready")
            with urlopen(base+"/schema",timeout=5) as response:
                sample=json.load(response)["example"]
            request=Request(base+"/predict",data=json.dumps(sample).encode(),headers={"Content-Type":"application/json"})
            with urlopen(request,timeout=5) as response:
                result=json.load(response)
                self.assertAlmostEqual(sum(result["dataset_label_probabilities"].values()),1)
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=5)

    @unittest.skipUnless(all(importlib.util.find_spec(k) for k in ("fastapi","httpx")),
                         "optional FastAPI dependencies unavailable")
    def test_fastapi(self):
        from fastapi.testclient import TestClient
        client=TestClient(create_app(self.model),base_url="http://localhost")
        self.assertEqual(client.get("/health").status_code,200)
        self.assertEqual(client.post("/predict",json={"features":self.model.example()}).status_code,200)
        self.assertEqual(client.post("/predict",json={}).status_code,422)

    @unittest.skipUnless(importlib.util.find_spec("mlflow"),"optional MLflow unavailable")
    def test_mlflow(self):
        self.assertTrue(export_mlflow(self.path,self.root/"mlflow"))

if __name__=="__main__":
    unittest.main()

