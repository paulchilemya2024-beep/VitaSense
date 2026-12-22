"""Dashboard route and provenance tests using a tiny fixture workspace."""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen,Request

from vitasense.dashboard import Dashboard
from vitasense.api import make_server

class FakeModel:
    doc={"source_sha256":"fixture-hash","training_rows":10,"params":{"alpha":1},
         "temperature":1,"train_sha256":"fixture-train","protocol_id":"fixture-plan",
         "artifact_id":"fixture-model"}
    info={"family":"mixed_nb","training_rows":10,"holdout_evaluated":False}

class DashboardTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        (self.root/"dashboard").mkdir()
        (self.root/"results").mkdir()
        for name,content in [("index.html","<h1>Research</h1>"),("dashboard.css","body{}"),("dashboard.js","void 0;")]:
            (self.root/"dashboard"/name).write_text(content)
        self.summary={"source_sha256":"fixture-hash","training_records":10,"independent_holdout_evaluated":False}
        self.path=self.root/"results/actual_training_summary.json"
        self.path.write_text(json.dumps(self.summary))

    def test_fixed_assets_and_research(self):
        d=Dashboard(self.root,FakeModel())
        for route in ("/","/dashboard.css","/dashboard.js","/research"):
            self.assertIsNotNone(d.get(route))
        self.assertIsNone(d.get("/models/research_candidate.json"))
        self.assertIsNone(d.get("/../results/actual_training_summary.json"))
        data=json.loads(d.get("/research")[1])
        self.assertEqual(data["registry"]["artifact_id"],"fixture-model")
        self.assertFalse(data["results"]["independent_holdout_evaluated"])

    def test_evidence_mismatch(self):
        self.summary["source_sha256"]="different"
        self.path.write_text(json.dumps(self.summary))
        with self.assertRaisesRegex(ValueError,"does not match"):
            Dashboard(self.root,FakeModel())

    def test_holdout_result_not_accepted(self):
        self.summary["independent_holdout_evaluated"]=True
        self.path.write_text(json.dumps(self.summary))
        with self.assertRaisesRegex(ValueError,"does not match"):
            Dashboard(self.root,FakeModel())

    def test_local_http_routes(self):
        d=Dashboard(self.root,FakeModel())
        server=make_server(FakeModel(),0,d)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(base+"/",timeout=5) as r:
                self.assertIn(b"Research",r.read())
                self.assertIn("text/html",r.headers["Content-Type"])
                self.assertIn("default-src",r.headers["Content-Security-Policy"])
            with urlopen(base+"/research",timeout=5) as r:
                self.assertEqual(json.load(r)["results"]["training_records"],10)
            with self.assertRaises(HTTPError) as caught:
                urlopen(base+"/results/actual_training_summary.json",timeout=5)
            self.assertEqual(caught.exception.code,404)
        finally:
            server.shutdown();server.server_close();thread.join(timeout=5)

if __name__=="__main__":
    unittest.main()
