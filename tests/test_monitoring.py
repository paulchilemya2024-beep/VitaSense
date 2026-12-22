import json
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request,urlopen
from vitasense.api import local_authority,make_server
from vitasense.monitoring import ServiceMetrics

class Dummy:
    doc={"artifact_id":"fixture"}
    info={"status":"fixture"}

class MonitoringTests(unittest.TestCase):
    def test_authority(self):
        self.assertTrue(local_authority("127.0.0.1:8000","http://127.0.0.1:8000"))
        self.assertTrue(local_authority("localhost"))
        for h in ("evil.example","localhost.evil.example","localhost@evil.example","localhost/","127.0.0.1:99999","localhost:abc"):
            self.assertFalse(local_authority(h))
        self.assertFalse(local_authority("localhost:8000","http://evil.example"))
        self.assertFalse(local_authority("localhost:8000","http://localhost:9000"))
        self.assertFalse(local_authority("localhost:8000",fetch_site="cross-site"))

    def test_aggregate_metrics(self):
        m=ServiceMetrics()
        m.observe("/predict",200,.003)
        m.observe("/predict",422,.011)
        m.observe("/private-input-value",404,.001)
        m.reject_saturated()
        snap=m.snapshot()
        self.assertEqual(snap["requests"],3)
        self.assertEqual(snap["routes"]["/predict"]["requests"],2)
        self.assertEqual(snap["routes"]["/predict"]["errors"],1)
        self.assertEqual(snap["routes"]["/predict"]["mean_latency_ms"],7)
        self.assertEqual(sum(snap["routes"]["/predict"]["latency_bucket_counts"]),2)
        self.assertNotIn("/private-input-value",json.dumps(snap))
        self.assertEqual(snap["saturated_connections"],1)

    def test_actual_http_guard(self):
        server=make_server(Dummy(),0)
        t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
        base=f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(base+"/health") as r:
                self.assertEqual(r.status,200)
                self.assertEqual(r.headers["X-Frame-Options"],"DENY")
            for headers in ({"Host":"evil.example"},{"Origin":"http://evil.example"},{"Sec-Fetch-Site":"cross-site"}):
                with self.assertRaises(HTTPError) as e:
                    urlopen(Request(base+"/health",headers=headers),timeout=5)
                self.assertEqual(e.exception.code,403)
                e.exception.close()
            with urlopen(base+"/metrics") as r: m=json.load(r)
            self.assertEqual(m["requests"],4)
            self.assertEqual(m["status_groups"]["4xx"],3)
            with urlopen(base+"/metrics") as r: self.assertEqual(json.load(r)["requests"],4)
        finally:
            server.shutdown();server.server_close();t.join(timeout=5)
