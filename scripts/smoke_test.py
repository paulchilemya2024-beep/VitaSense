"""Offline release smoke test and synthetic loopback latency check."""
import json
import platform
import statistics
import sys
import threading
import time
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.error import HTTPError

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from vitasense.artifacts import read_artifact
from vitasense.api import make_server
from vitasense.dashboard import Dashboard
from vitasense.final_eval import code_hash


def main():
    model=read_artifact(ROOT/"models/research_candidate.json")
    protocol=json.loads((ROOT/"models/provisional_protocol.json").read_text(encoding="utf-8"))
    assert protocol["package_code_sha256"]==code_hash()
    assert model.doc["protocol_id"]==protocol["protocol_id"]
    dashboard=Dashboard(ROOT,model)
    server=make_server(model,0,dashboard)
    thread=threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    base=f"http://127.0.0.1:{server.server_port}"
    def fetch(path):
        with urlopen(base+path,timeout=5) as r:
            assert r.status==200
            return r.read()
    try:
        for route in ("/","/dashboard.js","/dashboard.css","/health","/model","/schema","/research"):
            if not fetch(route): raise RuntimeError(f"empty {route}")
        example=json.loads(fetch("/schema"))["example"]
        payload=json.dumps(example).encode()
        expected=model.predict(example["features"])
        elapsed=[]
        for _ in range(30):
            start=time.perf_counter()
            req=Request(base+"/predict",data=payload,headers={"Content-Type":"application/json"})
            with urlopen(req,timeout=5) as r: output=json.load(r)
            assert output==expected
            elapsed.append((time.perf_counter()-start)*1000)
        try:
            urlopen(Request(base+"/health",headers={"Host":"untrusted.example"}),timeout=5)
            raise AssertionError("unexpected external authority accepted")
        except HTTPError as exc:
            assert exc.code==403;exc.close()
        metrics=json.loads(fetch("/metrics"))
        assert metrics["routes"]["/predict"]["success"]==30
        assert "untrusted.example" not in json.dumps(metrics)
        print(json.dumps({"artifact_id":model.doc["artifact_id"],"python":platform.python_version(),
                          "trained_rows":model.doc["training_rows"],"holdout_evaluated":False,
                          "synthetic_requests":30,"prediction_parity":True,
                          "median_loopback_latency_ms":round(statistics.median(elapsed),3),
                          "p95_loopback_latency_ms":round(sorted(elapsed)[28],3),
                          "monitoring_verified":True,"external_authority_rejected":True},indent=2))
    finally:
        server.shutdown();server.server_close();thread.join(timeout=5)

if __name__=="__main__":
    main()
