"""Serve a fixed local dashboard and aggregate training evidence (no raw rows)."""
import json
from pathlib import Path

ROUTES={"/":("index.html","text/html; charset=utf-8"),
        "/dashboard.css":("dashboard.css","text/css; charset=utf-8"),
        "/dashboard.js":("dashboard.js","application/javascript; charset=utf-8")}

class Dashboard:
    def __init__(self,root,model):
        root=Path(root)
        self.assets={route:(content_type,(root/"dashboard"/filename).read_bytes())
                     for route,(filename,content_type) in ROUTES.items()}
        summary=json.loads((root/"results/actual_training_summary.json").read_text(encoding="utf-8"))
        if (summary["source_sha256"]!=model.doc["source_sha256"] or
            summary["training_records"]!=model.doc["training_rows"] or
            summary["independent_holdout_evaluated"] is not False):
            raise ValueError("dashboard evidence does not match bundled model")
        self.evidence=summary
        self.registry={"model":model.info,"params":model.doc["params"],"temperature":model.doc["temperature"],
                       "source_sha256":model.doc["source_sha256"],"training_sha256":model.doc["train_sha256"],
                       "protocol_id":model.doc["protocol_id"],"artifact_id":model.doc["artifact_id"],
                       "status":"provisional research candidate","independent_holdout_evaluated":False}
        self.warning="Training-only results describe the tuning procedure, not independent evaluation of the packaged candidate."

    def get(self,path):
        if path in self.assets:
            return self.assets[path]
        if path=="/research":
            data={"results":self.evidence,"registry":self.registry,"warning":self.warning}
            return "application/json; charset=utf-8",json.dumps(data,allow_nan=False).encode("utf-8")
        return None
