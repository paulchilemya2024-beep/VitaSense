"""Local content-addressed research registry and optional MLflow export."""
import argparse
import json
from datetime import datetime,timezone
from pathlib import Path

from .artifacts import build_artifact,read_artifact,restore_model
from .final_eval import sha,canonical


def register(processed,protocol,registry):
    root=Path(registry)
    artifact=build_artifact(processed,protocol)
    identifier=artifact["artifact_id"]
    path=root/"artifacts"/identifier/"model.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8"))!=artifact:
            raise ValueError("content-address collision or damaged artifact")
    else:
        with path.open("x",encoding="utf-8") as handle:
            json.dump(artifact,handle,indent=2,allow_nan=False)
    restore_model(artifact)
    run={"run_id":identifier,"created_utc":datetime.now(timezone.utc).isoformat(),
         "artifact_id":identifier,"artifact_path":f"artifacts/{identifier}/model.json",
         "protocol_id":artifact["protocol_id"],"tier":artifact["tier"],"family":artifact["family"],
         "training_rows":artifact["training_rows"],"source_sha256":artifact["source_sha256"],
         "params":artifact["params"],"temperature":artifact["temperature"],
         "holdout_evaluated":False,"status":"provisional_research_candidate"}
    record=root/"runs"/f"{identifier}.json"
    record.parent.mkdir(parents=True,exist_ok=True)
    if not record.exists():
        with record.open("x",encoding="utf-8") as handle:
            json.dump(run,handle,indent=2)
    return path


def list_runs(registry):
    root=Path(registry)/"runs"
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(root.glob("*.json"))]


def export_mlflow(artifact_path,tracking_dir):
    """Explicit local export, no network tracking URI or raw records."""
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError("Install optional requirements-mlops.txt before MLflow export") from exc
    model=read_artifact(artifact_path)
    tracking=Path(tracking_dir).resolve()
    tracking.mkdir(parents=True,exist_ok=True)
    mlflow.set_tracking_uri(tracking.as_uri())
    mlflow.set_experiment("VitaSense-research")
    with mlflow.start_run(run_name=model.doc["artifact_id"][:12]):
        mlflow.log_params(model.doc["params"])
        mlflow.log_params({"family":model.doc["family"],"tier":model.doc["tier"],
                           "training_rows":model.doc["training_rows"],"temperature":model.doc["temperature"]})
        mlflow.set_tags({"artifact_id":model.doc["artifact_id"],"protocol_id":model.doc["protocol_id"],
                         "holdout_evaluated":"false","status":"provisional_research_candidate"})
        mlflow.log_artifact(str(Path(artifact_path).resolve()))
        return mlflow.active_run().info.run_id


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="action",required=True)
    fit=subs.add_parser("train")
    fit.add_argument("--processed",default="data/processed")
    fit.add_argument("--protocol",required=True)
    fit.add_argument("--registry",default="registry")
    ls=subs.add_parser("list")
    ls.add_argument("--registry",default="registry")
    export=subs.add_parser("mlflow")
    export.add_argument("--artifact",required=True)
    export.add_argument("--tracking-dir",default="mlruns")
    a=parser.parse_args()
    if a.action=="train":
        path=register(a.processed,a.protocol,a.registry)
        print("Registered research candidate:",path)
        print("Independent holdout not evaluated.")
    elif a.action=="list":
        print(json.dumps(list_runs(a.registry),indent=2))
    else:
        print("MLflow run created:",export_mlflow(a.artifact,a.tracking_dir))

if __name__=="__main__":
    main()
