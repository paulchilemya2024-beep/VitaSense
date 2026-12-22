"""Freeze a final research evaluation protocol; explicitly unlock the test once."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

from . import __version__
from .advanced_models import candidate_space, build_model, make_advanced_factory
from .analysis import error_pairs, subgroup_metrics
from .calibration import probabilities, calibration_metrics, coverage_curve
from .cv import load_training, stratified_folds
from .data import load_dataset, stratified_split, class_counts
from .metrics import evaluate
from .schema import TIERS,TARGET,LABELS,EXCLUDED,SECONDARY_TARGET
from .trust import calibration_oof
from .tuning import search_inner


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(document):
    return json.dumps(document,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()


def code_hash():
    root=Path(__file__).parent
    return sha(canonical({p.name:sha(p.read_bytes()) for p in sorted(root.glob("*.py"))}))


def validate_tuning(path,hashes,rows,tier,seed,folds):
    doc=json.loads(Path(path).read_text(encoding="utf-8"))
    m=doc["metadata"]
    y=[r[TARGET] for r in rows]
    ids=[r["row_id"] for r in rows]
    fold_ids=[{"fold":f,"validation_row_ids":[ids[i] for i in va]}
              for f,(_,va) in enumerate(stratified_folds(y,folds,seed))]
    if (any(m.get(k)!=v for k,v in hashes.items()) or m.get("holdout_evaluated") is not False
        or m.get("seed")!=seed or m.get("outer_folds")!=folds
        or m.get("feature_tiers",{}).get(tier)!=list(TIERS[tier])
        or doc.get("fold_validation_ids")!=fold_ids):
        raise ValueError("tuning report does not match locked training data and folds")
    choices=[r for r in doc["experiments"] if r["tier"]==tier]
    if not choices:
        raise ValueError("tier not included in tuning report")
    return doc,choices


def freeze_protocol(processed,output,tier="symptoms",family="mixed_nb",seed=42,
                    folds=5,calibration_folds=3,tuning_report=None,progress=None,minority_objective=False):
    if tier not in TIERS or family not in ("mixed_nb","xgboost","catboost","auto"):
        raise ValueError("unknown tier or model family")
    out=Path(output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refusing to overwrite frozen plan: {out}")
    if (Path(processed)/"holdout_receipt.json").exists():
        raise FileExistsError("holdout already claimed in this processed directory; do not retune")
    rows,hashes=load_training(processed)
    features=TIERS[tier]
    if set(features)&set(EXCLUDED):
        raise ValueError("forbidden feature")
    y=[r[TARGET] for r in rows]
    x=[{k:r[k] for k in features} for r in rows]
    evidence=None
    tune=None
    if tuning_report:
        tune,choices=validate_tuning(tuning_report,hashes,rows,tier,seed,folds)
        if family=="auto":
            winner=min(choices,key=lambda r:(-r["pooled_outer_oof"]["macro_f1"],r["family"]))
            family=winner["family"]
        matches=[r for r in choices if r["family"]==family]
        if len(matches)!=1:
            raise ValueError("selected family not present in tuning report")
        evidence={"report_sha256":sha(Path(tuning_report).read_bytes()),
                  "outer_oof":matches[0]["pooled_outer_oof"],
                  "selection_scope":"chosen tier; training-only nested outer OOF"}
    elif family=="auto":
        raise ValueError("auto selection requires a matching nested tuning report")
    engine="stdlib" if family=="mixed_nb" else "advanced"
    all_candidates=candidate_space(engine)[family]
    if family=="mixed_nb":
        from .minority import candidates as rare_candidates
        all_candidates=all_candidates+rare_candidates()
    if minority_objective and (family!="mixed_nb" or tune is None or tune["metadata"].get("selection_policy")!="minority_recall"):
        raise ValueError("minority objective requires matching minority tuning report")
    candidates=(tune["metadata"]["candidate_space"][family] if tune else candidate_space(engine)[family])
    if not candidates or any(p not in all_candidates for p in candidates):
        raise ValueError("unsupported candidate space in tuning report")
    factory=make_advanced_factory() if engine=="advanced" else None
    if progress:
        progress(f"Selecting final {family} hyperparameters on all {len(rows)} training rows")
    search,best=search_inner(family,candidates,features,x,y,list(range(len(rows))),folds,seed+3000,factory)
    if minority_objective:
        from .minority import choose_minority
        best=choose_minority(search,tune["metadata"]["minimum_inner_recall"])
    params=candidates[best]
    calibration=calibration_oof(x,y,list(range(len(rows))),features,family,params,
                                calibration_folds,seed+4000,factory)
    versions={k:importlib.metadata.version(k) for k in ("numpy","pandas","scikit-learn","xgboost","catboost")} if engine=="advanced" else {}
    body={"package_versions":versions,"schema_version":1,"project_version":__version__,"python_version":platform.python_version(),
          "package_code_sha256":code_hash(),"tier":tier,"family":family,
          "features":list(features),"seed":seed,"selection_folds":folds,
          "calibration_folds":calibration_folds,"candidate_results":search,
          "selected_params":params,"temperature":calibration["temperature"],
          "calibration_fit":calibration,"training_records":len(rows),
          "temperature_fit_is_training_only":True,"independent_holdout_evaluated":False,
          "selection_evidence":evidence,"primary_metric":"macro_f1",
          "selection_policy":"minority_recall" if minority_objective else "macro_f1",
          "minimum_inner_recall":tune["metadata"]["minimum_inner_recall"] if minority_objective else None,
          "secondary_metrics":["balanced_accuracy","accuracy","weighted_f1","per_class",
                               "multiclass_log_loss","multiclass_brier_sum","top_label_ece"],
          "group_min_support":30,"class_min_support":10,"coverage_thresholds":[0,.4,.6,.8,.9,.95],
          "model_fit_seed":seed+5000,**hashes}
    protocol={"protocol_id":sha(canonical(body)),**body}
    out.mkdir(parents=True,exist_ok=True)
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n",encoding="utf-8")
    return protocol


def verify_protocol(path,hashes):
    obj=json.loads(Path(path).read_text(encoding="utf-8"))
    body={k:v for k,v in obj.items() if k!="protocol_id"}
    if obj.get("protocol_id")!=sha(canonical(body)):
        raise ValueError("protocol integrity check failed")
    if obj.get("schema_version")!=1 or obj.get("package_code_sha256")!=code_hash():
        raise ValueError("frozen protocol code version differs")
    if obj.get("python_version")!=platform.python_version() or any(importlib.metadata.version(k)!=v for k,v in obj.get("package_versions",{}).items()):
        raise ValueError("runtime versions differ from frozen protocol")
    if any(obj.get(k)!=v for k,v in hashes.items()):
        raise ValueError("frozen protocol does not match training data")
    if obj.get("features")!=list(TIERS[obj["tier"]]) or set(obj["features"])&set(EXCLUDED):
        raise ValueError("invalid frozen feature list")
    if obj.get("independent_holdout_evaluated") is not False:
        raise ValueError("protocol is not a pre-evaluation freeze")
    return obj


def verify_raw_partition(raw_rows,raw_digest,manifest,train_rows,hashes):
    if raw_digest!=hashes["source_sha256"]:
        raise ValueError("the original source bytes differ from the locked split")
    tr,te=stratified_split(raw_rows,manifest["test_fraction"],manifest["seed"])
    if tr!=manifest["train_ids"] or te!=manifest["test_ids"]:
        raise ValueError("locked split does not match original source and seed")
    for train in train_rows:
        raw=raw_rows[train["row_id"]]
        if any(raw[k]!=v for k,v in train.items()):
            raise ValueError(f"processed training row {train['row_id']} differs from original")
    test=[raw_rows[i] for i in te]
    if class_counts(test)!=manifest["test_class_counts"]:
        raise ValueError("test class counts do not match manifest")
    return test


def evaluate_holdout(processed,source,protocol_path,output,confirm):
    root=Path(processed)
    receipt=root/"holdout_receipt.json"
    if receipt.exists():
        raise FileExistsError("holdout has already been claimed in this directory; inspect its receipt")
    out=Path(output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("evaluation output already exists")
    training,hashes=load_training(processed)
    protocol=verify_protocol(protocol_path,hashes)
    if confirm!=protocol["protocol_id"]:
        raise ValueError("confirmation must be the exact frozen protocol ID")
    # Before opening the source to parse rows, check its exact bytes only.
    if sha(Path(source).read_bytes())!=hashes["source_sha256"]:
        raise ValueError("source fingerprint mismatch; holdout not claimed")
    manifest=json.loads((root/"split_manifest.json").read_text(encoding="utf-8"))
    family=protocol["family"]
    features=protocol["features"]
    factory=make_advanced_factory() if family!="mixed_nb" else None
    model=build_model(family,features,protocol["selected_params"],protocol["model_fit_seed"],factory)
    model.fit([{k:r[k] for k in features} for r in training],[r[TARGET] for r in training])
    if list(model.classes)!=list(LABELS):
        raise RuntimeError("unexpected class order; holdout not claimed")
    # Exclusive receipt PRECEDES parsing and scoring held-out rows. If scoring
    # fails afterward, it stays claimed, preventing an accidental second look.
    claim={"protocol_id":protocol["protocol_id"],"state":"claimed_in_progress",
           "source_sha256":hashes["source_sha256"],"output":str(out.resolve())}
    with receipt.open("x",encoding="utf-8") as handle:
        json.dump(claim,handle,indent=2)
    try:
        raw,digest=load_dataset(source)
        test=verify_raw_partition(raw,digest,manifest,training,hashes)
        x=[{k:r[k] for k in features} for r in test]
        y=[r[TARGET] for r in test]
        logits=model.log_scores(x)
        if len(logits)!=len(y):
            raise RuntimeError("wrong prediction count")
        probs=[probabilities(s,protocol["temperature"]) for s in logits]
        raw_prob=[probabilities(s) for s in logits]
        pred=[LABELS[max(range(len(p)),key=lambda j:(p[j],-j))] for p in probs]
        metric=evaluate(y,pred)
        report={"protocol_id":protocol["protocol_id"],"data_sha256":digest,
                "tier":protocol["tier"],"family":family,"heldout_records":len(test),
                "training_records":len(training),"independent_holdout_evaluated":True,
                "selected_params":protocol["selected_params"],"temperature":protocol["temperature"],
                "classification":metric,"raw_calibration":calibration_metrics(y,raw_prob),
                "calibrated":calibration_metrics(y,probs),
                "coverage_curve":coverage_curve(y,probs,thresholds=protocol["coverage_thresholds"]),
                "subgroups":subgroup_metrics(test,y,pred,protocol["group_min_support"],protocol["class_min_support"]),
                "error_pairs":error_pairs(metric),"clinical_validity_established":False}
        out.mkdir(parents=True,exist_ok=True)
        (out/"holdout_report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
        lines=["# VitaSense — Independent holdout evaluation","",
               f"Frozen protocol: {protocol['protocol_id']}",
               f"Model: {family}; tier: {protocol['tier']}; holdout N={len(test)}.",
               "Educational research only; no clinical validity established.","",
               f"- Macro F1: {metric['macro_f1']:.4f}",
               f"- Balanced accuracy: {metric['balanced_accuracy']:.4f}",
               f"- Accuracy: {metric['accuracy']:.4f}","",
               "| Label | Precision | Recall | F1 | Support |","|---|---:|---:|---:|---:|"]
        for label,item in metric["per_class"].items():
            lines.append(f"| {label} | {item['precision']:.3f} | {item['recall']:.3f} | {item['f1']:.3f} | {item['support']} |")
        lines+=["","Do not tune, select models or change confidence thresholds using these results.",
                "Future model development requires a new independent validation dataset."]
        (out/"holdout_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
        claim.update(state="completed",report_sha256=sha((out/"holdout_report.json").read_bytes()))
        receipt.write_text(json.dumps(claim,indent=2)+"\n",encoding="utf-8")
        return report
    except Exception:
        claim["state"]="failed_after_claim"
        receipt.write_text(json.dumps(claim,indent=2)+"\n",encoding="utf-8")
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    freeze=sub.add_parser("freeze")
    freeze.add_argument("--processed",default="data/processed")
    freeze.add_argument("--output",default="reports/frozen")
    freeze.add_argument("--tier",choices=tuple(TIERS),default="symptoms")
    freeze.add_argument("--family",choices=("mixed_nb","xgboost","catboost","auto"),default="mixed_nb")
    freeze.add_argument("--seed",type=int,default=42)
    freeze.add_argument("--folds",type=int,default=5)
    freeze.add_argument("--calibration-folds",type=int,default=3)
    freeze.add_argument("--tuning-report")
    freeze.add_argument("--minority-objective",action="store_true")
    evaluate_parser=sub.add_parser("evaluate")
    evaluate_parser.add_argument("--processed",default="data/processed")
    evaluate_parser.add_argument("--source",default="data/raw/vitamin_deficiency_disease_dataset_20260123.csv")
    evaluate_parser.add_argument("--protocol",default="reports/frozen/protocol.json")
    evaluate_parser.add_argument("--output",default="reports/holdout")
    evaluate_parser.add_argument("--confirm-holdout",required=True)
    a=parser.parse_args()
    if a.action=="freeze":
        p=freeze_protocol(a.processed,a.output,a.tier,a.family,a.seed,a.folds,a.calibration_folds,a.tuning_report,print,a.minority_objective)
        print("Protocol ID:",p["protocol_id"])
        print("Frozen without independent holdout evaluation.")
    else:
        result=evaluate_holdout(a.processed,a.source,a.protocol,a.output,a.confirm_holdout)
        print("Holdout evaluated once. Macro F1:",result["classification"]["macro_f1"])

if __name__=="__main__":
    main()


