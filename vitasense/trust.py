"""Cross-fitted trustworthiness audit; never reads the independent held-out CSV."""
import argparse
import csv
import importlib.metadata
import json
import math
import platform
from pathlib import Path

from . import __version__
from .advanced_models import build_model, candidate_space, make_advanced_factory
from .analysis import error_pairs, subgroup_metrics
from .calibration import probabilities, fit_temperature, calibration_metrics, coverage_curve, entropy
from .cv import load_training, stratified_folds
from .metrics import evaluate
from .schema import LABELS, TARGET, TIERS, EXCLUDED
from .shap_tools import shap_fold


def selected_params(path, hashes, fold_ids, seed, folds, tier, family):
    candidates=candidate_space("stdlib" if family=="mixed_nb" else "advanced")[family]
    if family=="mixed_nb":
        from .minority import candidates as rare_candidates
        candidates=candidates+rare_candidates()
    if not path:
        default={"alpha":1.0,"prior_power":0.0,"var_smoothing":1e-9} if family=="mixed_nb" else candidates[0]
        return [default.copy() for _ in range(folds)]
    report=json.loads(Path(path).read_text(encoding="utf-8"))
    meta=report["metadata"]
    if (any(meta.get(k)!=v for k,v in hashes.items())
        or meta.get("seed")!=seed or meta.get("outer_folds")!=folds
        or meta.get("holdout_evaluated") is not False or report.get("fold_validation_ids")!=fold_ids
        or meta.get("feature_tiers",{}).get(tier)!=list(TIERS[tier])):
        raise ValueError("tuning report does not match training data, tier and outer folds")
    matches=[r for r in report["experiments"] if r["tier"]==tier and r["family"]==family]
    if len(matches)!=1:
        raise ValueError("tuning report does not contain requested tier and model family")
    selections=matches[0]["outer_selections"]
    if sorted(s["outer_fold"] for s in selections)!=list(range(folds)):
        raise ValueError("invalid tuning fold selections")
    params=[s["selected_params"] for s in sorted(selections,key=lambda s:s["outer_fold"])]
    if any(p not in candidates for p in params):
        raise ValueError("tuning params outside supported v0.3 candidate space")
    return params


def calibration_oof(x,y,tr,features,family,params,folds,seed,factory):
    local_y=[y[i] for i in tr]
    scores=[None]*len(tr)
    for fold,(a,b) in enumerate(stratified_folds(local_y,folds,seed)):
        model=build_model(family,features,params,seed+fold,factory)
        model.fit([x[tr[i]] for i in a],[local_y[i] for i in a])
        if list(model.classes)!=list(LABELS):
            raise RuntimeError("unexpected model class order")
        logits=model.log_scores([x[tr[i]] for i in b])
        if len(logits)!=len(b):
            raise RuntimeError("incorrect calibration predictions")
        for i,s in zip(b,logits):
            scores[i]=s
    if any(s is None for s in scores):
        raise RuntimeError("missing calibration OOF score")
    return fit_temperature(scores,local_y)


def run_trust(processed,output,tier="symptoms",family="mixed_nb",folds=5,calibration_folds=3,
              seed=42,tuning_report=None,use_shap=False,min_group=30,min_class=10,progress=None):
    if tier not in TIERS or family not in ("mixed_nb","xgboost","catboost"):
        raise ValueError("unknown model family or feature tier")
    if min_group<1 or min_class<1:
        raise ValueError("minimum support must be positive")
    features=TIERS[tier]
    if set(features)&set(EXCLUDED):
        raise ValueError("forbidden model input")
    if use_shap:
        try:
            import shap
        except ImportError as exc:
            raise RuntimeError("Install optional requirements-explain.txt for SHAP") from exc
    factory=make_advanced_factory() if family!="mixed_nb" else None
    rows,hashes=load_training(processed)
    y=[r[TARGET] for r in rows]
    x=[{k:r[k] for k in features} for r in rows]
    ids=[r["row_id"] for r in rows]
    outer=stratified_folds(y,folds,seed)
    fold_ids=[{"fold":f,"validation_row_ids":[ids[i] for i in va]} for f,(_,va) in enumerate(outer)]
    params=selected_params(tuning_report,hashes,fold_ids,seed,folds,tier,family)
    for f,(tr,_) in enumerate(outer):
        stratified_folds([y[i] for i in tr],calibration_folds,seed+2000+f*100)
    out=Path(output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing report: {out}")
    out.mkdir(parents=True,exist_ok=True)
    raw=[None]*len(rows)
    calibrated=[None]*len(rows)
    assigned=[None]*len(rows)
    calibrations,local,shap_rows=[],[],[]
    totals={k:0.0 for k in features}
    for f,(tr,va) in enumerate(outer):
        fs=seed+2000+f*100
        calibration=calibration_oof(x,y,tr,features,family,params[f],calibration_folds,fs,factory)
        temperature=calibration["temperature"]
        model=build_model(family,features,params[f],fs+99,factory)
        model.fit([x[i] for i in tr],[y[i] for i in tr])
        if list(model.classes)!=list(LABELS):
            raise RuntimeError("unexpected class order")
        scores=model.log_scores([x[i] for i in va])
        if len(scores)!=len(va):
            raise RuntimeError("wrong outer probability count")
        for i,s in zip(va,scores):
            if raw[i] is not None:
                raise RuntimeError("duplicate outer probability")
            raw[i]=probabilities(s)
            calibrated[i]=probabilities(s,temperature)
            assigned[i]=f
            if family=="mixed_nb":
                order=sorted(range(len(s)),key=lambda j:(-s[j],j))
                explanation=model.explain_pair(x[i],LABELS[order[0]],LABELS[order[1]])
                for k,v in explanation["feature_log_odds"].items():
                    totals[k]+=abs(v)
                if i in va[:2]:
                    local.append({"row_id":ids[i],"fold":f,**explanation})
        if use_shap:
            shap_rows.extend({"fold":f,**item} for item in shap_fold(model,features,
                [x[i] for i in tr],[x[i] for i in va],temperature,fs))
        calibrations.append({"outer_fold":f,"selected_params":params[f],
                             "inner_calibration_records":len(tr),**calibration})
        if progress:
            progress(f"Fold {f+1}/{folds}: temperature={temperature:g}; calibration rows={len(tr)}")
    if any(p is None for p in calibrated):
        raise RuntimeError("missing outer probability")
    predictions=[LABELS[max(range(len(p)),key=lambda j:(p[j],-j))] for p in calibrated]
    classification=evaluate(y,predictions)
    importance=sorted([{"feature":k,"mean_absolute_log_odds_vs_runner_up":v/len(rows)}
                       for k,v in totals.items()],key=lambda d:(-d["mean_absolute_log_odds_vs_runner_up"],d["feature"])) if family=="mixed_nb" else []
    shap_importance=sorted([{"feature":k,"mean_absolute_shap_predicted_probability":sum(abs(r["feature_shap"][k]) for r in shap_rows)/len(shap_rows)}
                            for k in features],key=lambda v:-v["mean_absolute_shap_predicted_probability"]) if shap_rows else []
    packages={}
    if family!="mixed_nb":
        packages={k:importlib.metadata.version(k) for k in ("numpy","pandas","scikit-learn","xgboost","catboost")}
    if use_shap:
        packages["shap"]=importlib.metadata.version("shap")
    report={"metadata":{"project_version":__version__,"python_version":platform.python_version(),
                        "packages":packages,"tier":tier,"family":family,"seed":seed,"folds":folds,
                        "calibration_folds":calibration_folds,"training_records":len(rows),
                        "holdout_evaluated":False,"tuning_report_used":bool(tuning_report),
                        "min_group_support":min_group,"min_class_support":min_class,
                        "shap_enabled":use_shap,"class_order":list(LABELS),**hashes},
            "fold_validation_ids":fold_ids,"fold_calibration":calibrations,
            "uncalibrated":calibration_metrics(y,raw),"calibrated":calibration_metrics(y,calibrated),
            "classification":classification,"coverage_curve":coverage_curve(y,calibrated),
            "subgroups":subgroup_metrics(rows,y,predictions,min_group,min_class),
            "error_pairs":error_pairs(classification),
            "nb_global_contrast_importance":importance,"nb_local_contrast_examples":local,
            "shap_sample_count":len(shap_rows),"shap_global_importance":shap_importance,"shap_samples":shap_rows}
    (out/"trust_report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    fields=["row_id","fold","actual","prediction","confidence","entropy_nats"]+[f"raw_{c}" for c in LABELS]+[f"calibrated_{c}" for c in LABELS]
    with (out/"oof_probabilities.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        for i,p in enumerate(calibrated):
            writer.writerow({"row_id":ids[i],"fold":assigned[i],"actual":y[i],"prediction":predictions[i],
                             "confidence":max(p),"entropy_nats":entropy(p),
                             **{f"raw_{c}":raw[i][j] for j,c in enumerate(LABELS)},
                             **{f"calibrated_{c}":p[j] for j,c in enumerate(LABELS)}})
    with (out/"reliability.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=["kind","lower","upper","count","mean_confidence","accuracy"])
        writer.writeheader()
        for kind in ("uncalibrated","calibrated"):
            for item in report[kind]["reliability_bins"]:
                writer.writerow({"kind":kind,**item})
    lines=["# VitaSense v0.4 — Trustworthiness audit","",
           f"Model: {family}; tier: {tier}; cross-fitted probabilities on training rows only.",
           "No independent test evaluation. No clinical validity or fairness guarantee.",
           "", "| Metric | Raw | Calibrated |","|---|---:|---:|"]
    for key in ("multiclass_log_loss","multiclass_brier_sum","top_label_ece"):
        lines.append(f"| {key} | {report['uncalibrated'][key]:.4f} | {report['calibrated'][key]:.4f} |")
    lines+=["","## Uncertainty thresholds","","| Confidence threshold | Coverage | Accepted accuracy |","|---|---:|---:|"]
    for item in report["coverage_curve"]:
        acc="n/a" if item["accepted_accuracy"] is None else f"{item['accepted_accuracy']:.3f}"
        lines.append(f"| {item['threshold']:.2f} | {item['coverage']:.3f} | {acc} |")
    lines+=["","## Error pairs","", "| Actual | Predicted | Count |","|---|---|---:|"]
    for item in report["error_pairs"][:10]:
        lines.append(f"| {item['actual']} | {item['prediction']} | {item['count']} |")
    lines+=["","## Explanation summary",
            "NB contrast terms are exact preferred-vs-runner-up log-odds contributions, NOT SHAP.",
            f"Optional SHAP sampled {len(shap_rows)} outer-validation predictions with fold-local backgrounds.",
            "Subgroup metrics and detailed class statistics are included in trust_report.json.",
            "Low-support metrics are suppressed. Thresholds are exploratory, not clinical decision rules."]
    (out/"trust_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed",default="data/processed")
    p.add_argument("--output",default="reports/trust")
    p.add_argument("--tier",choices=tuple(TIERS),default="symptoms")
    p.add_argument("--family",choices=("mixed_nb","xgboost","catboost"),default="mixed_nb")
    p.add_argument("--folds",type=int,default=5)
    p.add_argument("--calibration-folds",type=int,default=3)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--tuning-report")
    p.add_argument("--shap",action="store_true")
    p.add_argument("--min-group",type=int,default=30)
    p.add_argument("--min-class",type=int,default=10)
    a=p.parse_args()
    run_trust(a.processed,a.output,a.tier,a.family,a.folds,a.calibration_folds,a.seed,
              a.tuning_report,a.shap,a.min_group,a.min_class,print)
    print(f"Trust report written to {a.output}. Holdout untouched.")

if __name__=="__main__":
    main()

