"""Nested minority-recall experiment, matched to the previous no-lab model."""
import argparse
import csv
import json
import statistics
from pathlib import Path

from .advanced_models import candidate_space,build_model
from .cv import load_training,stratified_folds
from .metrics import evaluate
from .schema import TARGET,TIERS,EXCLUDED
from .tuning import search_inner,RARE

MIN_RECALL=.55

def candidates():
    return [
        {"alpha":alpha,"prior_power":power,"var_smoothing":smoothing,"rare_multiplier":multiplier}
        for alpha,power,smoothing in [(1.0,0.0,1e-9),(3.0,0.0,1e-9),(1.0,.5,1e-4)]
        for multiplier in (1.0,1.5,2.0,3.0)
    ]


def choose_minority(scores,min_recall=MIN_RECALL):
    """Feasible: maximize macro F1 with both rare recalls >= floor; otherwise maximize worst recall."""
    if not 0<=min_recall<=1:
        raise ValueError("invalid rare-class recall floor")
    worst=lambda i:min(scores[i]["rare_recall"].values())
    feasible=[i for i in range(len(scores)) if worst(i)>=min_recall]
    if feasible:
        return max(feasible,key=lambda i:(scores[i]["macro_f1"],worst(i),-i))
    return max(range(len(scores)),key=lambda i:(worst(i),scores[i]["macro_f1"],-i))


def run_minority(processed,output,tier="symptoms",outer_folds=5,inner_folds=3,seed=42,min_recall=MIN_RECALL,progress=None):
    rows,hashes=load_training(processed)
    if tier not in TIERS: raise ValueError("invalid tier")
    features=TIERS[tier]
    if set(features)&set(EXCLUDED): raise ValueError("forbidden feature")
    if not 0<=min_recall<=1: raise ValueError("invalid recall floor")
    y=[r[TARGET] for r in rows]
    x=[{k:r[k] for k in features} for r in rows]
    ids=[r["row_id"] for r in rows]
    folds=stratified_folds(y,outer_folds,seed)
    space=candidates()
    out=Path(output)
    if out.exists() and any(out.iterdir()): raise FileExistsError("refusing overwrite")
    out.mkdir(parents=True,exist_ok=True)
    strategies=("fixed_balanced","macro_f1","minority_recall")
    oof={k:[None]*len(rows) for k in strategies}
    details=[]
    for f,(tr,va) in enumerate(folds):
        fs=seed+1000+100*f
        scores,macro_choice=search_inner("mixed_nb",space,features,x,y,tr,inner_folds,fs,None)
        choices={"fixed_balanced":0,"macro_f1":macro_choice,"minority_recall":choose_minority(scores,min_recall)}
        d={"outer_fold":f,"candidate_scores":scores,"strategies":{}}
        for strategy,index in choices.items():
            params=space[index]
            model=build_model("mixed_nb",features,params,fs+99)
            model.fit([x[i] for i in tr],[y[i] for i in tr])
            pred=model.predict([x[i] for i in va])
            for i,p in zip(va,pred):
                if oof[strategy][i] is not None: raise RuntimeError("duplicate outer prediction")
                oof[strategy][i]=p
            d["strategies"][strategy]={"params":params,"inner_score":scores[index],
                 "outer_metrics":evaluate([y[i] for i in va],pred)}
        details.append(d)
        if progress: progress(f"Fold {f+1}/{outer_folds}: selected {choices}; rare weight={space[choices['minority_recall']]['rare_multiplier']}")
    if any(v is None for p in oof.values() for v in p): raise RuntimeError("missing OOF")
    summary={k:evaluate(y,p) for k,p in oof.items()}
    report={"metadata":{"tier":tier,"seed":seed,"outer_folds":outer_folds,"inner_folds":inner_folds,
                        "training_records":len(y),"minimum_inner_recall":min_recall,"holdout_evaluated":False,
                        "feature_tiers":{tier:features},"candidate_space":space,**hashes},
            "fold_validation_ids":[{"fold":f,"validation_row_ids":[ids[i] for i in va]} for f,(_,va) in enumerate(folds)],
            "summary":summary,"fold_details":details}
    (out/"minority_report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    lines=["# Minority-class nested CV experiment","","Training-only; no independent holdout evaluation.",
           f"Inner target: each rare-class recall >= {min_recall:.2f}, then maximize macro F1; otherwise maximize worst recall.",
           "", "| Strategy | Macro F1 | Night blindness precision | Night blindness recall | Scurvy precision | Scurvy recall |",
           "|---|---:|---:|---:|---:|---:|"]
    for k,m in summary.items():
        a,b=(m["per_class"][c] for c in RARE)
        lines.append(f"| {k} | {m['macro_f1']:.4f} | {a['precision']:.4f} | {a['recall']:.4f} | {b['precision']:.4f} | {b['recall']:.4f} |")
    lines+=["","The recall target is illustrative and may not generalize. Compare precision/recall and macro F1; no clinical threshold."]
    (out/"minority_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    # Export the predeclared minority policy in the existing tuning-report contract.
    compatible={"metadata":{**report["metadata"],"selection_policy":"minority_recall",
                            "candidate_space":{"mixed_nb":space}},
                "fold_validation_ids":report["fold_validation_ids"],
                "experiments":[{"tier":tier,"family":"mixed_nb","pooled_outer_oof":summary["minority_recall"],
                 "outer_selections":[{"outer_fold":d["outer_fold"],"selected_params":d["strategies"]["minority_recall"]["params"]}
                                     for d in details]}]}
    (out/"minority_tuning_report.json").write_text(json.dumps(compatible,indent=2)+"\n",encoding="utf-8")
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed",default="data/processed")
    p.add_argument("--output",default="reports/minority")
    p.add_argument("--tier",choices=tuple(TIERS),default="symptoms")
    p.add_argument("--min-recall",type=float,default=MIN_RECALL)
    a=p.parse_args()
    report=run_minority(a.processed,a.output,tier=a.tier,min_recall=a.min_recall,progress=print)
    print((Path(a.output)/"minority_report.md").read_text(encoding="utf-8"))

if __name__=="__main__": main()

