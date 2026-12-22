"""Nested cross-validation and bounded hyperparameter search, training rows only."""
import argparse
import csv
import importlib.metadata
import json
import platform
import statistics
import time
from pathlib import Path

from . import __version__
from .advanced_models import candidate_space, build_model, make_advanced_factory
from .cv import load_training, stratified_folds
from .metrics import evaluate
from .schema import TIERS, TARGET, EXCLUDED, LABELS

RARE = ("Night_Blindness", "Scurvy")


def choose_candidate(scores):
    """Maximize macro F1; break exact ties using worst rare-class recall, then order."""
    return max(range(len(scores)), key=lambda i: (
        scores[i]["macro_f1"],
        min(scores[i]["rare_recall"].values()),
        -i,
    ))


def search_inner(family, candidates, features, x, y, outer_train, inner_folds, seed, factory):
    local_y = [y[i] for i in outer_train]
    splits = stratified_folds(local_y, inner_folds, seed)
    scores = []
    for params in candidates:
        predicted = [None] * len(outer_train)
        start = time.perf_counter()
        for fold, (local_train, local_valid) in enumerate(splits):
            train_indices = [outer_train[i] for i in local_train]
            valid_indices = [outer_train[i] for i in local_valid]
            model = build_model(family, features, params, seed + fold, factory)
            model.fit([x[i] for i in train_indices], [y[i] for i in train_indices])
            labels = model.predict([x[i] for i in valid_indices])
            if len(labels) != len(local_valid):
                raise RuntimeError("wrong inner prediction count")
            for index, label in zip(local_valid, labels):
                predicted[index] = label
        if any(v is None for v in predicted):
            raise RuntimeError("inner validation coverage incomplete")
        evaluation = evaluate(local_y, predicted)
        scores.append({"params": params, "macro_f1": evaluation["macro_f1"],
                       "rare_recall": {c:evaluation["per_class"][c]["recall"] for c in RARE},
                       "elapsed_seconds": time.perf_counter()-start})
    return scores, choose_candidate(scores)


def compare_baseline(baseline_path, provenance, outer_ids, seed, folds, records):
    if not baseline_path:
        return []
    baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    metadata = baseline["metadata"]
    if (any(metadata.get(k) != v for k,v in provenance.items())
        or metadata.get("folds") != folds or metadata.get("seed") != seed
        or metadata.get("holdout_evaluated") is not False
        or baseline.get("fold_validation_ids") != outer_ids):
        raise ValueError("baseline report does not match locked training data and outer CV folds")
    result = []
    for rec in records:
        tier = rec["tier"]
        previous = [r for r in baseline["experiments"] if r["tier"] == tier]
        if not previous:
            continue
        prev = max(previous, key=lambda r:r["pooled_oof"]["macro_f1"])
        old, new = prev["pooled_oof"], rec["pooled_outer_oof"]
        result.append({"tier":tier,"family":rec["family"],"v02_model":prev["model"],
                       "v02_macro_f1":old["macro_f1"],"v03_nested_macro_f1":new["macro_f1"],
                       "macro_f1_delta":new["macro_f1"]-old["macro_f1"],
                       "rare_recall_delta":{c:new["per_class"][c]["recall"]-old["per_class"][c]["recall"] for c in RARE}})
    return result


def run_tuning(processed, output, engine="stdlib", tiers=None, outer_folds=5,
               inner_folds=3, seed=42, candidate_limit=None, baseline_report=None, progress=None):
    names = list(TIERS) if tiers is None else list(tiers)
    if not names or len(set(names)) != len(names) or any(t not in TIERS for t in names):
        raise ValueError("select valid unique tiers")
    if candidate_limit is not None and candidate_limit < 1:
        raise ValueError("candidate limit must be positive")
    space = candidate_space(engine)
    if candidate_limit is not None:
        space = {k:v[:candidate_limit] for k,v in space.items()}
    factory = make_advanced_factory() if engine == "advanced" else None
    rows, provenance = load_training(processed)
    y = [r[TARGET] for r in rows]
    ids = [r["row_id"] for r in rows]
    outer = stratified_folds(y, outer_folds, seed)
    # Validate feasibility before fitting any candidate.
    for fold,(tr,va) in enumerate(outer):
        stratified_folds([y[i] for i in tr], inner_folds, seed + 1000 + fold*100)
    fold_ids = [{"fold":f, "validation_row_ids":[ids[i] for i in va]}
                for f,(_,va) in enumerate(outer)]
    compare_baseline(baseline_report, provenance, fold_ids, seed, outer_folds, [])
    out = Path(output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refusing to overwrite prior run: {out}")
    out.mkdir(parents=True, exist_ok=True)
    records, predictions = [], []
    for tier in names:
        features = TIERS[tier]
        if set(features) & set(EXCLUDED):
            raise RuntimeError("forbidden feature in tier")
        x = [{k:r[k] for k in features} for r in rows]
        for family,candidates in space.items():
            outer_pred = [None] * len(rows)
            selections = []
            for fold,(tr,va) in enumerate(outer):
                tick = time.perf_counter()
                fold_seed = seed + 1000 + fold*100
                inner_results, best = search_inner(family,candidates,features,x,y,tr,
                                                    inner_folds,fold_seed,factory)
                chosen = candidates[best]
                model = build_model(family,features,chosen,fold_seed+99,factory)
                model.fit([x[i] for i in tr], [y[i] for i in tr])
                labels = model.predict([x[i] for i in va])
                if len(labels) != len(va):
                    raise RuntimeError("wrong outer prediction count")
                for index,label in zip(va,labels):
                    if outer_pred[index] is not None:
                        raise RuntimeError("duplicate outer validation row")
                    outer_pred[index] = label
                    predictions.append({"tier":tier,"family":family,"outer_fold":fold,
                                        "row_id":ids[index],"actual":y[index],"prediction":label})
                metric = evaluate([y[i] for i in va], labels)
                selections.append({"outer_fold":fold,"selected_params":chosen,
                                   "inner_candidates":inner_results,"outer_metrics":metric,
                                   "elapsed_seconds":time.perf_counter()-tick})
                if progress:
                    progress(f"{tier}/{family} fold {fold+1}/{outer_folds}: inner macro-F1={inner_results[best]['macro_f1']:.3f}; outer={metric['macro_f1']:.3f}; params={chosen}")
            if any(v is None for v in outer_pred):
                raise RuntimeError("missing outer OOF prediction")
            scores = [s["outer_metrics"]["macro_f1"] for s in selections]
            records.append({"tier":tier,"family":family,
                            "pooled_outer_oof":evaluate(y,outer_pred),
                            "mean_outer_macro_f1":statistics.mean(scores),
                            "std_outer_macro_f1":statistics.pstdev(scores),
                            "outer_selections":selections})
    records.sort(key=lambda r:(r["tier"],-r["pooled_outer_oof"]["macro_f1"],r["family"]))
    packages = ({k:importlib.metadata.version(k) for k in
                 ("numpy","pandas","scikit-learn","xgboost","catboost")} if engine=="advanced" else {})
    report = {"metadata":{"project_version":__version__,"engine":engine,
                          "python_version":platform.python_version(),"packages":packages,
                          "seed":seed,"outer_folds":outer_folds,"inner_folds":inner_folds,
                          "training_records":len(rows),"holdout_evaluated":False,
                          "search_method":"bounded_grid_nested_cv",
                          "selection":"inner pooled macro F1; tie: min rare recall",
                          "feature_tiers":{t:TIERS[t] for t in names},
                          "candidate_space":space,**provenance},
              "fold_validation_ids":fold_ids,"experiments":records,
              "baseline_comparison":compare_baseline(baseline_report,provenance,fold_ids,seed,outer_folds,records)}
    (out/"nested_report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    fields = ["tier","family","macro_f1","balanced_accuracy","accuracy","mean_outer_macro_f1",
              "std_outer_macro_f1","Night_Blindness_recall","Scurvy_recall"]
    with (out/"nested_summary.csv").open("w",newline="",encoding="utf-8") as handle:
        writer = csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        for r in records:
            m = r["pooled_outer_oof"]
            writer.writerow({"tier":r["tier"],"family":r["family"],
                             **{k:m[k] for k in ("macro_f1","balanced_accuracy","accuracy")},
                             **{k:r[k] for k in ("mean_outer_macro_f1","std_outer_macro_f1")},
                             **{f"{c}_recall":m["per_class"][c]["recall"] for c in RARE}})
    with (out/"outer_oof_predictions.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=["tier","family","outer_fold","row_id","actual","prediction"])
        writer.writeheader()
        writer.writerows(predictions)
    lines=["# VitaSense v0.3 — Nested CV results","",
           "Internal outer-fold estimates only. No independent holdout evaluation.",
           "Hyperparameters were independently selected inside each outer training fold.",
           "", "| Feature tier | Model family | Outer OOF macro F1 | Night blindness recall | Scurvy recall |",
           "|---|---|---:|---:|---:|"]
    for r in records:
        m=r["pooled_outer_oof"]
        lines.append(f"| {r['tier']} | {r['family']} | {m['macro_f1']:.3f} | {m['per_class'][RARE[0]]['recall']:.3f} | {m['per_class'][RARE[1]]['recall']:.3f} |")
    if report["baseline_comparison"]:
        lines+=["","## Comparison with v0.2","",
                 "Same outer rows and folds. The v0.2 winning baseline was chosen from pooled CV,",
                 "so its estimate and the nested tuning estimate are not strictly equivalent.",
                 "", "| Tier | Tuned family | v0.2 winner | Macro F1 change |","|---|---|---|---:|"]
        for r in report["baseline_comparison"]:
            lines.append(f"| {r['tier']} | {r['family']} | {r['v02_model']} | {r['macro_f1_delta']:+.3f} |")
    lines+=["","No clinical validity is claimed. Rare-class recall should be interpreted with precision and support."]
    (out/"nested_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed",default="data/processed")
    p.add_argument("--output",default="reports/nested_stdlib")
    p.add_argument("--engine",choices=("stdlib","advanced"),default="stdlib")
    p.add_argument("--tiers",nargs="+",choices=tuple(TIERS),default=list(TIERS))
    p.add_argument("--outer-folds",type=int,default=5)
    p.add_argument("--inner-folds",type=int,default=3)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--candidate-limit",type=int)
    p.add_argument("--baseline-report")
    a=p.parse_args()
    run_tuning(a.processed,a.output,a.engine,a.tiers,a.outer_folds,a.inner_folds,a.seed,a.candidate_limit,a.baseline_report,print)
    print(f"Nested CV reports written to {a.output}; held-out test not evaluated.")

if __name__=="__main__":
    main()
