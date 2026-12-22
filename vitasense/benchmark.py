"""Compare model families on identical training-only nested folds.

The aggregate report deliberately excludes row IDs, prediction records, and
model artifacts. It is not independent evaluation of the selected candidate.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

from .cv import load_training
from .data import prepare
from .minority import run_minority, MIN_RECALL
from .tuning import run_tuning, RARE
from .schema import LABELS

SOURCE = "datasets/vitamin_deficiency_disease_dataset_20260123.csv"
SOURCE_SHA256 = "fb68da4dec621ee5f3b8d27ff125b51e4591105b19dca4326b632fb273b33b2f"


def recommend(records, floor=MIN_RECALL):
    """Exploratory decision rule on OOF results; no holdout scores."""
    if not records or not 0 <= floor <= 1:
        raise ValueError("nonempty candidates and recall floor in [0,1] required")
    def key(r):
        m = r["metrics"]
        recalls = [m["per_class"][c]["recall"] for c in RARE]
        f1 = m["macro_f1"]
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in [*recalls, f1]):
            raise ValueError("invalid benchmark metrics")
        worst = min(recalls)
        return (worst >= floor, f1 if worst >= floor else worst,
                worst if worst >= floor else f1)
    return max(records, key=key)["strategy"]


def run_benchmark(processed, output, engine="advanced", candidate_limit=None, progress=None):
    """Reuse the validated split, with no access to test.csv."""
    root = Path(output)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Refusing overwrite of benchmark run")
    rows, provenance = load_training(processed)
    root.mkdir(parents=True, exist_ok=True)
    nested = run_tuning(processed, root / "nested", engine=engine,
                        tiers=["symptoms"], candidate_limit=candidate_limit,
                        progress=progress)
    minority = run_minority(processed, root / "minority", progress=progress)
    if nested["fold_validation_ids"] != minority["fold_validation_ids"]:
        raise RuntimeError("Benchmark fold mismatch")
    if any(nested["metadata"].get(k) != v or minority["metadata"].get(k) != v
           for k, v in provenance.items()):
        raise RuntimeError("Benchmark provenance mismatch")
    records = []
    for r in nested["experiments"]:
        records.append({"strategy": r["family"] + "_macro_f1", "family": r["family"],
                        "metrics": r["pooled_outer_oof"],
                        "mean_outer_macro_f1": r["mean_outer_macro_f1"],
                        "std_outer_macro_f1": r["std_outer_macro_f1"],
                        "search_and_fit_seconds": sum(s["elapsed_seconds"] for s in r["outer_selections"])})
    records.append({"strategy": "mixed_nb_minority_recall", "family": "mixed_nb",
                    "metrics": minority["summary"]["minority_recall"]})
    # Verify exact OOF support for every model before publishing any aggregates.
    for r in records:
        per_class = r["metrics"]["per_class"]
        if set(per_class) != set(LABELS) or sum(m["support"] for m in per_class.values()) != len(rows):
            raise RuntimeError("Incomplete OOF coverage")
    summary = {"schema_version": 1, "engine": engine, "tier": "symptoms",
               "training_records": len(rows), "holdout_evaluated": False,
               "source_sha256": provenance["source_sha256"],
               "train_sha256": provenance["train_sha256"],
               "outer_folds": 5, "inner_folds": 3, "seed": 42,
               "packages": nested["metadata"]["packages"],
               "candidate_space": nested["metadata"]["candidate_space"],
               "minimum_inner_recall_for_nb_policy": MIN_RECALL,
               "selection_rule": "Outer OOF exploratory: if both rare recalls meet floor, maximize macro F1; otherwise maximize worst rare recall then macro F1.",
               "recommendation_recall_floor": MIN_RECALL,
               "recommended_strategy": recommend(records), "records": records,
               "limitation": "OOF comparison and model-family selection on the same training data; no independent or clinical validation. Review before freezing final protocol."}
    (root / "aggregate.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    lines = ["# VitaSense v1.0 — training-only model benchmark", "",
             f"Engine: {engine}; training records: {len(rows)}; 5 outer / 3 inner stratified folds.",
             "All rows were excluded from their own outer-fold fitting. Holdout not evaluated.", "",
             "| Strategy | Macro F1 | Balanced accuracy | Night blindness precision / recall | Scurvy precision / recall |",
             "|---|---:|---:|---:|---:|"]
    for r in records:
        m = r["metrics"]
        n, s = (m["per_class"][c] for c in RARE)
        lines.append(f"| {r['strategy']} | {m['macro_f1']:.4f} | {m['balanced_accuracy']:.4f} | {n['precision']:.4f} / {n['recall']:.4f} | {s['precision']:.4f} / {s['recall']:.4f} |")
    lines += ["", "Exploratory recommendation: " + summary["recommended_strategy"],
              "", summary["selection_rule"], "", summary["limitation"]]
    (root / "aggregate.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default=SOURCE)
    p.add_argument("--processed", default="data/processed_v1")
    p.add_argument("--output", default="reports/benchmark_v1")
    p.add_argument("--engine", choices=("advanced", "stdlib"), default="advanced")
    args = p.parse_args()
    if hashlib.sha256(Path(args.source).read_bytes()).hexdigest() != SOURCE_SHA256:
        p.error("Source SHA-256 mismatch; expected the published v1 Kaggle CSV.")
    manifest = prepare(args.source, args.processed)
    if len(manifest["train_ids"]) != 3200 or len(manifest["test_ids"]) != 800:
        raise RuntimeError("Unexpected original split size")
    summary = run_benchmark(args.processed, args.output, engine=args.engine, progress=print)
    print((Path(args.output)/"aggregate.md").read_text(encoding="utf-8"))
    print("BENCHMARK_AGGREGATE_JSON=" + json.dumps(summary, separators=(",", ":")))


if __name__ == "__main__":
    main()
