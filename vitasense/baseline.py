"""Phase 2: compare fixed baselines on locked training rows only."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import statistics
import time
from pathlib import Path

from . import __version__
from .cv import load_training, stratified_folds
from .metrics import evaluate
from .models import standard_models, sklearn_models
from .schema import TIERS, TARGET, EXCLUDED, LABELS


def run_baselines(processed, output, engine="stdlib", tiers=None, folds=5, seed=42, progress=None):
    if engine not in ("stdlib", "sklearn"):
        raise ValueError("unknown baseline engine")
    tier_names = list(TIERS) if tiers is None else list(tiers)
    if not tier_names or any(t not in TIERS for t in tier_names) or len(set(tier_names)) != len(tier_names):
        raise ValueError("select unique valid feature tiers")
    models = standard_models()
    if engine == "sklearn":
        models.update(sklearn_models())
    rows, hashes = load_training(processed)
    y = [r[TARGET] for r in rows]
    row_ids = [r["row_id"] for r in rows]
    splits = stratified_folds(y, folds, seed)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite prior run: {output}")
    output.mkdir(parents=True, exist_ok=True)
    records, oof_rows = [], []
    fold_records = []
    for fold_id, (train_idx, valid_idx) in enumerate(splits):
        fold_records.append({"fold": fold_id,
                             "validation_row_ids": [row_ids[i] for i in valid_idx]})
    for tier in tier_names:
        features = TIERS[tier]
        if set(features) & set(EXCLUDED):
            raise RuntimeError("feature allowlist contains forbidden fields")
        # Model input excludes every target, ID and non-tier predictor.
        x = [{k: row[k] for k in features} for row in rows]
        for name, factory in models.items():
            predicted = [None] * len(rows)
            fold_metrics, fit_seconds, predict_seconds = [], [], []
            for fold_id, (tr, va) in enumerate(splits):
                model = factory(features, seed + fold_id)
                t = time.perf_counter()
                model.fit([x[i] for i in tr], [y[i] for i in tr])
                fit_seconds.append(time.perf_counter() - t)
                t = time.perf_counter()
                pred = model.predict([x[i] for i in va])
                predict_seconds.append(time.perf_counter() - t)
                metric = evaluate([y[i] for i in va], pred)
                fold_metrics.append(metric)
                for i, result in zip(va, pred):
                    if predicted[i] is not None:
                        raise RuntimeError("duplicate validation prediction")
                    predicted[i] = result
                    oof_rows.append({"tier": tier, "model": name, "fold": fold_id,
                                     "row_id": row_ids[i], "actual": y[i], "prediction": result})
            if any(value is None for value in predicted):
                raise RuntimeError("missing out-of-fold prediction")
            pooled = evaluate(y, predicted)
            scores = [m["macro_f1"] for m in fold_metrics]
            result = {"tier": tier, "model": name, "feature_count": len(features),
                      "mean_fold_macro_f1": statistics.mean(scores),
                      "std_fold_macro_f1": statistics.pstdev(scores),
                      "fit_seconds_total": sum(fit_seconds),
                      "predict_seconds_total": sum(predict_seconds), "pooled_oof": pooled,
                      "fold_metrics": fold_metrics}
            records.append(result)
            if progress:
                progress(f"{tier:18s} {name:30s} OOF macro-F1={pooled['macro_f1']:.4f}")
    records.sort(key=lambda item: (item["tier"], -item["pooled_oof"]["macro_f1"], item["model"]))
    winners = {tier: next(item["model"] for item in records if item["tier"] == tier) for tier in tier_names}
    packages = {}
    if engine == "sklearn":
        packages = {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scikit-learn")}
    metadata = {"project_version": __version__, "python_version": platform.python_version(),
                "packages": packages, "engine": engine, "folds": folds, "seed": seed,
                "selection_metric": "pooled_oof_macro_f1", "train_records": len(rows),
                "holdout_evaluated": False, "feature_tiers": {tier: TIERS[tier] for tier in tier_names},
                **hashes}
    report = {"metadata": metadata, "fold_validation_ids": fold_records,
              "best_model_by_tier": winners, "experiments": records}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    fieldnames = ["tier", "model", "feature_count", "macro_f1", "accuracy", "balanced_accuracy",
                  "weighted_f1", "mean_fold_macro_f1", "std_fold_macro_f1",
                  "fit_seconds_total", "predict_seconds_total"] + [f"recall_{label}" for label in LABELS]
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in records:
            pooled = item["pooled_oof"]
            row = {k: item[k] for k in ("tier", "model", "feature_count", "mean_fold_macro_f1",
                                        "std_fold_macro_f1", "fit_seconds_total", "predict_seconds_total")}
            row.update({k: pooled[k] for k in ("macro_f1", "accuracy", "balanced_accuracy", "weighted_f1")})
            row.update({f"recall_{label}": pooled["per_class"][label]["recall"] for label in LABELS})
            writer.writerow(row)
    with (output / "oof_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["tier","model","fold","row_id","actual","prediction"])
        writer.writeheader()
        writer.writerows(oof_rows)
    lines = ["# VitaSense Phase 2 — Baseline Results", "",
             f"Engine: {engine}; training records: {len(rows)}; stratified folds: {folds}; seed: {seed}.",
             "No held-out test evaluation. Scores are internal cross-validation estimates.",
             "", "| Tier | Model | Macro F1 | Balanced accuracy | Night blindness recall | Scurvy recall |",
             "|---|---|---:|---:|---:|---:|"]
    for item in records:
        m = item["pooled_oof"]
        lines.append(f"| {item['tier']} | {item['model']} | {m['macro_f1']:.3f} | {m['balanced_accuracy']:.3f} | {m['per_class']['Night_Blindness']['recall']:.3f} | {m['per_class']['Scurvy']['recall']:.3f} |")
    lines += ["", "The shortlist is ranked by pooled OOF macro F1 inside each tier. Selection bias may make",
              "the winning score optimistic. No clinical validity is claimed; lab/RDA/symptom shortcut risks remain."]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed", default="data/processed")
    p.add_argument("--output", default="reports/baselines")
    p.add_argument("--engine", choices=("stdlib", "sklearn"), default="stdlib")
    p.add_argument("--tiers", nargs="+", choices=tuple(TIERS), default=list(TIERS))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    report = run_baselines(args.processed, args.output, args.engine, args.tiers, args.folds, args.seed, print)
    print("Best by tier:", report["best_model_by_tier"])
    print(f"Reports written to {args.output}. Holdout remains untouched.")

if __name__ == "__main__":
    main()
