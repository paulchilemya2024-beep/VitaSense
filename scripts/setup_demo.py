"""Create a strictly artificial demonstration; never reads the original dataset."""
import csv
import json
import random
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vitasense.schema import EXPECTED, RDA, LABS, CATEGORIES, FLAGS, LABELS, TARGET, SECONDARY_TARGET
from vitasense.data import prepare
from vitasense.baseline import run_baselines
from vitasense.tuning import run_tuning
from vitasense.minority import run_minority
from vitasense.trust import run_trust
from vitasense.final_eval import freeze_protocol
from vitasense.registry import register


def generate(path):
    rng = random.Random(42)
    labels = list(LABELS) * 20
    rng.shuffle(labels)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EXPECTED)
        writer.writeheader()
        for i, label in enumerate(labels):
            row = {k: rng.choice(v) for k, v in CATEGORIES.items()}
            row.update({k: round(rng.uniform(10, 150), 2) for k in RDA + LABS})
            row.update(age=rng.randint(18, 80), bmi=round(rng.uniform(18, 36), 2))
            row[TARGET] = label
            row[SECONDARY_TARGET] = rng.randint(0, 1)
            symptoms = []
            for flag in FLAGS:
                row[flag] = int(rng.random() < 0.25)
                if row[flag]:
                    symptoms.append(flag.removeprefix("has_"))
            if rng.random() < 0.2:
                symptoms.append("dry_skin")
            row["symptoms_count"] = len(symptoms)
            row["symptoms_list"] = ";".join(symptoms) if symptoms else "None"
            writer.writerow(row)


def main():
    models = ROOT / "models"
    results = ROOT / "results"
    targets = [models / "research_candidate.json", models / "provisional_protocol.json",
               results / "actual_training_summary.json"]
    if any(p.exists() for p in targets):
        raise SystemExit("Refusing to overwrite existing model/evidence; use a fresh clone.")
    with tempfile.TemporaryDirectory(prefix="vitasense-demo-") as tmp:
        base = Path(tmp)
        source = base / "synthetic.csv"
        processed = base / "processed"
        generate(source)
        manifest = prepare(source, processed)
        baseline = run_baselines(processed, base / "baseline")
        nested = run_tuning(processed, base / "nested", tiers=["symptoms"],
                            candidate_limit=2, baseline_report=base / "baseline/report.json")
        minority = run_minority(processed, base / "minority")
        tuning = base / "minority/minority_tuning_report.json"
        trust = run_trust(processed, base / "trust", tuning_report=tuning)
        freeze_protocol(processed, base / "protocol", tuning_report=tuning,
                        minority_objective=True)
        protocol = base / "protocol/protocol.json"
        artifact = register(processed, protocol, base / "registry")
        summary = {
            "data_kind": "synthetic_demo",
            "source_sha256": manifest["source_sha256"],
            "source_records": 100,
            "training_records": len(manifest["train_ids"]),
            "independent_holdout_records": len(manifest["test_ids"]),
            "independent_holdout_evaluated": False,
            "baselines": baseline["experiments"],
            "nested_symptoms": {"baseline_comparison": nested["baseline_comparison"]},
            "minority_experiment": {"summary": minority["summary"]},
            "minority_trust": {
                "raw": trust["uncalibrated"], "calibrated": trust["calibrated"],
                **{k: trust[k] for k in ("coverage_curve", "subgroups", "nb_global_contrast_importance")},
                "top_error_pairs": trust["error_pairs"],
            },
        }
        models.mkdir(exist_ok=True)
        results.mkdir(exist_ok=True)
        shutil.copyfile(artifact, targets[0])
        shutil.copyfile(protocol, targets[1])
        targets[2].write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print("Synthetic demo ready. Labels are randomly assigned, not medical evidence.")


if __name__ == "__main__":
    main()
