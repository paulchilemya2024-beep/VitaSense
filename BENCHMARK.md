# Model-family benchmark (v1.0)

The public source CSV is checksum-locked. The existing 80/20 stratified partition
(seed 42) is reconstructed without scoring its 800 reserved records.

## Run on Python 3.12

```bash
python -m pip install -r requirements-advanced.txt
python -B -m vitasense.benchmark
```

The benchmark uses the symptoms feature tier (no lab values or nutrient intake).
XGBoost, CatBoost and Mixed Naive Bayes use identical five outer folds and three
inner folds; the first three procedures tune on inner macro F1. A separate
minority-constrained NB comparator uses the original recall policy.

The exploratory recommendation prefers candidates with both rare recalls at
least 0.55; among those, it maximizes macro F1. Otherwise it maximizes the worse
rare recall, with macro F1 as a tiebreaker. This is not a clinical threshold or
an independent assessment of the selected family. Review precision, support,
calibration and uncertainty before freezing the final protocol.

Only aggregate JSON and Markdown are published by CI. Full fold-local details,
row-level predictions and split files remain ignored in the local workspace.
No training scripts invoke holdout evaluation. Package versions and source
hashes are recorded alongside metrics. Search-and-fit durations are descriptive
runner-dependent measurements, not standardized throughput benchmarks.

A repeat run needs a fresh output directory; use --output reports/benchmark_v1_retry.
The demo dashboard continues to serve a synthetic Naive Bayes model, not a
productionized booster. No claim about clinical accuracy or deployment is made.

After reviewing the benchmark, freeze the selected family using the existing
final_eval protocol. For macro-F1 procedures supply the matching
reports/benchmark_v1/nested/nested_report.json; for minority NB supply
reports/benchmark_v1/minority/minority_tuning_report.json and --minority-objective.
Do not run final evaluation until the protocol is approved.
