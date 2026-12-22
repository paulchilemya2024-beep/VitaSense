# VitaSense

An end-to-end, explainable machine learning research workspace for a
nutritional-deficiency label dataset. Built as an educational portfolio project,
not a clinically validated diagnostic or risk-prediction product.

**Current release: v1.0 development candidate (public research edition).**

## Highlights

- Explicit 34-column source validation, reproducible 3,200/800 stratified split.
- Four feature tiers, baseline pipelines, nested cross-validation and targeted
  minority-class recall optimization.
- Cross-fitted temperature calibration, uncertainty, feature contrasts and
  subgroup/error analysis.
- Hash-verified JSON model artifacts, content-addressed local registry,
  inference API and interactive dashboard.
- Local service metrics, deployment configuration and automated checks.

## Verified training-only results

The original CSV comprises 4,000 records, five labels and 34 columns.
The independent 800-row holdout remains unevaluated; the source dataset is public, so this is an evaluation protocol rather than a confidential external benchmark. All reported metrics below
are out-of-fold estimates on the 3,200 training rows.

| Feature tier | Best fixed baseline macro F1 |
|---|---:|
| Lifestyle | 0.4322 |
| Lifestyle + symptoms | 0.6178 |
| With laboratory results | 0.6373 |
| With nutrient intake | 0.7091 |

The higher nutrient-tier score may reflect label shortcuts; it is not a
clinical result. The no-lab minority-class experiment compares matched outer folds:

| Strategy | Macro F1 | Night blindness recall | Scurvy recall |
|---|---:|---:|---:|
| Fixed balanced NB | 0.6178 | 0.5918 | 0.5658 |
| Macro-F1 selection | 0.6266 | 0.5612 | 0.5263 |
| Constrained minority selection | 0.6186 | 0.6020 | 0.6053 |

The recall-constrained selection gives priority to both rare recalls reaching
0.55 on inner folds, then macro F1; if no candidate meets both targets,
it maximizes worst rare recall. This target is exploratory, not medical.
Precision tradeoffs and calibration details are retained
in the private experiment archive (not distributed here).

## Run locally (Windows / Python)

Clone or extract this repository. No raw CSV or extra packages are needed. The setup script generates 100 artificial records with randomly assigned labels (80 training and 20 sealed demo holdout records). The dashboard displays synthetic demo results, not the real-data metrics above. Run setup once in a fresh clone. On macOS/Linux use python3 in place of py.

```powershell
py -B scripts/setup_demo.py
py -B -m unittest discover -s tests -v
py -B scripts/smoke_test.py
py -B -m vitasense.api
```

Open http://127.0.0.1:8000/ . Use synthetic examples only.

The optional container configuration publishes to host loopback:
```powershell
docker compose config --quiet
docker compose up --build
```

Docker runtime is pending; its daemon was stopped during verification.

## Architecture

```mermaid
flowchart LR
    A[Source CSV] --> B[Validation and locked split]
    B --> C[Training-only cross-validation]
    C --> D[Nested tuning and calibration]
    D --> E[Provisional protocol and JSON model]
    E --> F[Local inference API]
    F --> G[Research dashboard and metrics]
    B --> H[Independent holdout: sealed]
```

## Advanced-model benchmark (v1.0)

Run `python -m pip install -r requirements-advanced.txt` in an isolated Python 3.12 environment, then `python -B -m vitasense.benchmark` from the repository root. The benchmark compares XGBoost, CatBoost and Naive Bayes on identical nested training folds and produces aggregate metrics for review. It never scores the independent holdout. See [benchmark methodology](BENCHMARK.md).

The existing v0.9 real-data metrics above remain historical until the v1.0 benchmark is executed and verified. The demo dashboard still uses a synthetic Naive Bayes artifact.

## Reproduce the real-data experiments

The original Kaggle CSV is included unchanged in `datasets/`. See [dataset attribution and provenance](datasets/README.md). Only the original public source is tracked; derived splits, artifacts and detailed results remain local.

```powershell
py -B -m vitasense --source "datasets/vitamin_deficiency_disease_dataset_20260123.csv"
py -B -m vitasense.baseline
py -B -m vitasense.minority
py -B -m vitasense.trust --tuning-report reports/minority/minority_tuning_report.json --output reports/trust_minority
py -B -m vitasense.final_eval freeze --tier symptoms --family mixed_nb --tuning-report reports/minority/minority_tuning_report.json --minority-objective --output reports/provisional
py -B -m vitasense.registry train --protocol reports/provisional/protocol.json
```

The final candidate parameters may differ from the parameters selected within
individual outer folds. Never present nested estimates as independent test
results for the fitted model.

Optional requirements files include scikit-learn, XGBoost, CatBoost, SHAP,
FastAPI and MLflow. Installation attempts on both Python 3.14 and 3.12 failed
because the package resolver did not return NumPy distributions. Install
in a compatible isolated environment on a connected machine, verify optional
tests, then compare advanced learners before finalizing the model. The independent
holdout is intentionally not evaluated at the user's direction.

## Project layout

- datasets/: original public Kaggle CSV and attribution.
- vitasense/: validated data, modeling, evaluation, serialization and API.
- dashboard/: offline HTML/CSS/JavaScript.
- models/: locally generated model and protocol (ignored by Git).
- notebooks/: phase walkthroughs.
- results/: locally generated synthetic dashboard evidence (ignored by Git).
- tests/: automated fixtures and HTTP integration checks.
- scripts/: isolated local smoke verification.
- RELEASE_CHECKLIST.md: completed and pending validation.
- scripts/setup_demo.py: reproducible synthetic demonstration.

## Responsible use and release boundaries

The original Kaggle release is bundled with attribution. Indexed dataset metadata records a CC0 public-domain dedication; direct license text was not readable from the source page during this verification. The collection and generation method is unknown; no direct identifiers are present in the schema, but anonymity and clinical validity are not established. The repository excludes learned model artifacts, derived partitions and row-level experiment reports. No real patient
data should be entered, and predictions must not be treated as diagnoses.
The default server is local, with no authentication or production security audit.
The guard and monitoring are local safeguards, not production security guarantees.

## Licensing and citation

Dataset: Nudrat Abbas, *Vitamin Deficiency Disease Prediction Dataset*, Kaggle, version 1 (2026-01-23). [Original listing](https://www.kaggle.com/datasets/nudratabbas/vitamin-deficiency-disease-prediction-dataset). The indexed listing reports CC0: Public Domain; see `datasets/README.md` for evidence and limitations. The dataset's dedication does not apply to VitaSense software. No separate software redistribution license has been selected; please request permission before redistributing the code.
