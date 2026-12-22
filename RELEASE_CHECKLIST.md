# Public release checklist

- [x] Public source CSV included with attribution; learned model, derived splits and detailed private reports excluded.
- [x] Training-only aggregate research results distinguished from synthetic demonstration.
- [x] Independent 800-row original holdout remains unevaluated.
- [x] Demo fixture pipeline, model and API smoke tests.
- [x] Identify exact Kaggle source URL and credit its author; indexed metadata reports CC0.
- [ ] Independently confirm original license page and data collection/generation provenance.
- [ ] Select a software license before inviting third-party code reuse.
- [ ] Run optional XGBoost and CatBoost experiments in a compatible environment.
- [ ] Freeze candidate before independent holdout evaluation.
- [x] GitHub Actions passed on Python 3.12 and 3.14 for the source-only release.
- [ ] Verify Docker runtime.
- [ ] Clinical validity is not established; not for clinical use.
