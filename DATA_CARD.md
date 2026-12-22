# VitaSense source data card

Source filename: vitamin_deficiency_disease_dataset_20260123.csv

Source: [Nudrat Abbas, Kaggle, version 1 (2026-01-23)](https://www.kaggle.com/datasets/nudratabbas/vitamin-deficiency-disease-prediction-dataset). See [dataset attribution](datasets/README.md).

- Records: 4,000
- Source columns: 34
- Exact duplicate source rows: 0
- Blank source fields: 0
- Literal alcohol category None: 1,278 (preserve it; it is not missing)
- Literal symptoms_list None: 1,328 (represents no listed symptoms)
- Symptom count/list mismatches: 0
- Eight source symptom flag/list mismatches: 0
- Dry skin listed in symptoms_list: 279
- Multiple-deficiency flag: 1,389 positive, 2,611 negative

| Disease label | Count | Percent | Expected test quota |
| --- | ---: | ---: | ---: |
| Healthy | 1,509 | 37.725% | 302 |
| Anemia | 1,245 | 31.125% | 249 |
| Rickets_Osteomalacia | 1,029 | 25.725% | 206 |
| Night_Blindness | 122 | 3.050% | 24 |
| Scurvy | 95 | 2.375% | 19 |
| Total | 4,000 | 100% | 800 |

Observed age: 18–84. Observed BMI: 15–45. These are observed source ranges,
not clinical reference values or universal validation limits.

## Risks / unresolved questions

- Indexed Kaggle metadata reports CC0; direct source license text was unavailable. Collection method, generation procedure and clinical labels remain unverified.
- Unknown whether records represent real people or synthetic samples.
- No longitudinal or patient identifiers supplied; repeat people or related records
  cannot be verified.
- Class imbalance, especially Scurvy and Night_Blindness, limits rare-class evaluation.
- Gender and socioeconomic/region fields may contribute subgroup disparities.
- Lab, symptom and RDA variables may encode diagnosis-generation rules; verify timing and provenance.
- No external validation dataset. No clinical recommendations or clinical deployment.
- Validation currently rejects missing or unknown categories rather than imputing
  or silently coercing values; schemas must be revised deliberately for new data.

The inventory is based on the supplied file content reviewed in chat. The executable
Python pipeline is tested on fixtures, and must be run on the original local CSV.

## v0.5 actual-source verification
The original CSV was located at the user-supplied local path and validated by
VitaSense on 4,000 rows. The locked partition is 3,200 training and 800 test
rows. Actual standard-library baseline, nested symptoms-tier tuning, and
calibration results are retained privately, with aggregate metrics summarized in the README. The 800 test rows have not been scored; their membership can be reconstructed from the publicly available source and deterministic split. Unknown source provenance and clinical validity limitations remain.
