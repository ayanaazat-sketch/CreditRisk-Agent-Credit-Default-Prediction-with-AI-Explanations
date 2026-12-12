# Model evaluation

Data provenance: 2018 Home Credit dataset supplied by Aidana; independently retrained in the AI-assisted review on 12 December 2026.

Rows: 307,511; holdout: 61,503; holdout default rate: 8.07%.

| Model | ROC AUC | Average precision |
|---|---:|---:|
| LightGBM | 0.7667 | 0.2576 |
| Logistic regression | 0.7446 | 0.2299 |
| Constant baseline | 0.5000 | 0.0807 |

LightGBM minus logistic regression ROC AUC: +0.0220.

These metrics measure ranking, not calibration or lending suitability.

## Data preparation and training methodology

The archived source check records 307,511 distinct applications, 122 source columns and 24,825 defaults. The pipeline selects a subset of columns, treats the employment-days placeholder as missing, derives age, employment tenure, financial ratios and mean external score, and excludes the target and application identifier from model inputs. Gender is also excluded; this alone does not establish fairness.

The code uses a stratified 80/20 split (seed 42), with 10% of the training partition reserved for early stopping. Logistic regression uses median imputation, scaling and one-hot encoding. Both models are evaluated on the same holdout. LightGBM's reproduced best iteration is 344.

![AUC comparison (reproduced values)](model_auc.png)

## Verification and limits

The current AI-assisted review passed 14 targeted tests and trained both models on 5,000 synthetic records. See [synthetic report](SYNTHETIC_SMOKE_TEST.md). The supplied real source CSV was checked and both models were independently retrained. See real_retraining_metrics.json and source_recheck.json. The raw CSV and holdout are excluded from the repository archive. The 2018 data are historical; calibration, fairness and current-population validity remain open.

## Reproduce locally

From the repository root, install `requirements.txt` and `pip install -e .`. Obtain the official CSV according to `data/README.md`, then run:

```bash
python scripts/check_source_data.py data/application_train.csv
python -m creditrisk.train > reports/retraining.log
```

The training command saves the model and holdout in `artifacts/`. The log contains the new metrics and must be compared with the archived values. Do not overwrite the archive.
