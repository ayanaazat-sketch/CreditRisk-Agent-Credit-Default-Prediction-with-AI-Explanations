# Model evaluation

Data provenance: New run on 5,000 synthetic records; not evidence of real-world performance.

Rows: 5,000; holdout: 1,000; holdout default rate: 9.50%.

| Model | ROC AUC | Average precision |
|---|---:|---:|
| LightGBM | 0.7382 | 0.2149 |
| Logistic regression | 0.7402 | 0.2436 |
| Constant baseline | 0.5000 | 0.0950 |

LightGBM minus logistic regression ROC AUC: -0.0020.

These metrics measure ranking, not calibration or lending suitability.
