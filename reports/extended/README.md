# Extended model evaluation

Raw applications: 307,511; holdout: 61,503.
ROC AUC: LightGBM 0.7667; logistic regression 0.7446.
At 15%: TN=49985, FP=6553, FN=2795, TP=2170.

| Age group | N | FPR | FNR |
|---|---:|---:|---:|
| under 35 | 16659 | 20.0% | 43.8% |
| 35 to under 55 | 30953 | 10.8% | 57.7% |
| 55 or older | 13891 | 3.7% | 81.6% |

Different subgroup error rates do not establish fairness or causality. Age is a model feature. Historical data may not generalize. Educational prototype only, not for actual lending.

Plots: [ROC](roc.png), [confusion](confusion.png), [importance](importance.png), [missingness](missingness.png), [age errors](age_errors.png).

Reproduce with `python scripts/extended_analysis.py` after full-data training.
