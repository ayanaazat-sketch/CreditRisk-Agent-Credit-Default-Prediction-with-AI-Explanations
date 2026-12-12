# Maksym Aidana · model comparison

Recorded on 12 December 2026 from Aidana’s confirmed account. Codex helped write this entry.

I checked the ROC AUC values in the README against the archived metrics for the same holdout. LightGBM scored 0.7667 and logistic regression scored 0.7446. Both matched after rounding. I also compared average precision, which was 0.2576 for LightGBM and 0.2299 for logistic regression. Defaults accounted for 8.07% of the holdout, so this second metric helped me interpret how the models ranked a relatively rare outcome. I did not use an AI assistant directly for this comparison. [Results in the README](../README.md) · [Archived metrics](../eval/results/model_metrics.json)
