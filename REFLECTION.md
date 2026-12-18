# Reflection on CreditRisk Agent

We set out to answer two questions for a loan analyst. Can the model rank applications by default risk? Can an analyst see which factors drove a particular estimate? An explanation can describe the model faithfully even when its prediction is wrong.

## What we delegated and what went wrong

We used Aside, a Claude-based browser agent, to build the first package and interface, run training and generate explanations with Gemini. Codex revised the checker and the what-if calculations. Aidana used ChatGPT to repeat the model evaluation and examine errors by age group. [AI-use declaration](AI_DECLARATION.md) · [Development logs](agent-logs/README.md)

The first checker reported 30 passes out of 30 for each method. It also accepted a bare percentage. After the fix, the audit passed 27 Gemini texts and 29 templates and flagged the rest for a reader. In C28, for example, the stored probability converts to 21.15%. Our rubric accepts both 21.1% and 21.2% at that rounding boundary. Next time we would test incomplete answers and rounding boundaries before running the full evaluation. [Case audit](eval/results/automatic_audit.json)

## Independent human evaluation

Azat Ayana (R1) and Toishybekova Arailym (R2) each read both texts under A/B labels for 30 holdout cases, ten per risk band. Each mean uses 60 ratings per method. Coverage requires naming at least two of the three leading SHAP factors. [Rubric](eval/rubric.md) · [Final forms and results](eval/ratings/summary.md)

| Method | Reasons / 5 | Clarity / 5 | Factuality / 5 | Coverage (R1, R2) | Unsupported facts (R1, R2) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemini | 5.00 | 4.33 | 5.00 | 30/30, 30/30 | 0, 0 |
| Template | 5.00 | 4.78 | 5.00 | 30/30, 30/30 | 0, 0 |

Both reviewers judged the methods equally faithful to the model. Each gave the template a higher mean clarity score than Gemini. The difference was larger for Ayana (4.90 vs 4.17) than for Arailym (4.67 vs 4.50).

In C02, both texts reported 2.4% default probability and low risk. Gemini repeated “with a value of” five times in one paragraph. The template listed one factor per line, making it easy to spot the only one that raised the estimate, the region rating. Both reviewers noted the repetition and gave Gemini 4/5 and the template 5/5 for clarity. [Case texts](eval/results/agent_eval.csv)

We would show the template first. It works offline and earned a 0.45-point clarity advantage here. With only two team members reviewing 30 cases, our next step would be to time how quickly working analysts can find a particular factor. Two separate Codex readings also favoured the template. The table uses only the human forms. [Codex ratings](eval/ai_ratings/summary.md)

## Personal reflections

**Maksym Aidana · model evaluation.** I checked the README against the archived holdout metrics. LightGBM beat logistic regression on ROC AUC (0.7667 vs 0.7446) and average precision (0.2576 vs 0.2299). Only 8.07% of applications ended in default. Choosing a threshold also depends on how many defaults we can afford to miss. At 15%, the rerun missed 43.8% of defaults among applicants under 35 and 81.6% among those aged 55 or older. [Model metrics](eval/results/model_metrics.json) · [Age-group results](reports/extended/README.md)

**Azat Ayana · explanations.** I found that the checker accepted “23.4%” without a band or a reason. Codex implemented the fix. I sent the revision to Aside for a second opinion and uploaded the corrected files. The revised checker rejected the same answer. I learned to test what happens when an explanation leaves out the very thing an analyst needs. [Review and upload](agent-logs/2026-12-12_ayana-review.md)

**Toishybekova Arailym · interface and setup.** I replayed case 23 without a Gemini key and saw the 29.8% estimate, high-risk band and both explanations. In the editable interface, a blank credit score matters. Zero is a value the model can use. The revised interface preserves missing inputs and recalculates the average external score after an edit. That lets us compare two estimates for the same application. [Offline check](agent-logs/2026-12-12_arailym-offline-demo.md)
