# Reflection on CreditRisk Agent

## What the results support

The risk model ranks applications by estimated probability of default. The explanation describes the model's reasons for a particular score. A faithful description can still accompany an inaccurate prediction, so we evaluated these two stages separately.

In the archived Home Credit experiment, LightGBM reached ROC AUC 0.7667 on the held-out 20%, compared with 0.7446 for logistic regression. Average precision was 0.2576 against 0.2299 for logistic regression and 0.0807 for the constant baseline. Average precision matters here because only about eight applications in a hundred defaulted. These results support using gradient boosting to rank applications in this historical sample. They leave calibration, decision costs and performance in later populations open. [Model results](eval/results/model_metrics.json)

The source-file check provides a different kind of evidence. For all 30 archived explanation cases, the application and its outcome could be located in the original-format training table. Every one of the 150 displayed feature values could also be matched to that record after feature engineering. This check can catch an explanation attached to the wrong case. It cannot validate a SHAP contribution or recover the model without training. [Source check](eval/results/source_check.json)

## What the agent adds and where it can fail

Both the template and Gemini received the same risk band, probability and five ranked SHAP reasons. A template can report these facts predictably. A language model can combine several factors into a sentence that might be easier for an analyst to follow. Whether the extra prose helps the reader is the empirical question for the two independent raters.

All 30 archived Gemini explanations and all 30 templates name at least two of their three strongest feature labels. Our stricter mechanical audit marked 27 Gemini texts and 29 templates as passing, with three Gemini cases and one template case needing interpretation. For example, in case 28 the archived probability has six decimal places: the template and the later agent run round the displayed percent differently. Treating the last decimal as evidence of an invented claim would overstate the precision available. Some Gemini sentences also group several features, which makes automatic attribution of their directions uncertain. [Case audit](eval/results/automatic_audit.json)

### Human evaluation · awaiting both reviews

The two forms distributed with this copy are blank. When both are complete, run `python scripts/ratings.py report`. This creates the linked table with all three criterion means and each reviewer's unsupported-fact count. [Human results, generated after both reviews](eval/ratings/summary.md) · [Review procedure](eval/rubric.md)

**Draft for the group to complete after reading the results.** For an analyst reviewing a single case, we would choose [method or circumstances for using each] because [what the correctness, clarity and unsupported-fact results together show]. For example, in case [number], the phrase “[short excerpt]” [helped or hindered understanding in this specific way].

## Engineering lessons

Two checks changed how the prototype behaves. First, the previous faithfulness checker could pass an answer containing just the correct percentage. The new checks require meaningful feature coverage and distinguish a readable uncertainty from a clear contradiction. Second, changing a loan amount or external score previously left related features at their original values. The what-if interface now recomputes them with the same feature logic used for training. It keeps the original record visible as a reference and preserves missing values unless the analyst explicitly overrides them.

Each provider involves a trade-off. The deterministic template supports an offline demonstration. Gemini uses tools but depends on a connection and provider access. Local Ollama can explain the supplied facts when the group already has a suitable model installed. A provider label keeps a template fallback visible. The question box handles supported questions locally, including changes relative to the original record.

The original 2018 dataset covers a particular application process and historical population. A current deployment would require a new validation sample. The three age bands in new training reports show group sizes and threshold-specific error rates so readers can see when an apparent disparity rests on a small denominator. A fairness assessment would also need a definition of acceptable errors and evidence from the intended population.

## Contributions and personal reflections

The proposal records the assigned roles. Each member can edit the draft in their name below, replace the brackets with an action they took and its result, and remove any wording that does not describe their experience. [Plan](PLAN.md) · [AI-use record](AI_DECLARATION.md)

**Maksym Aidana · data and model evaluation.** My assigned question was whether LightGBM ranked held-out applications better than logistic regression. I would report average precision alongside ROC AUC because only 8.07% of the holdout defaulted. My own contribution was [specific action]. I checked [file, command or metric] and found [observed result and what it means for the comparison]. [Archived metrics](eval/results/model_metrics.json)

**Azat Ayana · explanations and evaluation.** My assigned question was whether an analyst could trace an explanation back to the score and ranked SHAP reasons. The archive includes the text and tool facts for each case, so I can compare an individual claim with its evidence. My own contribution was [specific action]. In case [number], I checked “[short phrase]” against [recorded tool fact] and concluded [your finding]. [Archived cases](eval/results/agent_eval.csv)

**Toishybekova Arailym · interface, tests and setup.** My assigned question was how an analyst could change one input and see what happened to the same application. The interface shows the original probability beside the scenario result when an input is edited. My own contribution was [specific action]. I tried [a particular edit, question or test], expected [behavior] and observed [result]. [Interface](app.py) · [Scenario test](tests/test_app.py)
