# CreditRisk Agent project plan

Group 3, CSS4007-ENG-5, Narxoz University. The intended user is a bank analyst inspecting the reasons behind a credit-default estimate.

## Responsibilities agreed in the proposal

| Group member | Area assigned in the proposal |
| --- | --- |
| Maksym Aidana | Prepare the application data, train LightGBM and evaluate it against logistic regression. |
| Azat Ayana | Implement the explanation agent, SHAP tools and explanation evaluation. |
| Toishybekova Arailym | Build the Streamlit interface, write tests and document setup. |

All three members were assigned the design decisions, reflection and development logs. The team describes its contributions and use of AI in the [reflection](REFLECTION.md) and [declaration](AI_DECLARATION.md).

## Implementation and evidence

| Project question | Evidence in this copy |
| --- | --- |
| Does the model rank default risk on unseen applications? | A fixed, stratified 20% holdout, an internal early-stopping split and three sets of recorded metrics in eval/results/model_metrics.json. |
| What explains an individual estimate? | LightGBM TreeSHAP supplies the five largest absolute contributions. Gemini can call the model-score and reason tools. The CLI and UI also support a deterministic template. |
| Can the analyst inspect a scenario? | The UI applies explicit edits, recomputes the affected model inputs and compares the score with the original application. A local question handler answers supported questions from the displayed model output. |
| Do the texts represent the tool facts? | Archived model and template outputs, a separate offline evidence check, and two independent rating forms cover the same 30 cases. |
| Is Gemini clearer than the template? | Both reviewers gave the template a higher mean clarity score. [Human evaluation](eval/ratings/summary.md) |
| How does the score behave across age bands? | New training runs report counts, observed risk, average score, Brier score and error rates for three age bands and records missing age. |

## Dates and available history

The course milestones were 8 November (group registration), 11 November (proposal), 16 November (checkpoint) and 6 December 2026 (code freeze). Through commit `32845d5`, all 31 public commits were dated 10–13 December and included contributions from all three members. On 16 December, Codex helped update the documentation. [Development logs](agent-logs/README.md)
