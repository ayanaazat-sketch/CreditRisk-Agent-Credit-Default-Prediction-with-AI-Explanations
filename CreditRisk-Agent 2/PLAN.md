# PLAN

## Goal
An MVP that predicts default risk for a Home Credit loan application and explains the
result in plain language through an LLM agent. The agent is measured against a template baseline.

## Scope
- In scope: `application_train.csv` only, LightGBM model, TreeSHAP reasons, Gemini agent with
  tool calls, Streamlit app, tests, evaluation on a 20% holdout.
- Out of scope: bureau/previous_application tables, real customer data, production deployment.

## Milestones
| Date | Milestone | Status |
|---|---|---|
| 8 Nov | Group registered (Group 3) | done |
| 11 Nov | Proposal | done |
| 16 Nov | Checkpoint: end-to-end rough version, PLAN.md, AGENTS.md, first agent logs | |
| 6 Dec | Code freeze, tag `v1.0` | |
| 7-19 Dec | Defense | |

## Tasks
1. Data pipeline: load, features (ratios, age, employment anomaly), stratified split.
2. Model: LightGBM with early stopping, logistic-regression baseline, holdout metrics.
3. Explanations: TreeSHAP via `pred_contrib`, top-5 reasons with readable labels.
4. Agent: Gemini function calling (score, reasons, feature description), system prompt rules,
   fallback to the template.
5. Faithfulness check: probability matches, no features outside the reasons.
6. Evaluation: 30 cases (10/10/10 by band), auto check, two human raters, summary script.
7. Streamlit app: pick an application, what-if edits, chart, explanation.
8. Tests: features, split, SHAP additivity, bands, agent (mocked), evaluation sheet.
9. Docs: README (clean setup), DECISIONS, REFLECTION, agent logs.

## Who does what
| Member | Main part (explains it at the defense) |
|---|---|
| Ayana Azatova | _fill_ |
| Maksym Aidana | _fill_ |
| Toishybekova Arailym | _fill_ |

## Risks
- Gemini quota or network failure: the template fallback keeps the app working.
- Class imbalance (~8% defaults): we report PR-AUC as well as ROC-AUC and use risk bands, not one hard threshold.
- LLM invents facts: the tool-only data rule, the system prompt rules and the automatic checker.
