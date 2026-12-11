# Agent explanation rubric (score 1-5, two independent raters)

| Score | Reasons correct | Clarity | No invented facts |
|---|---|---|---|
| 5 | All top reasons are given with the right direction and values | A loan officer understands it in one read | Only tool facts are used |
| 4 | One small slip (a value rounded wrongly, one reason missing) | Clear, with small wording issues | One vague, harmless addition |
| 3 | Main reason right, others partly wrong | Understandable, but jargon or too long | One unsupported claim |
| 2 | Main reason wrong or a direction reversed | Hard to follow | Several unsupported claims |
| 1 | Reasons do not match the SHAP output | Unreadable | Invented features or numbers |

Procedure: each rater fills `rater1_*` or `rater2_*` in `eval/results/agent_eval.csv` without seeing the
other rater's scores. Then run `python -m creditrisk.evaluate --summarize eval/results/agent_eval.csv`.
Disagreements of more than 1 point are discussed, and the discussion is noted in REFLECTION.md.
