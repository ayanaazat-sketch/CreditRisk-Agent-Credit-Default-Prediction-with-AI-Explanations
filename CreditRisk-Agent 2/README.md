# CreditRisk Agent: Credit Default Prediction with AI Explanations

CSS4007 final project, Group 3 (Narxoz University).

A LightGBM model predicts the probability that a loan application will default
(Home Credit Default Risk data). A Gemini agent then explains **why**: it calls tools
that return the model score and the top SHAP reasons, and writes a short explanation
for a loan officer. A checker flags any "invented facts" in the text. Everything is
shown in a Streamlit app.

```
application row -> features -> LightGBM -> probability + risk band
                                   |
                          TreeSHAP (pred_contrib) -> top-5 reasons
                                   |
             Gemini agent (tools: get_risk_score, get_top_reasons, describe_feature)
                                   |
                explanation -> faithfulness check -> Streamlit UI
```

## Setup from scratch (clean machine)

Needs Python 3.10+.

```bash
git clone https://github.com/ayanaazat-sketch/CreditRisk-Agent-Credit-Default-Prediction-with-AI-Explanations.git
cd CreditRisk-Agent-Credit-Default-Prediction-with-AI-Explanations
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

### Data

Real data (main run): download `application_train.csv` from Kaggle
"Home Credit Default Risk" (https://www.kaggle.com/c/home-credit-default-risk/data)
and put it in `data/`. The file is not in the repo (size and Kaggle rules).

No Kaggle account? Make a synthetic file with the same columns:

```bash
python scripts/make_sample_data.py      # -> data/sample_application_train.csv
```

### Gemini key (optional)

```bash
cp .env.example .env     # then paste your key into GEMINI_API_KEY
```

Without a key the app and evaluation still run. They use the template explainer
(the baseline) instead of the agent.

## Run

```bash
python -m creditrisk.train            # real data   (add --sample for the synthetic file, --nrows 50000 for a quick run)
python -m creditrisk.evaluate         # model metrics + 30-case agent sheet (add --no-llm for offline)
python scripts/run_agent_eval.py eval/results/agent_eval_template.csv eval/results/agent_eval.csv
                                      # re-run only the Gemini agent on the saved 30 cases (stdlib only)
streamlit run app.py                  # the MVP
pytest                                # tests (use synthetic data, no network)
```

Outputs: `artifacts/model.joblib`, `artifacts/holdout.csv`,
`eval/results/model_metrics.json`, `eval/results/agent_eval.csv`.

## Evaluation

**Model.** Stratified 80/20 split (seed 42). The 20% holdout is never used for training.
We report ROC-AUC and PR-AUC on the holdout for LightGBM against two baselines:
logistic regression on the same features, and a constant predictor.

**Agent.** Uses 30 holdout applications: 10 low, 10 medium and 10 high risk (seed 42). For each one we
store the template baseline text and the agent text. An automatic check confirms that the stated
probability matches the model and that no feature outside the SHAP reasons is mentioned.
Two team members score each agent text from 1 to 5 on three criteria: reasons correct, clarity
and no invented facts. The rubric is in `eval/rubric.md`. Then:

```bash
python -m creditrisk.evaluate --summarize eval/results/agent_eval.csv
```

Results on the real Kaggle file (`application_train.csv`, 307,511 rows; holdout 61,503 rows,
default rate 8.07%). Run on 10 Dec 2026, seed 42, LightGBM stopped at 344 trees.

| Model (20% holdout) | ROC-AUC | PR-AUC |
|---|---|---|
| **LightGBM (ours)** | **0.767** | **0.258** |
| Logistic regression baseline | 0.745 | 0.230 |
| Constant baseline | 0.500 | 0.081 |

Risk bands on the holdout (the bands separate risk well):

| Band | Applications | Actual default rate |
|---|---|---|
| Low (< 5%) | 30,081 | 2.6% |
| Medium (5-15%) | 22,699 | 8.8% |
| High (>= 15%) | 8,723 | 24.9% |

Most important features (LightGBM gain): average external credit score, employer type,
loan term, external scores 3 and 2, goods price / loan amount, years employed, age.

Agent evaluation: 30 holdout cases (10 low, 10 medium, 10 high), model `gemini-3.5-flash-lite`,
run on 10 Dec 2026 (`eval/results/agent_eval.csv`, console output in `agent-logs/`).

| Agent result | Template baseline | Gemini agent |
|---|---|---|
| Called the tools before answering | n/a | 30/30 (`get_risk_score > get_top_reasons`) |
| Stated probability matches the model | 30/30 | 30/30 |
| No invented features (auto-check) | 30/30 | 30/30 |
| All 5 SHAP reasons mentioned | 30/30 | 30/30 |
| Average length | list format | about 102 words of plain sentences |
| Mean human scores (correct / clarity / no invented) | _fill after rating_ | _fill after rating_ |

The automatic check only proves faithfulness. Whether the agent text is clearer than the
template is judged by the two human raters (`eval/rubric.md`).

## Repo map

| Path | What |
|---|---|
| `src/creditrisk/data.py` | loading, feature engineering, split |
| `src/creditrisk/train.py` | LightGBM + logistic baseline, saves bundle |
| `src/creditrisk/explain.py` | TreeSHAP reasons, readable feature labels |
| `src/creditrisk/agent.py` | Gemini agent with tools, template baseline, faithfulness check |
| `src/creditrisk/evaluate.py` | model metrics, 30-case agent evaluation, summary |
| `app.py` | Streamlit MVP |
| `tests/` | pytest suite (synthetic data, Gemini mocked) |
| `PLAN.md`, `AGENTS.md`, `DECISIONS.md`, `REFLECTION.md`, `agent-logs/` | process documents |
| `AI_DECLARATION.md` | what AI tools were used and for what |

## Privacy and limits

- The data has no names, ID numbers, addresses or contact columns. `SK_ID_CURR` is a loan-application ID.
- Only the probability, risk band and SHAP reasons (feature label, value, direction) are sent to Gemini.
  No IDs and no full records are sent.
- `CODE_GENDER` is not used as a feature.
- This is a course project. It is not a lending tool, and its output must not be the only basis for a credit decision.
- No secrets are kept in the repo. `.env` is git-ignored.
