# CreditRisk Agent

Group 3 · CSS4007-ENG-5 · Narxoz University

A loan analyst can select a Home Credit application, inspect a LightGBM estimate of default risk, read the largest SHAP contributions, and compare an edited scenario with the original. The interface offers a template explanation, a Gemini explanation using tools, and an optional local Ollama explanation. A separate local question box answers supported questions about the displayed model result.

## Inspect a recorded case immediately

From the project folder, run the command below with Python 3.10 or newer. It prints the recorded score, top reasons, template and Gemini texts for one real holdout case and answers the question locally. Change the case number to inspect any of the 30 examples. This replay needs only Python's standard library. The interactive demo below supports editing inputs and computing new predictions.

```sh
python scripts/audit_explanations.py --case 23 --question "Which factors lower risk?"
```

## Start a synthetic demo

Open a terminal in a fresh clone or in the extracted project folder containing this README. Use Python 3.10 or newer (3.12 recommended) and run:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python scripts/make_sample_data.py
python -m creditrisk.train --sample
python -m streamlit run app.py
```

On Windows PowerShell activate with `.venv\Scripts\Activate.ps1`. The first two install commands require access to your Python package source. LightGBM also needs its OpenMP runtime on platforms where the wheel relies on a system runtime. The sample generates 5,000 synthetic applications. The template explanation, local questions and what-if edits work offline once the dependencies are available.

Pick an application and check its probability and risk band. Try **Which factors lower risk?** Then edit a field such as external credit score 2 and ask **What changed?** The application compares the same case before and after the edit. Disabling an override restores the original value, including missing values. The displayed differences are model responses to edits and do not establish the causal effect of a financial decision.

### Check the demo

With the offline template selected, click **Explain** and check that the explanation refers to the displayed application. Change external credit score 2 under **What-if fields**, compare the original and updated values, and ask **What changed?** Remove the override to return to the original case. The saved case replay above uses historical inputs, so its score can differ from the synthetic demo.

If macOS reports a missing `libomp.dylib`, install the OpenMP runtime and restart the terminal. If Python reports that it cannot import `creditrisk`, check that the active environment is the one where you installed the project. Run `python -m pytest -q` from the project root to check the application and model tests.

## Explanation providers

- **Template** works without a key. It uses the same score and five SHAP reasons as the other providers.
- **Gemini** uses `get_risk_score` and `get_top_reasons`, with an optional tool for feature descriptions. Copy `.env.example` to `.env`, add your own `GEMINI_API_KEY` and select the Gemini provider in the UI. Only derived facts needed for the explanation are shared, including displayed feature values. Analyst questions, identifiers and full application rows stay local.
- **Local Ollama** uses an already running localhost Ollama service and an installed local model. Set `OLLAMA_MODEL` to that model's tag. Select Ollama in the UI. It gets the same structured case facts. Requests do not automatically download a model. When the chosen provider is unavailable, the app identifies the template fallback.

## Reproduce the model experiment

Place the full `application_train.csv` in `data/`. It is a 2018 Home Credit competition dataset. The source documentation includes the file size, hash and matching checks for the archived examples. [Data provenance](data/README.md)

```sh
python scripts/check_source_data.py data/application_train.csv
python -m creditrisk.train
python -m creditrisk.evaluate --no-llm
python -m pytest -q
```

Training writes the active bundle and holdout under `artifacts/`. Training another dataset in the same working folder replaces these two local files. Use separate folders to retain both models. Evaluation writes a new run to `artifacts/evaluation/` and preserves the archived results. To evaluate Gemini on the original 30 inputs using your key, run `python scripts/run_agent_eval.py eval/results/agent_eval_template.csv`. This can use provider quota.

The outer split is stratified 80/20 with seed 42. A further 10% of the development split supplies early stopping. The model uses neither the outcome nor the application ID as a feature. The logistic regression uses the same model inputs as LightGBM. The thresholds for low, medium and high risk are 5% and 15%.

## Results

The archived 10 December experiment used **307,511** applications. The held-out sample contains **61,503** applications with **4,965** defaults (8.07%). The following figures come from that archived training run. The source-file check independently matched the observed outcome and all five displayed feature values for every archived explanation case. [Training metrics](eval/results/model_metrics.json) · [Source-file check](eval/results/source_check.json)

| Holdout metric | LightGBM | Logistic regression | Constant score |
| --- | ---: | ---: | ---: |
| ROC AUC | 0.7667 | 0.7446 | 0.5000 |
| Average precision | 0.2576 | 0.2299 | 0.0807 |

Average precision is the statistic labelled `pr_auc` in the saved file. The recorded model stopped at 344 trees. Newly trained bundles also report results by age group, including the number of cases and outcomes, Brier score, and false-positive and false-negative rates at the high-risk threshold. A missing denominator is reported as null. The original run predates this addition. The [full-data rerun](reports/extended/README.md) includes error rates by age group at the 15% threshold.

### How well do the explanations match the model?

Thirty distinct holdout cases were selected, ten per risk band. Each has the original template text and a stored Gemini text, plus the score and ranked SHAP tool facts. The archive records the score and reasons tools for every Gemini case. This case-balanced sample is appropriate for inspecting explanations across bands. Population-wide model metrics use the full holdout.

| New automated check on archived texts | Template | Gemini |
| --- | ---: | ---: |
| At least two of the top three feature labels mentioned | 30/30 | 30/30 |
| Passed the stricter checks | 29/30 | 27/30 |
| Needs a reader to resolve rounding or wording | 1/30 | 3/30 |
| Clear mechanical failure | 0/30 | 0/30 |

The case checks cover the displayed probability, band, known feature labels, explicit values, risk directions and unsupported numbers. The earlier checker returned 30/30 for both methods and could pass an answer containing only the percentage. The new check catches that omission. A review flag describes ambiguity in the stored text or precision. Human reviewers still decide clarity, semantic correctness and the number of unsupported claims. [Automatic audit](eval/results/automatic_audit.json)

```sh
python scripts/audit_explanations.py
python scripts/ratings.py report
```

The second command validates both completed forms and writes the human evaluation report. Both reviewers rated the template clearer on average (4.78/5 overall vs 4.33/5 for Gemini). Both methods scored 5/5 for correctness of reasons and factuality. [Human evaluation report](eval/ratings/summary.md) · [Rater 1](eval/ratings/rater1.csv) · [Rater 2](eval/ratings/rater2.csv) · [Rubric](eval/rubric.md)

## Scope and authorship

The data describe historical loan applications. Current populations, lending policies or missing credit scores may differ. SHAP describes how this fitted model uses a feature. Neither a ranking score nor a local explanation establishes suitability for a credit decision. Excluding gender alone establishes no fairness guarantee. The archived evaluation includes coded IDs, outcomes and selected feature values; keep these separate from personally identifiable records and provider prompts.

The course code freeze was 6 December 2026. The public commits and the evaluations described here are dated after that milestone. [Plan and assigned roles](PLAN.md) · [Decision record](DECISIONS.md) · [Reflection](REFLECTION.md) · [AI-use declaration](AI_DECLARATION.md) · [Development logs](agent-logs/README.md) · [Repository instructions](AGENTS.md)

The original group proposal records the intended user, dataset, evaluation criteria and assigned roles. [Project proposal](Proposal_CreditRisk_Agent-1.docx)

## Extended model analysis

The AI-assisted retraining on the supplied real dataset reproduced the archived AUC results. See [model report](reports/MODEL_EVALUATION.md) and [extended diagnostics](reports/extended/README.md). After full-data training, run `python scripts/extended_analysis.py` from the repository root. The notebook `Model_Analysis.ipynb` is an optional wrapper; it has not been executed separately.
