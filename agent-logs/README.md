# Development logs

Each entry describes the work and checks completed at the time. The later [model report](../reports/MODEL_EVALUATION.md), [human evaluation](../eval/ratings/summary.md) and [Codex evaluation](../eval/ai_ratings/summary.md) give the results of the follow-up work.

## Development sessions

- 9 December 2026 · Aside built the [first working version](2026-12-09_aside-full-repo.md).
- 10 December · Aside recorded [training on Home Credit data](2026-12-10_aside-real-data-training.md) and [the Gemini evaluation](2026-12-10_aside-gemini-agent-eval.md).
- 11 December · Aside recorded the [move to the repository root](2026-12-11_aside-repo-restructure.md). A separate [Codex entry](2026-12-11_codex-local.md) describes the local changes to the interface, explanation checker and review forms.
- 11–12 December · Aside reviewed the revision and ran 33 tests in Pyodide, which lacked Streamlit. The entry also covers checks on the two completed forms from 13–16 December. [Aside’s second opinion](2026-12-12_aside-second-opinion.md)

## Team reviews on 12 December

- Maksym Aidana checked the [model comparison](2026-12-12_aidana-model-check.md) and recorded ChatGPT assistance with [retraining](2026-12-12-retraining.md) and [diagnostics](2026-12-12-model-diagnostics.md).
- Azat Ayana described the [checker error, correction and upload](2026-12-12_ayana-review.md).
- Toishybekova Arailym checked [offline replay of case 23](2026-12-12_arailym-offline-demo.md).

## Documentation work on 16 December

Codex restored the three Aside logs from 9–10 December and verified that their contents match the Git originals. The local project archive supplied the 11 December Codex entry and Ayana’s 12 December account. The latter now names Aside as the tool used for the second opinion and identifies Codex as the implementer of the fix. [Original logs on GitHub](https://github.com/ayanaazat-sketch/CreditRisk-Agent-Credit-Default-Prediction-with-AI-Explanations/tree/1c63587b63b6a00bfd29fb99fbbf3876cf7b25e0/CreditRisk-Agent%202/agent-logs)

The team supplied Aside’s accounts of the repository move and the second opinion. Codex edited the 11 December entry to describe the file changes recorded in the eight commits. The second opinion is reproduced as supplied.

Aside and Codex each ran `python scripts/ratings.py report` and obtained the same scores. The summary uses the exact bytes of the forms at commit `32845d5`, including the UTF-8 byte order mark in `rater2.csv`. After verifying that `eval/rater1.csv` was identical to `eval/ratings/rater1.csv`, Codex removed the duplicate. Codex also helped update the [reflection](../REFLECTION.md) and [AI-use declaration](../AI_DECLARATION.md).

Codex ran the full suite on Python 3.12, including the Streamlit test in `tests/test_app.py`. All 34 tests and 5 subtests passed. LightGBM and pandas each issued a deprecation warning. Codex trained the sample model on 5,000 synthetic applications and ran Streamlit locally with the offline template.
