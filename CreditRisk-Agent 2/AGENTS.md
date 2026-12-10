# AGENTS.md

Instructions for AI coding agents (Claude Code, Codex, Copilot, Aside) working in this repo.

## Project
CreditRisk Agent: LightGBM default model + Gemini agent explaining SHAP reasons. Python 3.10+.
Code lives in `src/creditrisk/`, the app is in `app.py`, and the tests are in `tests/`.

## Commands
- Install: `pip install -r requirements.txt && pip install -e .`
- Tests: `pytest` (must pass before every commit)
- Train: `python -m creditrisk.train [--sample] [--nrows N]`
- Evaluate: `python -m creditrisk.evaluate [--no-llm]`
- App: `streamlit run app.py`

## Rules
1. Never commit data files, `.env`, API keys or model artifacts (see `.gitignore`).
2. Do not use `CODE_GENDER` or other protected attributes as features.
3. Send only the probability, band and SHAP reasons to the LLM. Never send IDs or full rows.
4. The 20% holdout (seed 42) must never be used for training or tuning.
5. Keep the feature list in `config.py` and the labels in `explain.FEATURE_LABELS` in sync.
6. Any change to the agent prompt or tools needs a re-run of the evaluation and a note in `DECISIONS.md`.
7. Tests must not call the network. Mock Gemini as in `tests/test_agent.py`.
8. Make small commits with clear messages. Each session gets a log in `agent-logs/`.

## Style
Plain functions, type hints, short docstrings. No notebooks in `src/`.
