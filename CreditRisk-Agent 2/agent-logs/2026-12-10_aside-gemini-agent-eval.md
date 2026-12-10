# Session: 2026-12-10 (evening), Aside (Claude-based browser agent)

**Goal:** run the real Gemini agent on the 30 evaluation cases.

**What the agent did**
1. Rewrote `agent.py`: an explicit agent loop over the Gemini REST API (standard library only) instead of the
   google-genai SDK. Moved feature labels to `labels.py` so the agent runs without numpy/pandas.
   Updated the mocked test: a scripted fake Gemini first asks for two tools, then answers from their results.
2. Re-ran the tests and the full training on the real data (Pyodide sandbox): **14 passed**, LightGBM ROC-AUC
   0.767 again (same seed, same result).
3. Used the team's Google AI Studio free-tier key (kept in `.env`, not committed). `gemini-2.5-flash` returned
   HTTP 404 "no longer available to new users" and recommended `gemini-3.5-flash-lite`, so we switched (DECISIONS D13).
4. Ran `python scripts/run_agent_eval.py eval/results/agent_eval_template.csv eval/results/agent_eval.csv`.

**Console output (summary line, unchanged):**
```
gemini: 30/30, auto pass: 30/30 -> eval/results/agent_eval.csv
```
Every one of the 30 lines showed `calls=get_risk_score > get_top_reasons`. All 30 texts mentioned all 5 reasons.

**Not done:** the human rating by two team members.
