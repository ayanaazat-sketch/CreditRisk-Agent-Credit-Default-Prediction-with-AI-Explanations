# Session: 2026-12-10, Aside (Claude-based browser agent)

**Goal:** download the real Kaggle data, train the model and fill the README results.

**What the agent did**
1. Accepted the Home Credit competition rules on the Kaggle account and downloaded `application_train.csv` only
   (166 MB, 307,511 rows). The file is not committed.
2. Ran `creditrisk.train` on the full file in a Pyodide (WebAssembly Python) sandbox. Training took 77 s.
3. Results on the 20% holdout: LightGBM ROC-AUC 0.767 / PR-AUC 0.258, logistic baseline 0.745 / 0.230,
   constant 0.500 / 0.081. Actual default rate by band: low 2.6%, medium 8.8%, high 24.9%.
4. Built the 30-case evaluation sheet (10/10/10) in template mode. The auto-check passed 30/30.

**Not done:** Gemini agent run (needs the team's API key) and the human rating.
