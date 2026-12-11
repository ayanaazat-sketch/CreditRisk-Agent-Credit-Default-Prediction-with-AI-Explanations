# DECISIONS

Team decisions, with reasons. These are choices we made, not facts about the data.

| # | Decision | Why | Alternatives |
|---|---|---|---|
| D1 | Use only `application_train.csv` | Fits the time we have. One table keeps the agent's reasons easy to read | Join bureau/previous_application (better AUC, harder to explain) |
| D2 | LightGBM | Handles missing values and categories natively, fast, exact TreeSHAP | CatBoost (similar), logistic regression (kept as the baseline) |
| D3 | Drop `CODE_GENDER` | Fairness: the reasons shown to a loan officer must not include gender | Keep it for a small AUC gain |
| D4 | SHAP via LightGBM `pred_contrib` instead of the `shap` package | Exact same TreeSHAP values, one less heavy dependency, easier install | `shap.TreeExplainer` |
| D5 | Risk bands: low < 5%, medium 5-15%, high >= 15% | Base default rate is about 8%, so "medium" sits around it | Single 50% threshold (useless at 8% base rate) |
| D6 | Gemini gets tools that return only the score and reasons | Privacy, and it limits what the model can invent | Put the whole row in the prompt |
| D7 | Template explanation as the agent baseline and as the fallback | Gives a fair comparison point and keeps the app working without a key | No baseline |
| D8 | Automatic faithfulness check plus two human raters on 30 cases (10/10/10) | The automatic check catches clear errors, and humans judge clarity | Human scoring only |
| D9 | Stratified 80/20 split, seed 42, with 10% of train used for early stopping | Reproducible, and the holdout stays untouched | k-fold CV |
| D10 | Synthetic sample data for tests | Tests run without Kaggle or network | Commit a slice of the real data (not allowed) |
| D11 | Days converted to years (age, years employed), 365243 flagged as missing | Readable reasons. 365243 is a placeholder in the data | Keep raw days |
| D12 | Agent loop written out by hand over the Gemini REST API (standard library), not the google-genai SDK | Every step (model asks for a tool, we run it, we send the result back) is visible and testable; fewer dependencies | SDK automatic function calling |
| D13 | Model `gemini-3.5-flash-lite` | `gemini-2.5-flash` returned "no longer available to new users" for our new key on 10 Dec 2026; this is the model Google recommended in that error | gemini-3.5-flash |
