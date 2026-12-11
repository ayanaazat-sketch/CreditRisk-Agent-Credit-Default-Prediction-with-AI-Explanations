# Working on CreditRisk Agent

Keep the feature list and labels under src/creditrisk consistent. Use the README commands to run the project from its root.

- Train on the development data and use its validation subset for early stopping. Reserve the outer 20% holdout for evaluation. Exclude the outcome and application identifier from predictors.
- Apply the same financial feature calculations to training records and analyst edits. Preserve original missing values until the user explicitly changes a field.
- External explanation tools receive the score, band and selected SHAP facts. Keep raw rows, application IDs, analyst questions and API credentials out of provider requests. Use the offline template or a mocked provider for tests.
- The two CSVs in eval/results and the archived model metrics are evidence from the recorded run. Write new experiments to artifacts/. Document the evaluation method and any change in wording or interpretation.
- A human reviewer enters their own scores. Record executable checks as such. Keep original scores, comments, dates and development logs attributable to their source.
- Add a factual entry to agent-logs for development assistance. Preserve dates of actual commits and runs.
