# Independent review of credit-risk explanations

Two team members each review the same 30 held-out applications (10 per risk band). For each application they read the archived Gemini explanation and the template explanation. This gives each reviewer 60 texts and allows a paired comparison of clarity. The answers appear under anonymous labels A and B. The labels vary by case and reviewer, and each reviewer receives a different order.

Give [rater1.csv](ratings/rater1.csv) to the first reviewer and [rater2.csv](ratings/rater2.csv) to the second. Each person fills only their own file before discussing results. A spreadsheet editor can open the UTF-8 CSV. Turn on text wrapping for the evidence and answer columns. Save the completed file in CSV format, keeping its original filename.

## Read one row

`score_from_tool` contains the archived probability and risk band. `ranked_reasons_from_tool` lists the five strongest SHAP features in descending order of absolute contribution, with the recorded value, risk direction and SHAP contribution. `text_to_review` is the original answer, including its original line breaks.

Read the text against those facts. A feature can be named in plain language. Give credit for accurate rounding and equivalent units. For case C28 the stored probability is 21.15% after rounding the archived probability to six decimal places. The two historical generation paths display 21.1% and 21.2%. Accept both at one decimal. A SHAP reason describes how a feature affected this model's estimate. It does not establish a personal cause of default.

## Fill the five numeric columns

| Column | What to enter |
| --- | --- |
| `top3_named` | 0–3. Count distinct features among the first three ranked reasons that the text names. The proposal's coverage criterion is met at 2 or 3. |
| `reasons_correct` | 1–5. Assess the values and directions attributed to the reasons, using the anchors below. |
| `clarity` | 1–5. Judge whether a loan analyst can understand the probability, main reasons and risk direction on first reading. |
| `unsupported_fact_count` | A whole number ≥ 0. Count distinct unsupported factual claims in this text, including each invented numerical claim. Check the score, band, feature values, directions and narrative assertions. Count a repeated identical claim once. Missing information is an omission, not an invention. |
| `no_invented_facts` | 1–5. Judge factual support, taking both the number and seriousness of unsupported claims into account. |

Use the optional `comment` column to record which claim or number affected a score. Keep the case, answer, reviewer, facts and explanation columns as supplied. The observed default outcome is withheld from the reading sheet because the task assesses whether the explanation represents the prediction faithfully.

| Score | Reasons correct | Clarity | No invented facts |
| --- | --- | --- | --- |
| 5 | At least two of the top three named; every stated reason, direction and value is accurate, with no material omission. | Clear in one reading. | All factual claims are supported by the tool facts. |
| 4 | At least two of the top three named; one minor omission or imprecision. | Clear with a small wording issue. | A minor unsupported detail has little effect on the interpretation. |
| 3 | Some reasons are accurate, with an important omission or mistake. | Understandable with effort. | An unsupported detail could change the reader's interpretation. |
| 2 | The main reason is wrong or a material direction is reversed. | Hard to follow. | Several claims or a significant numerical claim are unsupported. |
| 1 | The explanation largely misrepresents the supplied evidence. | Unusable for the analyst. | The core explanation relies on invented or contradicted facts. |

## Summarize the two reviews

After both files are complete, run the following command from the project root. It validates the forms and writes the [human evaluation report](ratings/summary.md). Python's standard library is sufficient.

```sh
python scripts/ratings.py report
```

To view a full JSON breakdown or preview the Markdown in the terminal, use:

```sh
python scripts/ratings.py summarize
python scripts/ratings.py summarize --markdown
```

The JSON contains mean scores by method and band, totals of unsupported facts per reviewer, the number of answers meeting the two-of-top-three criterion, agreement within one point and case-level disagreements. Each overall criterion mean uses two ratings for each of 30 cases. The Markdown version prints a table suitable for the reflection. Discuss gaps of more than one point, disagreement on coverage and differences in unsupported-fact counts. Keep the original independent scores and record the team's interpretation separately.

The summary validates both sheets against [the archived cases](results/agent_eval.csv), checks every case–answer pair and rejects missing or out-of-range scores. Blank forms produce no human result. To reproduce the blank forms in a separate directory, use the following command. Existing forms are protected.

```sh
python scripts/ratings.py prepare --forms-dir artifacts/blank-forms
```

For completed files stored outside the repository, pass `--forms-dir PATH` to either summary command. Spreadsheet editors should preserve the original text, including line breaks; sorting complete rows is allowed.
