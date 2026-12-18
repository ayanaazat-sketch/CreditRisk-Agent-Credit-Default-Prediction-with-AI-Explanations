# AI-use declaration

Group 3 · CSS4007-ENG-5 · CreditRisk Agent

## From the proposal to development

We listed Claude Code because we planned to use a paid subscription for planning and the main implementation. We expected Codex to handle smaller tasks and listed GitHub Copilot Free for members without a subscription. In practice we used Aside, a browser agent based on Claude, for the initial build, then Codex for substantial revisions and checks. We did not use Claude Code or Copilot for this project. [Proposal, section 3](Proposal_CreditRisk_Agent-1.docx) · [Decision record](DECISIONS.md) · [Development logs](agent-logs/README.md)

## What each tool did

| Tool | Recorded use |
| --- | --- |
| Aside | Built the initial Python package, Streamlit interface, tests and documents. Obtained the Home Credit data, trained the models and ran the Gemini evaluation. Moved the project to the repository root, checked the Codex revision and later verified both completed review forms. [Repository move](agent-logs/2026-12-11_aside-repo-restructure.md) · [Second opinion](agent-logs/2026-12-12_aside-second-opinion.md) |
| OpenAI Codex | Revised the what-if calculations, local question handling, explanation checker and tests. Checked the archived cases against the source data, prepared the A/B review forms and report generator, recovered logs and helped draft the team’s reflections and declaration. [Implementation record](agent-logs/2026-12-11_codex-local.md) |
| Google Gemini | Generated the 30 archived explanations through the application's risk-score and SHAP-reason tools. The recorded tool calls and both versions of each answer are available for inspection. [Recorded cases](eval/results/agent_eval.csv) |
| ChatGPT | Assisted Aidana with full-data retraining, diagnostic plots, age-group error analysis and the model report. [Retraining](agent-logs/2026-12-12-retraining.md) · [Diagnostics](agent-logs/2026-12-12-model-diagnostics.md) |

## Who scored the explanations

Two sessions of Codex each scored and commented on all 60 explanations. Their files are in `eval/ai_ratings/`. The two sessions used the same AI system. [Codex ratings](eval/ai_ratings/summary.md)

Ayana and Arailym submitted separate forms in `eval/ratings/`. On 16 December Codex ran the report generator on those final forms. Only the two team members’ scores contribute to the human results. [Human ratings and file hashes](eval/ratings/summary.md)

## Personal declarations

**Maksym Aidana.** I compared the README figures with the saved metrics and supplied the dataset for the ChatGPT-assisted rerun. [Model comparison](agent-logs/2026-12-12_aidana-model-check.md)

**Azat Ayana.** I identified the percentage-only error in the explanation checker. Codex implemented the fix. I asked Aside for a second opinion and uploaded the revision. I submitted the first review form. [Review and upload](agent-logs/2026-12-12_ayana-review.md) · [Rater 1](eval/ratings/rater1.csv)

**Toishybekova Arailym.** I checked the offline replay of case 23 without direct AI assistance and updated the demo instructions. I submitted and revised the second review form. [Offline check](agent-logs/2026-12-12_arailym-offline-demo.md) · [Rater 2](eval/ratings/rater2.csv)
