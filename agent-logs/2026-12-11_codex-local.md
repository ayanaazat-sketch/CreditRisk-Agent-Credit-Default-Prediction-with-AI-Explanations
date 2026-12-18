# Local revision, 11 December 2026

OpenAI Codex worked from public commit `8d6afe2267f5e3e70246df5b080a5c69105c9cec` and the group proposal. The project was prepared locally. Earlier experiment sheets, model metrics, and the three historical development entries retain their original contents.

- The analyst interface now recomputes related financial inputs after an edit and supports questions about the displayed estimate. The original and edited feature pipelines were also compared on 200 sample rows.
- The explanation audit now checks the risk band, displayed probability and coverage of the strongest reasons, and compares explicit feature claims with the tool facts. Rechecking all recorded texts yielded 27 passes and 3 manual reviews for Gemini, and 29 passes and 1 manual review for the template. Offline replay displays either system's stored text alongside the underlying facts.
- The full Home Credit CSV was retrieved from the mirror documented in the data notes. The size and SHA-256 matched the reference. The checker found the observed outcomes for all 30 stored cases and verified all 150 displayed feature values. This checks the input data and the stored case alignment.
- Two separately ordered rating forms and a validating report generator were prepared. Tests use temporary scores and temporary files. The delivered forms contain no reviewer judgments.
- Twenty-eight test cases ran using Python's standard-library test runner with the available pandas and NumPy installation. They cover feature calculations, edits, analyst questions, agent tools and fallback, explanation checks, source-file validation, age-group metrics, and human evaluation forms. The two forms and both new audit JSON files reproduced from the source files. All Python modules compiled.
- The package index was unreachable during the local check. Full LightGBM training, the complete pytest suite and the Streamlit browser test were not rerun here. Provider tests used a scripted response or a missing key. Newly computed age-group performance for the full dataset is pending a training run. The published experimental values in the README come from the archived run.

Codex also prepared the first-person draft passages marked for group review. Two independent evaluations, individual contribution statements and the group's interpretation depend on the actual participants.
