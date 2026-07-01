# Review Report - Team/Participant: Nailiw

## 1. Submission discovery
- Original folder path: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#3 Nailiw`
- Detected submission type: `FULL_REPRODUCIBLE_SOLUTION`
- Files submitted: 32 files, 4.3 MB
- Important missing files: Official data/gold not local; local model checkpoint absent
- README/report found: Yes
- Requirements/environment found: Yes
- Code files found: Yes
- Notebook files found: No
- Model/checkpoint files found: No
- Prediction files found: Yes
- Inference entry point found: Yes
- Training code found: Yes
- Suspicious/unusual files: None detected by filename

## 2. Static completeness review
- Code submitted: Yes
- Model submitted/downloadable: Yes
- Requirements provided: Yes
- README/report provided: Yes
- Inference instructions clear: Yes
- Training code included: Yes
- Final prediction file included: Yes
- Completeness verdict: `FULL_REPRODUCIBLE_SOLUTION`

## 3. Static reproducibility assessment
- Expected environment: Nailiw_Solution/pyproject.toml, pyproject - Hùng Phạm Vũ.toml
- Expected hardware: GPU required, memory requirement not inferable from static scan.
- GPU required: Yes
- CPU fallback available: No
- Inference command identified: Nailiw_Solution/scripts/run_all.sh, Nailiw_Solution/stages/04_vllm_generate.py
- Evaluation command identified: `run_official_evaluation_wrapper.py` with official metric scripts; gold/reference CSV required.
- Manual assumptions: official data/reference files and any missing model checkpoints must be supplied or downloaded exactly as documented.
- GPU run package created: Yes
- Runtime status: Pending GPU/user-provided logs.
- Static reproducibility verdict: `REQUIRES_GPU_RUN`

## 4. Runtime evidence, if provided
- Environment used: Not provided
- Hardware used: Not provided
- Installation command: Not run locally
- Inference command: Not run locally
- Runtime: Not available
- Manual edits required: Not available
- Did inference complete? Pending GPU run
- Generated prediction file: Pending GPU run
- Runtime reproducibility verdict: `REQUIRES_USER_PROVIDED_LOGS`

## 5. Score reproduction, if runtime results are provided
- Leaderboard score: Not available in local files for this team
- Recomputed ROUGE-1 F1: Pending
- Recomputed ROUGE-L F1: Pending
- Recomputed LLM-as-a-Judge: Pending
- Recomputed AfroLM/BERTScore, if applicable: Optional/local metric only; not in challenge page weighting.
- Final recomputed weighted score: Pending
- Difference from leaderboard: Pending leaderboard/team score and runtime score.
- Would rank change? Pending.
- Score verdict: Runtime evidence pending.

## 6. Rule compliance
- Open/free tools: Static review only; verify model/API access during GPU run.
- Public pretrained models: McGill-NLP/AfriE5-Large-instruct, Nailiw_Solution/README.md, Nailiw_Solution/lib, Nailiw_Solution/pyproject.toml, Nailiw_Solution/recipes, Nailiw_Solution/requirements, Nailiw_Solution/scripts, Nailiw_Solution/stages, STI/HIV, adapters/exp0, bin/activate, chrF/RRF, data/train_exp0.jsonl, download.pytorch.org/whl, ids/sentences, lib/retrieval.py, mnt/zindi, models/base, raw/Train.csv, raw/Wikipedia.csv
- No paid/private APIs: Concern requires review
- No AutoML: No AutoML-specific pattern detected by static scan.
- Allowed data only: Cannot fully verify without official data and runtime paths.
- No code sharing concerns: Cross-team comparison pending/generated separately.
- No leakage/hardcoding concerns: No
- Rule compliance verdict: Potential concern requires organiser review

## 7. Code quality
- Structure: 32 files; see discovery report for layout.
- Readability: Static automated review only; high-signal files manually inspected where noted in summary.
- Modularity: Pending deeper runtime-oriented review.
- Error handling: Pending runtime logs.
- Config management: 14 config files detected.
- Path handling: Hardcoded path concerns detected
- Maintainability verdict: Pending manual follow-up for runnable teams.

## 8. Dependency audit
- Requirements quality: external_model_download_required, gpu_cuda_assumptions, paid_or_external_api_reference
- Package pinning: No unpinned requirement concern detected
- Private/custom packages: No private index detected
- Model access: External download required
- GPU/CUDA assumptions: Yes
- Reproducibility risks: external_model_download_required, gpu_cuda_assumptions, paid_or_external_api_reference
- Dependency verdict: Requires clarification/review

## 9. Manual prediction audit, if predictions are available
- Same-language answering: Pending manual sample review.
- Medical correctness: Pending manual sample review.
- Completeness: Pending manual sample review.
- Hallucination risk: Pending manual sample review.
- Sensitive health question handling: Pending manual sample review.
- Generic/repeated outputs: Pending manual sample review.
- Manual audit verdict: Valid

## 10. Concerns and evidence
- `Nailiw_Solution/stages/01_build_corpus.py:5` external_service: single JSONL of OpenAI-style {messages: [...]} rows that downstream stages
- Dependency concern categories: external_model_download_required, gpu_cuda_assumptions, paid_or_external_api_reference
- Format validation: Valid

## 11. Current recommendation
`REQUIRES_GPU_RUN`

## 12. Final recommendation, after runtime evidence
`REQUIRES_USER_PROVIDED_LOGS`

## 13. Reviewer comments
Static review is complete for the submitted materials. Do not accept or reject final leaderboard reproducibility until the GPU package is run and logs, predictions, and score reports are returned.
