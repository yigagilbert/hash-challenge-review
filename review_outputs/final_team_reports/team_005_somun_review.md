# Review Report - Team/Participant: Somun

## 1. Submission discovery
- Original folder path: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#5 Somun`
- Detected submission type: `FULL_REPRODUCIBLE_SOLUTION`
- Files submitted: 19 files, 4.3 MB
- Important missing files: Official data/gold not local; local model checkpoint absent
- README/report found: Yes
- Requirements/environment found: Yes
- Code files found: Yes
- Notebook files found: No
- Model/checkpoint files found: No
- Prediction files found: Yes
- Inference entry point found: Yes
- Training code found: No
- Suspicious/unusual files: None detected by filename

## 2. Static completeness review
- Code submitted: Yes
- Model submitted/downloadable: Yes
- Requirements provided: Yes
- README/report provided: Yes
- Inference instructions clear: Yes
- Training code included: No
- Final prediction file included: Yes
- Completeness verdict: `FULL_REPRODUCIBLE_SOLUTION`

## 3. Static reproducibility assessment
- Expected environment: requirements-train - Ngọc Phạm.txt, submission_0.72/requirements-agg.txt, submission_0.72/requirements-serve.txt, submission_0.72/requirements-train.txt
- Expected hardware: Likely 2x48GB or 1x80GB GPU minimum for inference; more if full fine-tuning.
- GPU required: Yes
- CPU fallback available: No
- Inference command identified: submission_0.72/generate_rag_datasets.py, submission_0.72/vllm_inference.py, submission_0.72/vote_exps.py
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
- Public pretrained models: 14B/27B, GPUs/terminals, McGill-NLP/AfriE5-Large-instruct, Qwen/Qwen3-14B, Qwen/Qwen3-32B, Qwen/Qwen3.5-27B, Qwen3/Qwen3.5, STI/HIV, configs/qwen35_27b_k5.yaml, configs/qwen3_14b_k3.yaml, configs/qwen3_14b_k5.yaml, configs/qwen3_32b_k5.yaml, data/Test.csv, data/Train.csv, data/Val.csv, download.pytorch.org/whl, hub/Qwen3-14B, hub/Qwen3-32B, hub/Qwen3.5-27B, k/total
- No paid/private APIs: No static paid API call detected
- No AutoML: No AutoML-specific pattern detected by static scan.
- Allowed data only: Cannot fully verify without official data and runtime paths.
- No code sharing concerns: Cross-team comparison pending/generated separately.
- No leakage/hardcoding concerns: No
- Rule compliance verdict: Potential concern requires organiser review

## 7. Code quality
- Structure: 19 files; see discovery report for layout.
- Readability: Static automated review only; high-signal files manually inspected where noted in summary.
- Modularity: Pending deeper runtime-oriented review.
- Error handling: Pending runtime logs.
- Config management: 3 config files detected.
- Path handling: Hardcoded path concerns detected
- Maintainability verdict: Pending manual follow-up for runnable teams.

## 8. Dependency audit
- Requirements quality: external_model_download_required, gpu_cuda_assumptions, private_package_index
- Package pinning: No unpinned requirement concern detected
- Private/custom packages: Concern
- Model access: External download required
- GPU/CUDA assumptions: Yes
- Reproducibility risks: external_model_download_required, gpu_cuda_assumptions, private_package_index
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
- Dependency concern categories: external_model_download_required, gpu_cuda_assumptions, private_package_index
- Format validation: Valid

## 11. Current recommendation
`REQUIRES_GPU_RUN`

## 12. Final recommendation, after runtime evidence
`REQUIRES_USER_PROVIDED_LOGS`

## 13. Reviewer comments
Static review is complete for the submitted materials. Do not accept or reject final leaderboard reproducibility until the GPU package is run and logs, predictions, and score reports are returned.
