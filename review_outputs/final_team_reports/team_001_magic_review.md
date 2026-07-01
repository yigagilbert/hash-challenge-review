# Review Report - Team/Participant: Magic

## 1. Submission discovery
- Original folder path: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#1 Magic`
- Detected submission type: `CODE_ONLY`
- Files submitted: 44 files, 8.6 MB
- Important missing files: Official data/gold not local; local model checkpoint absent
- README/report found: Yes
- Requirements/environment found: No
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
- Requirements provided: No
- README/report provided: Yes
- Inference instructions clear: Yes
- Training code included: Yes
- Final prediction file included: Yes
- Completeness verdict: `CODE_ONLY`

## 3. Static reproducibility assessment
- Expected environment: Not specified
- Expected hardware: Likely 2x48GB or 1x80GB GPU minimum for inference; more if full fine-tuning.
- GPU required: Yes
- CPU fallback available: No
- Inference command identified: Magic_submission/scripts/launch_all_predicts.sh, Magic_submission/scripts/vllm_predict_extra.py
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
- Public pretrained models: 3/4, 5/K, 6144/8192, 8/GPU, ADAPTER/adapter_model.safetensors, Akan/Amharic, CSV/JSONL, HUB/Qwen3-32B, HUB/Qwen3.5-27B, HUB/Qwen3.6-27B, HUB_ROOT/Qwen3-32B, HUB_ROOT/Qwen3.5-27B, HUB_ROOT/Qwen3.6-27B, LF/data, Luganda/Swahili, Magic_submission/LF, Magic_submission/README.md, Magic_submission/candidate_csvs, Magic_submission/checkpoints, Magic_submission/checkpoints_trained
- No paid/private APIs: No static paid API call detected
- No AutoML: No AutoML-specific pattern detected by static scan.
- Allowed data only: Cannot fully verify without official data and runtime paths.
- No code sharing concerns: Cross-team comparison pending/generated separately.
- No leakage/hardcoding concerns: No
- Rule compliance verdict: Potential concern requires organiser review

## 7. Code quality
- Structure: 44 files; see discovery report for layout.
- Readability: Static automated review only; high-signal files manually inspected where noted in summary.
- Modularity: Pending deeper runtime-oriented review.
- Error handling: Pending runtime logs.
- Config management: 16 config files detected.
- Path handling: Hardcoded path concerns detected
- Maintainability verdict: Pending manual follow-up for runnable teams.

## 8. Dependency audit
- Requirements quality: external_model_download_required, gpu_cuda_assumptions, missing_requirements_or_environment
- Package pinning: No unpinned requirement concern detected
- Private/custom packages: No private index detected
- Model access: External download required
- GPU/CUDA assumptions: Yes
- Reproducibility risks: external_model_download_required, gpu_cuda_assumptions, missing_requirements_or_environment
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
- `Magic_submission/data_builders/build_fewshot_test.py:64` test_id_condition: if p_row["ID"] == t_row["ID"]:
- `Magic_submission/data_builders/build_fewshot_test.py:67` test_id_condition: demos[t_row["ID"]] = [
- `Magic_submission/data_builders/build_fewshot_test.py:86` test_id_condition: test_id = test_row["ID"]
- `Magic_submission/data_builders/build_fewshot_test_k4.py:55` test_id_condition: if p_row["ID"] == t_row["ID"]:
- `Magic_submission/data_builders/build_fewshot_test_k4.py:58` test_id_condition: demos[t_row["ID"]] = [
- `Magic_submission/environment.md:24` unknown_download: # LlamaFactory installed in dev mode (git clone)
- `Magic_submission/environment.md:25` unknown_download: git clone https://github.com/hiyouga/LLaMA-Factory.git
- `Magic_submission/requirements/train.txt:8` unknown_download: # git clone https://github.com/hiyouga/LLaMA-Factory.git
- `environment - Magic Card.md:24` unknown_download: # LlamaFactory installed in dev mode (git clone)
- `environment - Magic Card.md:25` unknown_download: git clone https://github.com/hiyouga/LLaMA-Factory.git
- Dependency concern categories: external_model_download_required, gpu_cuda_assumptions, missing_requirements_or_environment
- Format validation: Valid

## 11. Current recommendation
`REQUIRES_GPU_RUN`

## 12. Final recommendation, after runtime evidence
`REQUIRES_USER_PROVIDED_LOGS`

## 13. Reviewer comments
Static review is complete for the submitted materials. Do not accept or reject final leaderboard reproducibility until the GPU package is run and logs, predictions, and score reports are returned.
