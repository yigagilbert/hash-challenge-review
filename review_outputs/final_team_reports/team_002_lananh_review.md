# Review Report - Team/Participant: LanAnh

## 1. Submission discovery
- Original folder path: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#2 LanAnh`
- Detected submission type: `FULL_REPRODUCIBLE_SOLUTION`
- Files submitted: 347 files, 6.2 MB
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
- Expected environment: final_submission/LlamaFactory/pyproject.toml, final_submission/pyproject.toml, pyproject - Lan Anh.toml
- Expected hardware: Likely 2x48GB or 1x80GB GPU minimum for inference; more if full fine-tuning.
- GPU required: Yes
- CPU fallback available: Yes
- Inference command identified: final_submission/LlamaFactory/src/llamafactory/launcher.py, final_submission/LlamaFactory/src/llamafactory/v1/core/utils/inference_engine.py, final_submission/LlamaFactory/src/llamafactory/v1/launcher.py, final_submission/LlamaFactory/src/llamafactory/webui/components/infer.py, final_submission/pipeline/batch_infer.py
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
- Public pretrained models: 1/2, 1/3, 1/4, 2/3, 3/4, 4.0.0/src, 4/8, 4/8-bit, 5/6, 5/N, 77476af84cc074edf5a6437f8d5ea418d7a54916/verl, 8/4, AI-ModelScope/Jamba-v0.1, AI-ModelScope/Mistral-7B-Instruct-v0.1, AI-ModelScope/Mistral-7B-Instruct-v0.2, AI-ModelScope/Mistral-7B-v0.1, AI-ModelScope/Mistral-7B-v0.2-hf, AI-ModelScope/Mistral-Nemo-Instruct-2407, AI-ModelScope/Mixtral-8x22B-Instruct-v0.1, AI-ModelScope/Mixtral-8x22B-v0.1
- No paid/private APIs: Concern requires review
- No AutoML: No AutoML-specific pattern detected by static scan.
- Allowed data only: Cannot fully verify without official data and runtime paths.
- No code sharing concerns: Cross-team comparison pending/generated separately.
- No leakage/hardcoding concerns: No
- Rule compliance verdict: Potential concern requires organiser review

## 7. Code quality
- Structure: 347 files; see discovery report for layout.
- Readability: Static automated review only; high-signal files manually inspected where noted in summary.
- Modularity: Pending deeper runtime-oriented review.
- Error handling: Pending runtime logs.
- Config management: 105 config files detected.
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
- `final_submission/pipeline/batch_infer.py:15` id_to_answer_mapping: _GPU_MEMORY_UTILIZATION = 0.85  # hardcoded for LanAnh runs
- `final_submission/LlamaFactory/src/llamafactory/chat/hf_engine.py:195` test_id_condition: if key == "second_per_grid_ts":  # qwen2.5vl special case
- `final_submission/LlamaFactory/src/llamafactory/data/collator.py:187` test_id_condition: if "second_per_grid_ts" in mm_inputs:  # for qwen2vl
- `final_submission/LlamaFactory/src/llamafactory/data/mm_plugin.py:286` test_id_condition: if not is_valid_image(frame) and not isinstance(frame, dict) and not os.path.exists(frame):
- `final_submission/LlamaFactory/src/llamafactory/data/mm_plugin.py:1229` test_id_condition: if "valid_image_nums_ls" in kwargs:
- `final_submission/LlamaFactory/src/llamafactory/data/mm_plugin.py:1260` test_id_condition: if "valid_audio_nums_ls" in kwargs:
- `README - Lan Anh.md:60` external_service: together with `LlamaFactory/configs/lananh/ds_z3_config.json` (the DeepSpeed
- `final_submission/LlamaFactory/examples/README.md:213` external_service: #### Launch OpenAI-style API
- `final_submission/LlamaFactory/examples/README_zh.md:213` external_service: #### 启动 OpenAI 风格 API
- `final_submission/LlamaFactory/src/llamafactory/api/app.py:79` external_service: api_key = os.getenv("API_KEY")
- `final_submission/LlamaFactory/src/llamafactory/api/app.py:82` external_service: async def verify_api_key(auth: Annotated[HTTPAuthorizationCredentials | None, Depends(security)]):
- `final_submission/LlamaFactory/src/llamafactory/api/chat.py:131` unknown_download: image_stream = requests.get(image_url, stream=True).raw
- `final_submission/LlamaFactory/src/llamafactory/api/chat.py:144` unknown_download: video_stream = requests.get(video_url, stream=True).raw
- `final_submission/LlamaFactory/src/llamafactory/api/chat.py:157` unknown_download: audio_stream = requests.get(audio_url, stream=True).raw
- `final_submission/LlamaFactory/src/llamafactory/chat/sglang_engine.py:118` unknown_download: response = requests.get(f"{self.base_url}/get_model_info", timeout=5)
- `final_submission/LlamaFactory/src/llamafactory/data/parser.py:20` unknown_download: from huggingface_hub import hf_hub_download
- Dependency concern categories: external_model_download_required, gpu_cuda_assumptions, paid_or_external_api_reference
- Format validation: Valid

## 11. Current recommendation
`REQUIRES_GPU_RUN`

## 12. Final recommendation, after runtime evidence
`REQUIRES_USER_PROVIDED_LOGS`

## 13. Reviewer comments
Static review is complete for the submitted materials. Do not accept or reject final leaderboard reproducibility until the GPU package is run and logs, predictions, and score reports are returned.
