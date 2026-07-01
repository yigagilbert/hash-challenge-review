# Review Report - Team/Participant: David

## 1. Submission discovery
- Original folder path: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#10 David`
- Detected submission type: `FULL_REPRODUCIBLE_SOLUTION`
- Files submitted: 98 files, 4.9 MB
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
- Expected environment: requirements - David L.txt
- Expected hardware: Likely 24GB to 48GB GPU memory for inference, depending on quantization.
- GPU required: Yes
- CPU fallback available: No
- Inference command identified: submission - David L/reproduce.sh, submission - David L/scripts/infer.py, submission - David L/scripts/infer_rag.py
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
- Public pretrained models: 0.347/0.422, 0.41/0.51, 0.5/0.5, 0.682/0.6076, 10.7910/DVN, 110/374, 187/744, ADAPTER/adapter_config.json, Aka/Eng_Gha, Aka_Gha/Lug_Uga, Akan/Luganda, Akan/Twi-capable, Amharic/Akan, BAAI/bge-m3, BAAI/bge-reranker-v2-m3, CPU/disk, Cohere2/Aya, CohereLabs/aya-101, CohereLabs/aya-expanse-8b, Davlan/afro-xlmr-large-76L
- No paid/private APIs: Concern requires review
- No AutoML: No AutoML-specific pattern detected by static scan.
- Allowed data only: Cannot fully verify without official data and runtime paths.
- No code sharing concerns: Cross-team comparison pending/generated separately.
- No leakage/hardcoding concerns: No
- Rule compliance verdict: Potential concern requires organiser review

## 7. Code quality
- Structure: 98 files; see discovery report for layout.
- Readability: Static automated review only; high-signal files manually inspected where noted in summary.
- Modularity: Pending deeper runtime-oriented review.
- Error handling: Pending runtime logs.
- Config management: 1 config files detected.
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
- `submission - David L/scripts/exp_judge_select2.py:6` solution_or_gold_file_reference: scores from phase B1 (judge_samples_b1_gold.csv) on the same questions.
- `submission - David L/scripts/exp_judge_select2.py:48` solution_or_gold_file_reference: b1 = pd.read_csv(OUT / "judge_samples_b1_gold.csv")  # ID,subset,sample_idx,text,judge,judge_norm,...
- `submission - David L/scripts/build_hash_family_augmentation.py:182` test_id_condition: if neighbor_id and neighbor_id in id_to_row:
- `submission - David L/scripts/build_v13.py:28` test_id_condition: v12.loc[mask, col] = v12.loc[mask, "ID"].map(pred_map)
- `submission - David L/scripts/build_v14_judgecol.py:61` test_id_condition: qs = [str(test.loc[i, "input"]) for i in sids]
- `submission - David L/scripts/build_v14_judgecol.py:78` test_id_condition: q=str(test.loc[r.ID, "input"])[:2000], ref=pseudo[r.ID][:3000],
- `submission - David L/scripts/build_v14_judgecol.py:98` test_id_condition: newllm = v13.loc[mask, "ID"].map(picks)
- `submission - David L/reproduce.sh:89` external_service: #   train-only (n=16 decode). Together they form v23's 4-way cross-base pool.
- `submission - David L/scripts/aya101_feas.py:12` external_service: tok=AutoTokenizer.from_pretrained("CohereLabs/aya-101")
- `submission - David L/scripts/aya101_feas.py:13` external_service: t0=time.time(); m=AutoModelForSeq2SeqLM.from_pretrained("CohereLabs/aya-101",quantization_config=bnb,device_map="cuda"); print(f"load {time.time()-t0:.0f}s")
- `submission - David L/scripts/compute_bpe_budget.py:22` external_service: tok = AutoTokenizer.from_pretrained("CohereLabs/aya-expanse-8b")
- `submission - David L/scripts/eval_aya101_aka.py:26` external_service: MODEL = "CohereLabs/aya-101"
- Dependency concern categories: external_model_download_required, gpu_cuda_assumptions, paid_or_external_api_reference
- Format validation: Valid

## 11. Current recommendation
`REQUIRES_GPU_RUN`

## 12. Final recommendation, after runtime evidence
`REQUIRES_USER_PROVIDED_LOGS`

## 13. Reviewer comments
Static review is complete for the submitted materials. Do not accept or reject final leaderboard reproducibility until the GPU package is run and logs, predictions, and score reports are returned.
