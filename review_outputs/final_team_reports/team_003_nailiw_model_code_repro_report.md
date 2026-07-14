# #3 Nailiw - Model, Method, Artifact, And Reproducibility Report

Report date: 2026-07-14

Reviewer status: static code and artifact review only. Inference was not tested because the participant did not provide trained checkpoints or a Hugging Face model repository, and the review team is not retraining models.

## Executive Verdict

Nailiw submitted a coherent, staged training and inference pipeline plus a valid final prediction CSV. The code describes a ten-adapter LoRA ensemble over Qwen and Gemma backbones, followed by character-level rank fusion. The solution is technically plausible and reasonably well documented.

However, the trained LoRA adapters were not provided. The email evidence recorded in `review_workspace/artifact_registry.json` states that the checkpoints are no longer stored and that reviewers should rerun fine-tuning. Because retraining is out of scope, we cannot test inference, verify generated-vs-submitted alignment, or confirm that the submitted code reproduces the leaderboard result.

Recommended final status: `UNVERIFIED_RUNTIME_REPRODUCIBILITY - MISSING TRAINED CHECKPOINTS`.

## Evidence Reviewed

- Original submission: `Code review/#3 Nailiw`
- Main documentation: `Code review/#3 Nailiw/README - Hùng Phạm Vũ.md`
- Solution code: `Code review/#3 Nailiw/Nailiw_Solution`
- Static review: `review_outputs/final_team_reports/team_003_nailiw_review.md`
- Artifact registry: `review_workspace/artifact_registry.json`
- Submitted CSV validation: `review_workspace/submissions/team_003_nailiw/reports/format_validation.md`

## Model And Method Summary

The submitted method trains ten supervised LoRA adapters and fuses their predictions.

Backbone families:

| Candidate group | Base model path in config | Approx size from name | Variants |
| --- | --- | ---: | --- |
| Qwen3.5 27B | `/mnt/zindi/models/base/Qwen3.5-27B` | 27B | 0-shot, 5-shot, 7-shot |
| Qwen3.6 27B | `/mnt/zindi/models/base/Qwen3.6-27B` | 27B | 0-shot, 5-shot, 7-shot |
| Qwen3.5 9B | `/mnt/zindi/models/base/Qwen3.5-9B` | 9B | 5-shot, 7-shot |
| Gemma 3 27B IT | `/mnt/zindi/models/base/gemma-3-27b-it` | 27B | 5-shot, 7-shot |

Training setup:

- Framework: Unsloth `FastLanguageModel` plus TRL `SFTTrainer`.
- Adapter type: LoRA.
- LoRA rank: 128.
- LoRA alpha: 256.
- LoRA dropout: 0.10.
- Target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.
- Precision/loading: bfloat16 style path, no 4-bit loading in the training code.
- Epochs: 3.0.
- Learning rates: mostly `0.00015`; Qwen3.5-9B uses `0.00018`; Gemma uses `0.00012`.
- Max sequence lengths: 4096 for no-shot, 8192 for 5-shot, 9216 for 7-shot.
- Retrieval model: `McGill-NLP/AfriE5-Large-instruct`.

Inference setup:

- Framework: vLLM.
- LoRA loading: `LoRARequest`.
- Decoding: greedy, `temperature=0.0`, `top_p=1.0`, `max_new_tokens=512`.
- Tensor parallelism: default `TP_SIZE=4`.
- Fusion: chrF-flavoured Reciprocal Rank Fusion over ten candidate CSVs.
- Fusion parameters: `rrf_k=60`, `chrf_orders=[2, 3, 4, 5, 6]`.

## Artifact Integrity

Checkpoint status: not provided.

The artifact registry records:

- `checkpoint_status`: `no_checkpoint_provided_retrain_required`
- `hf_model_repos`: none
- email note: checkpoints are no longer stored because the participant used Vast.ai and cancelled the plan; reviewers should rerun fine-tuning.

No local `adapter_model.safetensors`, model checkpoint folder, or Hugging Face repo URL was found for Nailiw. Therefore the submitted inference code cannot be exercised as a model inference pipeline without retraining all adapters.

## Submitted Prediction File

The submitted CSV passed format validation:

- File: `Code review/#3 Nailiw/16_swapppp - Hùng Phạm Vũ.csv`
- Schema: `ID,TargetRLF1,TargetR1F1,TargetLLM`
- Rows: 2618
- Duplicate IDs: 0
- Empty prediction rows: 0
- Prediction columns have identical length statistics, suggesting the same selected answer was written to all three target columns.

This validates the submitted file shape, but it does not validate that the code can regenerate the file.

## Reproducibility Assessment

What is reproducible from submitted materials:

- The intended training pipeline structure.
- The candidate recipes and hyperparameters.
- The inference and fusion scripts.
- The final submitted CSV format.

What is not reproducible without retraining:

- Loading the trained LoRA adapters.
- Running vLLM inference against the participant's exact trained weights.
- Comparing generated predictions to the submitted CSV.
- Confirming leaderboard alignment from the code path.

Retraining would be expensive and outside review scope. The participant estimates an 8xH100-style node for the full pipeline. Even if retraining were attempted, stochastic training, dependency drift, and hardware/library differences could prevent exact byte-level reproduction.

## Code Quality Review

Strengths:

- Clear staged architecture: corpus build, exemplar attachment, LoRA fine-tune, vLLM generation, rank fusion.
- Recipe-driven configuration with one YAML per candidate.
- Good separation between training, serving, and aggregation environments.
- Fusion code validates candidate ID order before combining predictions.
- Documentation is unusually clear about method, hardware, and expected directory layout.

Risks and weaknesses:

- Hardcoded runtime root assumptions, especially `/mnt/zindi`.
- No trained checkpoints or HF model repo.
- No lightweight inference smoke test without full adapters.
- No tests or checksums for expected generated intermediate files.
- Some dependency pins are partial, for example `unsloth>=2025.5.0`.
- `scripts/run_all.sh` contains a small dead/unused Python block near pool loading. It does not appear central, but it reflects light script polish issues.

## Professional Static Score

This is a static code/artifact score, not a leaderboard score.

| Category | Weight | Score | Notes |
| --- | ---: | ---: | --- |
| Reproducibility and artifact integrity | 30 | 8 | Code is present, but trained checkpoints are absent and no HF repo was provided. |
| Leaderboard alignment evidence | 25 | 7 | Submitted CSV is valid, but generated-vs-submitted alignment cannot be tested. |
| Code quality and maintainability | 15 | 12 | Well staged, modular, recipe-driven pipeline. |
| Environment and dependency hygiene | 10 | 7 | Separate envs and mostly pinned deps, but some partial pins and heavy GPU assumptions. |
| Data and rule compliance | 10 | 8 | Uses challenge data and documented retrieval; full runtime/data path still unverified. |
| Documentation and operational clarity | 10 | 9 | Strong README and run instructions. |
| Total | 100 | 51 | Conditional static score; runtime reproducibility is blocked by missing weights. |

## Recommended Report Wording

Nailiw provided a complete-looking code pipeline and final prediction file, but did not provide trained model weights or a Hugging Face checkpoint repository. Their email states that the checkpoints are no longer available and asks reviewers to reproduce by rerunning fine-tuning. Since retraining is not part of the current verification process, inference could not be tested and the submitted code cannot be confirmed to reproduce the leaderboard submission. The final CSV format is valid, but code-to-submission and code-to-leaderboard alignment remain unverified.

