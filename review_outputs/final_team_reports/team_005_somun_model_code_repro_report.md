# #5 Somun - Model, Method, Artifact, And Reproducibility Report

Report date: 2026-07-14

Reviewer status: static code and artifact review only. Inference was not tested because the participant did not provide trained checkpoints or a Hugging Face model repository, and the review team is not retraining models.

## Executive Verdict

Somun submitted a compact retrieval-augmented LoRA pipeline and a valid final prediction CSV. The method uses three Unsloth LoRA fine-tunes over Qwen backbones, then combines four generated prediction sets with a token-agreement vote.

The implementation is easy to inspect and the documentation is clear. The main blocker is artifact integrity: no trained adapters were provided, and the email evidence explicitly says checkpoints were not included. Because retraining is out of scope, we cannot run inference, compare generated predictions to the submitted CSV, or confirm that the code reproduces the leaderboard result.

Recommended final status: `UNVERIFIED_RUNTIME_REPRODUCIBILITY - MISSING TRAINED CHECKPOINTS`.

## Evidence Reviewed

- Original submission: `Code review/#5 Somun`
- Main documentation: `Code review/#5 Somun/submission_0.72/DOCS.md`
- Solution code: `Code review/#5 Somun/submission_0.72`
- Static review: `review_outputs/final_team_reports/team_005_somun_review.md`
- Artifact registry: `review_workspace/artifact_registry.json`
- Submitted CSV validation: `review_workspace/submissions/team_005_somun/reports/format_validation.md`

## Model And Method Summary

The submitted method builds one shared RAG dataset, fine-tunes three LoRA adapters, generates four prediction sets, and selects final answers with token-agreement voting.

Backbones and prediction sets:

| Prediction set | Base model path in config | Approx size from name | Saved step |
| --- | --- | ---: | ---: |
| `qwen3_14b_k5_s3900` | `/mnt/somun/hub/Qwen3-14B` | 14B | 3900 |
| `qwen3_32b_k5_s3900` | `/mnt/somun/hub/Qwen3-32B` | 32B | 3900 |
| `qwen35_27b_k5_s3600` | `/mnt/somun/hub/Qwen3.5-27B` | 27B | 3600 |
| `qwen35_27b_k5_s3900` | `/mnt/somun/hub/Qwen3.5-27B` | 27B | 3900 |

Training setup:

- Framework: Unsloth `FastLanguageModel` plus TRL `SFTTrainer`.
- Adapter type: LoRA.
- LoRA rank: 64.
- LoRA alpha: 64.
- LoRA dropout: 0.10.
- Target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` by `RunConfig` default.
- Epochs: 3.0, with training stopped after the last required saved inference step.
- Learning rate: `2.0e-4`.
- Max sequence length: 6172.
- Seed: 17.
- Retrieval model: `McGill-NLP/AfriE5-Large-instruct`.
- RAG setting: k=5 retrieved exemplars.

Inference setup:

- Framework: vLLM.
- LoRA loading: `LoRARequest`.
- Decoding: greedy, `temperature=0.0`, `top_p=1.0`, `max_new_tokens=512`.
- Tensor parallelism: configurable, default `tp-size=1`.
- Fusion: token-agreement vote over per-run prediction CSVs.
- Final output: same chosen answer copied into `TargetRLF1`, `TargetR1F1`, and `TargetLLM`.

## Artifact Integrity

Checkpoint status: not provided.

The artifact registry records:

- `checkpoint_status`: `no_checkpoint_provided_retrain_required`
- `hf_model_repos`: none
- email note: checkpoints are not included; reviewers should reproduce by following the pipeline.

No local `adapter_model.safetensors`, model checkpoint folder, or Hugging Face repo URL was found for Somun. The inference script expects adapter directories such as `out/adapters/qwen3_14b_k5/checkpoint-3900`, but those trained folders are absent.

## Submitted Prediction File

The submitted CSV passed format validation:

- File: `Code review/#5 Somun/submission - Ngọc Phạm.csv`
- Schema: `ID,TargetRLF1,TargetR1F1,TargetLLM`
- Rows: 2618
- Duplicate IDs: 0
- Empty prediction rows: 0
- Prediction columns have identical length statistics, consistent with the vote script writing the same selected answer into all three target columns.

This validates the submitted file shape, but it does not validate that the code can regenerate the file.

## Reproducibility Assessment

What is reproducible from submitted materials:

- The intended RAG dataset generation process.
- The three model configurations and hyperparameters.
- The training entry point in `main.py`.
- The vLLM inference entry point.
- The token-agreement voting logic.
- The final submitted CSV format.

What is not reproducible without retraining:

- Loading the trained LoRA adapters.
- Running vLLM inference for the saved steps.
- Producing the four prediction sets used by the vote.
- Comparing generated predictions to the submitted CSV.
- Confirming leaderboard alignment from the code path.

The documentation estimates 14B training at 3-4 hours, 27B at 14-20 hours, and 32B at 16-24 hours on H100-class hardware. Because review will not retrain, runtime verification remains blocked.

## Code Quality Review

Strengths:

- Compact and readable script layout.
- Clear separation of data generation, training, inference, and voting.
- Explicit configs for each run.
- Training code is present in `main.py`; the older static report's "training code included: No" appears to be a static-scanner miss.
- Requirements are split into training, serving, and aggregation environments.
- The voting script validates ID order before final assembly.

Risks and weaknesses:

- No trained checkpoints or HF model repo.
- No all-in-one launcher, so reviewers must run several commands manually and in the correct order.
- Hardcoded default model paths under `/mnt/somun/hub`.
- No generated artifact manifest or checksum list.
- No tests, smoke-test mode, or tiny fixture that proves the pipeline wiring.
- Exact reproducibility depends on retraining with Unsloth/vLLM versions and H100/A100-class GPU behavior.

## Professional Static Score

This is a static code/artifact score, not a leaderboard score.

| Category | Weight | Score | Notes |
| --- | ---: | ---: | --- |
| Reproducibility and artifact integrity | 30 | 8 | Pipeline is documented, but trained checkpoints are absent and no HF repo was provided. |
| Leaderboard alignment evidence | 25 | 7 | Submitted CSV is valid, but generated-vs-submitted alignment cannot be tested. |
| Code quality and maintainability | 15 | 11 | Compact and readable, but less operationally packaged than an end-to-end runner. |
| Environment and dependency hygiene | 10 | 8 | Split requirements with strong pins; PyTorch extra index is public, not a private package source. |
| Data and rule compliance | 10 | 8 | Uses official data and public base models; runtime paths/artifacts remain unverified. |
| Documentation and operational clarity | 10 | 8 | Clear DOCS, but missing checkpoint availability makes the instructions incomplete for inference-only review. |
| Total | 100 | 50 | Conditional static score; runtime reproducibility is blocked by missing weights. |

## Recommended Report Wording

Somun provided a clear code pipeline and final prediction file, but did not provide trained model weights or a Hugging Face checkpoint repository. Their email states that checkpoints are not included and that reviewers should reproduce by rerunning the training pipeline. Since retraining is not part of the current verification process, inference could not be tested and the submitted code cannot be confirmed to reproduce the leaderboard submission. The final CSV format is valid, but code-to-submission and code-to-leaderboard alignment remain unverified.
