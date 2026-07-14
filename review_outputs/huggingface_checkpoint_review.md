# Hugging Face Checkpoint Evidence Review

Review date: 2026-07-08

Primary evidence:
- Email bundle PDF: `/Users/sunbird/Downloads/HuggingFace Links.pdf`
- Existing review workspace: `review_workspace/submissions`
- Existing static reports: `review_outputs`
- Hugging Face API spot checks run on 2026-07-08

## Summary

The email PDF changes the artifact picture materially. The local static review had several teams marked as needing external model downloads, missing local checkpoints, or code-only/notebook-only. The emails now provide public Hugging Face repositories for Magic, Brainiac, Obiti, and David. LanAnh provided Google Drive checkpoint links and says a Hugging Face upload may come later. Nailiw and Somun explicitly did not provide checkpoints and require retraining.

This means the evaluation process should separate:

1. Submitted CSV scoring against official gold labels.
2. Artifact availability and integrity verification.
3. Code/runtime reproduction of the submitted CSV.
4. Professional code-quality scoring.

## Checkpoint And Artifact Registry

| Rank | Team | Email evidence | Current public HF/API status | Existing local review implication |
| ---: | --- | --- | --- | --- |
| 1 | Magic | `https://huggingface.co/MagicCard/msrh-zindi-magic`; also Google Drive checkpoint link | Public, non-gated model repo. Contains PEFT LoRA checkpoints with `adapter_model.safetensors`, configs, docs, data files. API sha `028081c385813a3bbdb7dc11a271764c87f67660`, last modified `2026-07-03T17:47:13Z`. | Upgrade from local `CODE_ONLY`/missing local checkpoint to `HF_ARTIFACT_AVAILABLE`. GPU package should download this snapshot before inference. |
| 2 | LanAnh | Google Drive checkpoint link. Email says HF repo may be uploaded in 2-3 days. | No HF URL in email PDF. | Keep as `NO_HF_CHECKPOINT_YET`; verify Drive artifact manually or request final HF repo. |
| 3 | Nailiw | Says checkpoints are unavailable because Vast.ai plan was cancelled; asks reviewers to rerun fine-tuning. | No HF URL. | Keep as `NO_CHECKPOINT_PROVIDED_RETRAIN_REQUIRED`; exact leaderboard alignment depends on full retraining reproducibility. |
| 5 | Somun | Says checkpoints are not included; asks reviewers to reproduce from pipeline. | No HF URL. | Keep as `NO_CHECKPOINT_PROVIDED_RETRAIN_REQUIRED`; exact leaderboard alignment depends on full retraining reproducibility. |
| 6 | Brainiac | GitHub code plus `https://huggingface.co/DariusTheGeek/mhqa-itu-adapters` and `https://huggingface.co/datasets/DariusTheGeek/mhqa-itu-artifacts`. | Both public, non-gated. Model repo has PEFT LoRA files. Dataset repo includes artifacts and `submissions/sub_v40.csv`. Model API sha `16247b4983ed169c5cfc18f2099701cf31425500`; dataset API sha `a9f48a6c7a4af9dac1763cf53c9dd29086d2134b`. | Local review classified Brainiac as prediction-only/no clear entry point. Update using email instructions: GitHub repo plus HF artifacts should be reviewed as the runnable source of truth. |
| 7 | Obiti | Says solution includes inference pipeline with trained model on HF. HF URL: `https://huggingface.co/rayserve/qwen35-27b-afri-health-qa-lora`. | Public, non-gated PEFT repo with `adapter_model.safetensors`, tokenizer files, `inference.ipynb`, and `pipeline.ipynb`. API sha `1ec3754676bf12d34419e2d85c863746810a6340`. | Upgrade from notebook-only/local missing checkpoint to `HF_ARTIFACT_AVAILABLE`; update GPU package to fetch the adapter. |
| 10 | David | `https://huggingface.co/davidlowjw/multilingual-health-qa-crossbase-qlora/`. | Public, non-gated PEFT repo with multiple adapters, docs, full pipeline, eval data, and submitted CSV. API sha `f12b6a66f6261b068ae9839e859be9cb04934f80`. | Existing local full solution can be strengthened by using HF repo as canonical artifact source and comparing its bundled submission to local submitted CSV. |

## Current Assets We Can Build On

- Normalized submissions exist under `review_workspace/submissions/team_*`.
- Each team has `outputs/submitted_prediction.csv`.
- Static reports already exist: discovery, dependency audit, leakage scan, format validation, manual audit sample.
- GPU run packages already exist under each team folder.
- Evaluation wrapper exists: `review_workspace/scripts/run_official_evaluation_wrapper.py`.
- Format validator exists: `review_workspace/scripts/validate_submission_format.py`.
- Cross-team similarity report exists and currently finds no high-similarity concern.
- Official public challenge CSVs are present under `review_workspace/official/data`.

## Current Gaps

- `review_workspace/official/gold/private_reference.csv` is missing, so leaderboard score reproduction cannot be completed locally yet.
- The decision table has empty leaderboard score and reproduced score columns.
- Hugging Face evidence from the email PDF is not integrated into the per-team reports.
- GPU packages do not yet download/lock the newly provided HF repositories.
- There is no canonical artifact manifest with HF repo URL, repo type, sha, last modified time, file list, and required local mount path.
- There is no standard generated-vs-submitted CSV comparison step.
- There is no implemented professional code-quality score; current reports are mostly binary/qualitative.
- The LLM-as-judge evaluation must be pinned to the exact official model, prompt, parameters, and cache policy before using score deltas for final rank decisions.

## Proposed Evaluation Process Update

### Phase 0 - Evidence Intake

Create a per-team artifact manifest:

- `team_id`
- participant name/rank
- email PDF page/source
- HF model repo URLs
- HF dataset repo URLs
- Google Drive URLs, if any
- API status: public/private/gated/disabled
- repo sha and last modified timestamp
- required files detected, especially `adapter_model.safetensors`
- expected base model IDs
- download command
- reviewer notes

### Phase 1 - Submitted CSV Score Reproduction

For every team, score the exact local submitted CSV:

```bash
python review_workspace/scripts/run_official_evaluation_wrapper.py \
  --pred review_workspace/submissions/<team>/outputs/submitted_prediction.csv \
  --gold review_workspace/official/gold/private_reference.csv \
  --official reurgentevaluationmetricsreviewconcerns \
  --out review_workspace/submissions/<team>/reports \
  --env /path/to/openai.env
```

This confirms whether the file in our workspace aligns with the leaderboard, independent of whether the code can rerun.

### Phase 2 - Artifact Download And Locking

For teams with public HF artifacts, download the exact repo snapshot by sha into a stable cache directory and record a manifest:

```bash
huggingface-cli download <repo_id> --revision <sha> --local-dir <team_artifact_dir>
```

For Google Drive artifacts, require manual download plus SHA-256 hash capture.

### Phase 3 - Runtime Reproduction

Run the per-team GPU package with artifacts mounted/downloaded. Capture:

- environment setup log
- exact command log
- generated prediction CSV
- runtime duration
- GPU details
- artifact manifest
- any manual changes

### Phase 4 - Generated-Vs-Submitted Alignment

Compare generated CSV to `outputs/submitted_prediction.csv`:

- exact canonical file hash
- row count and ID order
- exact row match rate
- per-column exact match rate
- score delta using official evaluator

### Phase 5 - Professional Code Score

Apply a 100-point review rubric:

| Category | Weight | What to assess |
| --- | ---: | --- |
| Reproducibility and artifact integrity | 30 | Public artifacts, pinned revisions, deterministic commands, no hidden manual steps. |
| Leaderboard alignment | 25 | Submitted score match, generated-vs-submitted match, score delta, rank stability. |
| Code quality and maintainability | 15 | Clear structure, modular scripts, config handling, path hygiene, error handling. |
| Environment and dependency hygiene | 10 | Pinned deps, clean install, no private package index, no undeclared services. |
| Data/rule compliance | 10 | No leakage, no private data, no paid API dependency, allowed pretrained resources. |
| Documentation and operational clarity | 10 | README/model card/runbook quality, hardware notes, expected outputs, troubleshooting. |

Suggested decision bands:

- `90-100`: Accept with high confidence.
- `75-89`: Accept pending minor clarifications or tolerable nondeterminism.
- `60-74`: Conditional; needs reproducibility fixes or missing evidence.
- `<60`: Escalate; score/code/artifact evidence is insufficient.

## Immediate Next Build Steps

1. Add an `artifact_registry.json` generated from the email PDF plus HF API checks.
2. Extend `dependency_audit.py` or add `artifact_audit.py` to verify HF/Drive artifact availability.
3. Update GPU run packages for Magic, Brainiac, Obiti, and David to download pinned HF snapshots.
4. Add a `compare_generated_to_submitted.py` script for canonical CSV/hash/score comparison.
5. Add `score_code_quality.py` that reads static reports, artifact manifests, runtime logs, generated-vs-submitted reports, and official score reports to assign the professional code score.
6. Populate `review_outputs/reviewer_decision_table.csv` with artifact status, submitted score, reproduced score, score delta, code score, and final recommendation.

