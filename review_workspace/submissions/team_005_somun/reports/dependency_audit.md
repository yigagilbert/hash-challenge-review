# Dependency Audit - team_005_somun

- Submission: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#5 Somun`
- Dependency concern detected: True
- Concern categories: external_model_download_required, gpu_cuda_assumptions, private_package_index
- GPU required likely: True
- CPU fallback detected: False

## Dependency Files
- `requirements-train - Ngọc Phạm.txt`
- `submission_0.72/requirements-agg.txt`
- `submission_0.72/requirements-serve.txt`
- `submission_0.72/requirements-train.txt`

## Model Files
- `None detected`

## Model References
- `14B/27B`
- `GPUs/terminals`
- `McGill-NLP/AfriE5-Large-instruct`
- `Qwen/Qwen3-14B`
- `Qwen/Qwen3-32B`
- `Qwen/Qwen3.5-27B`
- `Qwen3/Qwen3.5`
- `STI/HIV`
- `configs/qwen35_27b_k5.yaml`
- `configs/qwen3_14b_k3.yaml`
- `configs/qwen3_14b_k5.yaml`
- `configs/qwen3_32b_k5.yaml`
- `data/Test.csv`
- `data/Train.csv`
- `data/Val.csv`
- `download.pytorch.org/whl`
- `hub/Qwen3-14B`
- `hub/Qwen3-32B`
- `hub/Qwen3.5-27B`
- `k/total`
- `mnt/somun`
- `ms/row`
- `out/adapters`
- `out/preds`
- `out/test_k3.jsonl`
- `out/test_k5.jsonl`
- `out/train_k3.jsonl`
- `out/train_k5.jsonl`
- `submission_0.72/DOCS.md`
- `submission_0.72/config.py`
- `submission_0.72/configs`
- `submission_0.72/generate_rag_datasets.py`
- `submission_0.72/main.py`
- `submission_0.72/prompt.py`
- `submission_0.72/requirements-agg.txt`
- `submission_0.72/requirements-serve.txt`
- `submission_0.72/requirements-train.txt`
- `submission_0.72/retrieval.py`
- `submission_0.72/vllm_inference.py`
- `submission_0.72/vote_exps.py`
- `transformers/trl`
- `usr/bin`
- `venv-agg/bin`
- `venv-serve/bin`
- `venv-train/bin`

## Parsed Findings
### `requirements-train - Ngọc Phạm.txt`
- unpinned_requirements: 0
- git_installs: 0
- private_indexes: 1
  - line 2: `--extra-index-url https://download.pytorch.org/whl/cu128`
- editable_installs: 0
- credential_or_token_references: 0
- paid_api_references: 0
### `submission_0.72/requirements-agg.txt`
- unpinned_requirements: 0
- git_installs: 0
- private_indexes: 0
- editable_installs: 0
- credential_or_token_references: 0
- paid_api_references: 0
### `submission_0.72/requirements-serve.txt`
- unpinned_requirements: 0
- git_installs: 0
- private_indexes: 1
  - line 3: `--extra-index-url https://download.pytorch.org/whl/cu128`
- editable_installs: 0
- credential_or_token_references: 0
- paid_api_references: 0
### `submission_0.72/requirements-train.txt`
- unpinned_requirements: 0
- git_installs: 0
- private_indexes: 1
  - line 2: `--extra-index-url https://download.pytorch.org/whl/cu128`
- editable_installs: 0
- credential_or_token_references: 0
- paid_api_references: 0

## Notes
- Public Hugging Face model references are acceptable only if accessible without private credentials.
- Unpinned packages reduce reproducibility but are not alone a rule violation.
- External API references require manual rule review because the challenge disallows paid services/free trials requiring a credit card.
