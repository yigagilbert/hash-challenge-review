# Dependency Audit - team_003_nailiw

- Submission: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#3 Nailiw`
- Dependency concern detected: True
- Concern categories: external_model_download_required, gpu_cuda_assumptions, paid_or_external_api_reference
- GPU required likely: True
- CPU fallback detected: False

## Dependency Files
- `Nailiw_Solution/pyproject.toml`
- `pyproject - Hùng Phạm Vũ.toml`

## Model Files
- `None detected`

## Model References
- `McGill-NLP/AfriE5-Large-instruct`
- `Nailiw_Solution/README.md`
- `Nailiw_Solution/lib`
- `Nailiw_Solution/pyproject.toml`
- `Nailiw_Solution/recipes`
- `Nailiw_Solution/requirements`
- `Nailiw_Solution/scripts`
- `Nailiw_Solution/stages`
- `STI/HIV`
- `adapters/exp0`
- `bin/activate`
- `chrF/RRF`
- `data/train_exp0.jsonl`
- `download.pytorch.org/whl`
- `ids/sentences`
- `lib/retrieval.py`
- `mnt/zindi`
- `models/base`
- `raw/Train.csv`
- `raw/Wikipedia.csv`
- `recipes/exp`
- `recipes/exp0.yaml`
- `recipes/pool.yaml`
- `requirements/agg.txt`
- `requirements/serve.txt`
- `requirements/train.txt`
- `scripts/run_all.sh`
- `stages/01_build_corpus.py`
- `stages/02_attach_exemplars.py`
- `stages/03_unsloth_finetune.py`
- `stages/04_vllm_generate.py`
- `stages/05_rank_fuse.py`
- `usr/bin`
- `venv-agg/bin`
- `venv-serve/bin`
- `venv-train/bin`

## Parsed Findings
### `Nailiw_Solution/pyproject.toml`
- unpinned_requirements: 0
- git_installs: 0
- private_indexes: 0
- editable_installs: 0
- credential_or_token_references: 0
- paid_api_references: 0
### `pyproject - Hùng Phạm Vũ.toml`
- unpinned_requirements: 0
- git_installs: 0
- private_indexes: 0
- editable_installs: 0
- credential_or_token_references: 0
- paid_api_references: 0

## Notes
- Public Hugging Face model references are acceptable only if accessible without private credentials.
- Unpinned packages reduce reproducibility but are not alone a rule violation.
- External API references require manual rule review because the challenge disallows paid services/free trials requiring a credit card.
