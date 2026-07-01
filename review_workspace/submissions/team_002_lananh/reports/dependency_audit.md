# Dependency Audit - team_002_lananh

- Submission: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#2 LanAnh`
- Dependency concern detected: True
- Concern categories: external_model_download_required, gpu_cuda_assumptions, paid_or_external_api_reference
- GPU required likely: True
- CPU fallback detected: True

## Dependency Files
- `final_submission/LlamaFactory/pyproject.toml`
- `final_submission/pyproject.toml`
- `pyproject - Lan Anh.toml`

## Model Files
- `None detected`

## Model References
- `1/2`
- `1/3`
- `1/4`
- `2/3`
- `3/4`
- `4.0.0/src`
- `4/8`
- `4/8-bit`
- `5/6`
- `5/N`
- `77476af84cc074edf5a6437f8d5ea418d7a54916/verl`
- `8/4`
- `AI-ModelScope/Jamba-v0.1`
- `AI-ModelScope/Mistral-7B-Instruct-v0.1`
- `AI-ModelScope/Mistral-7B-Instruct-v0.2`
- `AI-ModelScope/Mistral-7B-v0.1`
- `AI-ModelScope/Mistral-7B-v0.2-hf`
- `AI-ModelScope/Mistral-Nemo-Instruct-2407`
- `AI-ModelScope/Mixtral-8x22B-Instruct-v0.1`
- `AI-ModelScope/Mixtral-8x22B-v0.1`
- `AI-ModelScope/Mixtral-8x7B-Instruct-v0.1`
- `AI-ModelScope/Mixtral-8x7B-v0.1`
- `AI-ModelScope/bloom-3b`
- `AI-ModelScope/bloom-560m`
- `AI-ModelScope/bloom-7b1`
- `AI-ModelScope/bloomz-3b`
- `AI-ModelScope/bloomz-560m`
- `AI-ModelScope/bloomz-7b1-mt`
- `AI-ModelScope/c4ai-command-r-plus`
- `AI-ModelScope/c4ai-command-r-v01`
- `AI-ModelScope/chinese-alpaca-2-1.3b`
- `AI-ModelScope/chinese-alpaca-2-13b`
- `AI-ModelScope/chinese-alpaca-2-7b`
- `AI-ModelScope/chinese-llama-2-1.3b`
- `AI-ModelScope/chinese-llama-2-13b`
- `AI-ModelScope/chinese-llama-2-7b`
- `AI-ModelScope/codegemma-7b-it`
- `AI-ModelScope/dbrx-base`
- `AI-ModelScope/dbrx-instruct`
- `AI-ModelScope/falcon-40b`
- `AI-ModelScope/falcon-40b-instruct`
- `AI-ModelScope/falcon-7b`
- `AI-ModelScope/falcon-7b-instruct`
- `AI-ModelScope/gemma-2b`
- `AI-ModelScope/gemma-2b-it`
- `AI-ModelScope/gemma-7b`
- `AI-ModelScope/gemma-7b-it`
- `AI-ModelScope/gpt2`
- `AI-ModelScope/gpt2-large`
- `AI-ModelScope/gpt2-medium`
- `AI-ModelScope/granite-3.0-1b-a400m-base`
- `AI-ModelScope/granite-3.0-1b-a400m-instruct`
- `AI-ModelScope/granite-3.0-2b-base`
- `AI-ModelScope/granite-3.0-2b-instruct`
- `AI-ModelScope/granite-3.0-3b-a800m-base`
- `AI-ModelScope/granite-3.0-3b-a800m-instruct`
- `AI-ModelScope/granite-3.0-8b-base`
- `AI-ModelScope/granite-3.0-8b-instruct`
- `AI-ModelScope/granite-3.1-1b-a400m-base`
- `AI-ModelScope/granite-3.1-1b-a400m-instruct`
- `AI-ModelScope/granite-3.1-2b-base`
- `AI-ModelScope/granite-3.1-2b-instruct`
- `AI-ModelScope/granite-3.1-3b-a800m-base`
- `AI-ModelScope/granite-3.1-3b-a800m-instruct`
- `AI-ModelScope/granite-3.1-8b-base`
- `AI-ModelScope/granite-3.1-8b-instruct`
- `AI-ModelScope/granite-3.2-2b-instruct`
- `AI-ModelScope/granite-3.2-8b-instruct`
- `AI-ModelScope/granite-3.3-2b-base`
- `AI-ModelScope/granite-3.3-2b-instruct`
- `AI-ModelScope/granite-3.3-8b-base`
- `AI-ModelScope/granite-3.3-8b-instruct`
- `AI-ModelScope/granite-vision-3.2-2b`
- `AI-ModelScope/llava-next-110b-hf`
- `AI-ModelScope/llava-next-72b-hf`
- `AI-ModelScope/paligemma-3b-mix-224`
- `AI-ModelScope/paligemma-3b-mix-448`
- `AI-ModelScope/paligemma-3b-pt-224`
- `AI-ModelScope/paligemma-3b-pt-448`
- `AI-ModelScope/paligemma-3b-pt-896`

## Parsed Findings
### `final_submission/LlamaFactory/pyproject.toml`
- unpinned_requirements: 0
- git_installs: 0
- private_indexes: 0
- editable_installs: 0
- credential_or_token_references: 0
- paid_api_references: 0
### `final_submission/pyproject.toml`
- unpinned_requirements: 0
- git_installs: 0
- private_indexes: 0
- editable_installs: 0
- credential_or_token_references: 0
- paid_api_references: 0
### `pyproject - Lan Anh.toml`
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
