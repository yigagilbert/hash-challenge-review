# Dependency Audit - team_006_brainiac

- Submission: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#6 Brainiac`
- Dependency concern detected: True
- Concern categories: external_model_download_required, gpu_cuda_assumptions
- GPU required likely: True
- CPU fallback detected: False

## Dependency Files
- `requirements - Darius Moruri.txt`

## Model Files
- `None detected`

## Model References
- `STI/HIV`
- `env/requirements-serve.txt`
- `env/requirements-train.txt`
- `env/requirements-venv.txt`
- `venv/bin`

## Parsed Findings
### `requirements - Darius Moruri.txt`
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
