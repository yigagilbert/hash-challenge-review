# Static Review Summary

- Submission folders discovered: 7
- Submissions statically reviewed: 7
- Requiring GPU run: 6
- Requiring user-provided logs/results: 6
- Incomplete or unclear: 1
- Static rule/leakage concerns: 5
- Skipped due to conflict of interest: 0

## Decisions
- `INCOMPLETE_OR_UNCLEAR`: 1
- `REQUIRES_GPU_RUN`: 6

## Main Issues Found Before Runtime Testing
- `team_001_magic` dependency/runtime risks: external_model_download_required, gpu_cuda_assumptions, missing_requirements_or_environment
- `team_001_magic` leakage/rule scan hits require manual review.
- `team_002_lananh` dependency/runtime risks: external_model_download_required, gpu_cuda_assumptions, paid_or_external_api_reference
- `team_002_lananh` leakage/rule scan hits require manual review.
- `team_003_nailiw` dependency/runtime risks: external_model_download_required, gpu_cuda_assumptions, paid_or_external_api_reference
- `team_003_nailiw` leakage/rule scan hits require manual review.
- `team_005_somun` dependency/runtime risks: external_model_download_required, gpu_cuda_assumptions, private_package_index
- `team_005_somun` leakage/rule scan hits require manual review.
- `team_006_brainiac` dependency/runtime risks: external_model_download_required, gpu_cuda_assumptions
- `team_006_brainiac` lacks a clear script entry point.
- `team_007_obiti` dependency/runtime risks: external_model_download_required, gpu_cuda_assumptions, missing_requirements_or_environment
- `team_010_david` dependency/runtime risks: external_model_download_required, gpu_cuda_assumptions, paid_or_external_api_reference
- `team_010_david` leakage/rule scan hits require manual review.

## Recommended Next GPU Commands
- `team_001_magic`: `cd review_workspace/submissions/team_001_magic/gpu_run_package && ./run_inference.sh`
- `team_002_lananh`: `cd review_workspace/submissions/team_002_lananh/gpu_run_package && ./run_inference.sh`
- `team_003_nailiw`: `cd review_workspace/submissions/team_003_nailiw/gpu_run_package && ./run_inference.sh`
- `team_005_somun`: `cd review_workspace/submissions/team_005_somun/gpu_run_package && ./run_inference.sh`
- `team_007_obiti`: `cd review_workspace/submissions/team_007_obiti/gpu_run_package && ./run_inference.sh`
- `team_010_david`: `cd review_workspace/submissions/team_010_david/gpu_run_package && ./run_inference.sh`
