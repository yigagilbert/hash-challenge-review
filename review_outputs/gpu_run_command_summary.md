# GPU Run Command Summary

## team_001_magic - Magic
- Team folder: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#1 Magic`
- Environment setup: see `review_workspace/submissions/team_001_magic/gpu_run_package/RUN_ON_GPU.md`
- Inference command: `cd review_workspace/submissions/team_001_magic/gpu_run_package && ./run_inference.sh`
- Evaluation command: `cd review_workspace/submissions/team_001_magic/gpu_run_package && PREDICTION_FILE=/path/to/generated_submission.csv GOLD_FILE=/path/to/reference.csv ./run_evaluation.sh`
- Expected outputs: generated CSV, `logs/inference.log`, `logs/environment_setup.log`, `logs/evaluation.log`, `reports/score_report.json`
- Logs to return: all files in `logs/`, generated predictions, and `reports/score_report.*`
- Warnings: Likely 2x48GB or 1x80GB GPU minimum for inference; more if full fine-tuning.

## team_002_lananh - LanAnh
- Team folder: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#2 LanAnh`
- Environment setup: see `review_workspace/submissions/team_002_lananh/gpu_run_package/RUN_ON_GPU.md`
- Inference command: `cd review_workspace/submissions/team_002_lananh/gpu_run_package && ./run_inference.sh`
- Evaluation command: `cd review_workspace/submissions/team_002_lananh/gpu_run_package && PREDICTION_FILE=/path/to/generated_submission.csv GOLD_FILE=/path/to/reference.csv ./run_evaluation.sh`
- Expected outputs: generated CSV, `logs/inference.log`, `logs/environment_setup.log`, `logs/evaluation.log`, `reports/score_report.json`
- Logs to return: all files in `logs/`, generated predictions, and `reports/score_report.*`
- Warnings: Likely 2x48GB or 1x80GB GPU minimum for inference; more if full fine-tuning.

## team_003_nailiw - Nailiw
- Team folder: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#3 Nailiw`
- Environment setup: see `review_workspace/submissions/team_003_nailiw/gpu_run_package/RUN_ON_GPU.md`
- Inference command: `cd review_workspace/submissions/team_003_nailiw/gpu_run_package && ./run_inference.sh`
- Evaluation command: `cd review_workspace/submissions/team_003_nailiw/gpu_run_package && PREDICTION_FILE=/path/to/generated_submission.csv GOLD_FILE=/path/to/reference.csv ./run_evaluation.sh`
- Expected outputs: generated CSV, `logs/inference.log`, `logs/environment_setup.log`, `logs/evaluation.log`, `reports/score_report.json`
- Logs to return: all files in `logs/`, generated predictions, and `reports/score_report.*`
- Warnings: GPU required, memory requirement not inferable from static scan.

## team_005_somun - Somun
- Team folder: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#5 Somun`
- Environment setup: see `review_workspace/submissions/team_005_somun/gpu_run_package/RUN_ON_GPU.md`
- Inference command: `cd review_workspace/submissions/team_005_somun/gpu_run_package && ./run_inference.sh`
- Evaluation command: `cd review_workspace/submissions/team_005_somun/gpu_run_package && PREDICTION_FILE=/path/to/generated_submission.csv GOLD_FILE=/path/to/reference.csv ./run_evaluation.sh`
- Expected outputs: generated CSV, `logs/inference.log`, `logs/environment_setup.log`, `logs/evaluation.log`, `reports/score_report.json`
- Logs to return: all files in `logs/`, generated predictions, and `reports/score_report.*`
- Warnings: Likely 2x48GB or 1x80GB GPU minimum for inference; more if full fine-tuning.

## team_007_obiti - Obiti
- Team folder: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#7 Obiti`
- Environment setup: see `review_workspace/submissions/team_007_obiti/gpu_run_package/RUN_ON_GPU.md`
- Inference command: `cd review_workspace/submissions/team_007_obiti/gpu_run_package && ./run_inference.sh`
- Evaluation command: `cd review_workspace/submissions/team_007_obiti/gpu_run_package && PREDICTION_FILE=/path/to/generated_submission.csv GOLD_FILE=/path/to/reference.csv ./run_evaluation.sh`
- Expected outputs: generated CSV, `logs/inference.log`, `logs/environment_setup.log`, `logs/evaluation.log`, `reports/score_report.json`
- Logs to return: all files in `logs/`, generated predictions, and `reports/score_report.*`
- Warnings: GPU required, memory requirement not inferable from static scan.

## team_010_david - David
- Team folder: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#10 David`
- Environment setup: see `review_workspace/submissions/team_010_david/gpu_run_package/RUN_ON_GPU.md`
- Inference command: `cd review_workspace/submissions/team_010_david/gpu_run_package && ./run_inference.sh`
- Evaluation command: `cd review_workspace/submissions/team_010_david/gpu_run_package && PREDICTION_FILE=/path/to/generated_submission.csv GOLD_FILE=/path/to/reference.csv ./run_evaluation.sh`
- Expected outputs: generated CSV, `logs/inference.log`, `logs/environment_setup.log`, `logs/evaluation.log`, `reports/score_report.json`
- Logs to return: all files in `logs/`, generated predictions, and `reports/score_report.*`
- Warnings: Likely 24GB to 48GB GPU memory for inference, depending on quantization.
