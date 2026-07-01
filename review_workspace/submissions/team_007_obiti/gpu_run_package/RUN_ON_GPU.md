# GPU Run Package - team_007_obiti

- Original submission folder: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#7 Obiti`
- Official/evaluation assets folder: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/reurgentevaluationmetricsreviewconcerns`
- Detected submission type: `NOTEBOOK_ONLY`
- Hardware estimate: GPU required, memory requirement not inferable from static scan.
- GPU required likely: True
- CPU fallback detected: False

## Environment Setup Commands
```bash
  python -m venv .venv
  source .venv/bin/activate
  python -m pip install --upgrade pip
  # No requirements/environment file detected. Install dependencies from README manually.
```

## Inference Command
```bash
jupyter nbconvert --to notebook --execute pipeline.ipynb --output executed_pipeline.ipynb
```

## Evaluation Command
```bash
cd review_workspace/submissions/team_007_obiti/gpu_run_package
chmod +x run_inference.sh run_evaluation.sh
./run_inference.sh
PREDICTION_FILE=/path/to/generated_submission.csv GOLD_FILE=/path/to/reference.csv ./run_evaluation.sh
```

## Files To Return For Review
- `logs/environment_setup.log`
- `logs/inference.log`
- `logs/evaluation.log`
- Generated prediction CSV(s)
- `reports/score_report.json` and `reports/score_report.md` if evaluation runs

## Unresolved Assumptions
- Official `Train.csv`, `Val.csv`, `Test.csv`, `SampleSubmission.csv`, and private reference/gold file are not present locally unless you provide them.
- Generated output path may need to be adjusted per participant code.
- Do not manually change prompts, model paths, seeds, or generation settings unless the change is documented in returned logs.
- Model artifacts appear to be downloaded or trained rather than submitted as local checkpoints.
