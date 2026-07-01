# GPU Run Package - team_010_david

- Original submission folder: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#10 David`
- Official/evaluation assets folder: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/reurgentevaluationmetricsreviewconcerns`
- Detected submission type: `FULL_REPRODUCIBLE_SOLUTION`
- Hardware estimate: Likely 24GB to 48GB GPU memory for inference, depending on quantization.
- GPU required likely: True
- CPU fallback detected: False

## Environment Setup Commands
```bash
  python -m venv .venv
  source .venv/bin/activate
  python -m pip install --upgrade pip
  python -m pip install -r 'requirements - David L.txt'
```

## Inference Command
```bash
bash 'submission - David L/reproduce.sh'
```

## Evaluation Command
```bash
cd review_workspace/submissions/team_010_david/gpu_run_package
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
