# GPU Run Package - team_001_magic

- Original submission folder: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#1 Magic`
- Official/evaluation assets folder: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/reurgentevaluationmetricsreviewconcerns`
- Detected submission type: `CODE_ONLY`
- Hardware estimate: Likely 2x48GB or 1x80GB GPU minimum for inference; more if full fine-tuning.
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
python Magic_submission/data_builders/build_afrie5_k5.py --k 3
python Magic_submission/data_builders/build_fewshot_test.py
python Magic_submission/data_builders/build_fewshot_test_k4.py
python Magic_submission/data_builders/build_fewshot_test_k5.py
python Magic_submission/data_builders/build_fewshot_test_k7.py
python Magic_submission/scripts/build_v8_k5_fewshot.py
python Magic_submission/scripts/build_v8_k7_fewshot.py
bash Magic_submission/scripts/launch_all_predicts.sh
python Magic_submission/scripts/build_ensemble.py
```

## Evaluation Command
```bash
cd review_workspace/submissions/team_001_magic/gpu_run_package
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
