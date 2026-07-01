# Zindi Challenge Review Workspace

This repository contains the current static review workspace for the Zindi Multilingual Health Question Answering in Low-Resource African Languages Challenge.

## What is here

- `Code review/` - original participant/team submission folders.
- `reurgentevaluationmetricsreviewconcerns/` - local evaluation and metric review scripts/notebooks.
- `review_workspace/` - structured working area with review scripts, normalized submissions, generated reports, and GPU run packages.
- `review_outputs/` - summarized review outputs and final team review reports.

## Current Status

- 7 submissions have been reviewed statically.
- Runtime/GPU reproduction evidence is still pending.
- Official train/test/sample/gold CSV files were not present locally during this review.
- Review outputs should be treated as progress notes until organizer-confirmed runtime runs are complete.

## Useful Starting Points

- `review_outputs/overall_review_summary.md`
- `review_outputs/challenge_review_summary.md`
- `review_outputs/folder_inventory.md`
- `review_outputs/final_team_reports/`

## Notes

Large model checkpoints, local virtual environments, logs, cache folders, notebook checkpoints, and local secrets are excluded by `.gitignore`.
