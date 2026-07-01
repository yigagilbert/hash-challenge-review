# Leakage Scan - team_003_nailiw

- Submission: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#3 Nailiw`
- Leakage/rule concern detected: True
- Concern categories: external_service
- API calls detected by intake scan: True
- Internet calls detected by intake scan: True

## Suspicious Filenames
- `None detected`

## Large Mapping-Like Files
- None detected

## Pattern Hits
### solution_or_gold_file_reference
- None
### id_to_answer_mapping
- None
### test_id_condition
- None
### private_leaderboard_language
- None
### external_service
- `Nailiw_Solution/stages/01_build_corpus.py:5` single JSONL of OpenAI-style {messages: [...]} rows that downstream stages
### unknown_download
- None

## Notes
- This is a static scan. Hits require manual review before any rule conclusion.
- References to public model downloads are not automatically violations.
