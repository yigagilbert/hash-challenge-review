# Leakage Scan - team_001_magic

- Submission: `/Users/sunbird/Documents/Workshop/Apps/Zindi-challenge/Code review/#1 Magic`
- Leakage/rule concern detected: True
- Concern categories: test_id_condition
- API calls detected by intake scan: False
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
- `Magic_submission/data_builders/build_fewshot_test.py:64` if p_row["ID"] == t_row["ID"]:
- `Magic_submission/data_builders/build_fewshot_test.py:67` demos[t_row["ID"]] = [
- `Magic_submission/data_builders/build_fewshot_test.py:86` test_id = test_row["ID"]
- `Magic_submission/data_builders/build_fewshot_test_k4.py:55` if p_row["ID"] == t_row["ID"]:
- `Magic_submission/data_builders/build_fewshot_test_k4.py:58` demos[t_row["ID"]] = [
- `Magic_submission/data_builders/build_fewshot_test_k4.py:72` test_id = test_row["ID"]
- `Magic_submission/data_builders/build_fewshot_test_k5.py:59` if p_row["ID"] == t_row["ID"]:
- `Magic_submission/data_builders/build_fewshot_test_k5.py:62` demos[t_row["ID"]] = [
- `Magic_submission/data_builders/build_fewshot_test_k5.py:76` test_id = test_row["ID"]
- `Magic_submission/data_builders/build_fewshot_test_k7.py:58` if p_row["ID"] == t_row["ID"]:
- `Magic_submission/data_builders/build_fewshot_test_k7.py:61` demos[t_row["ID"]] = [
- `Magic_submission/data_builders/build_fewshot_test_k7.py:75` test_id = test_row["ID"]
- `Magic_submission/data_builders/build_fewshot_train.py:41` demos_by_id[row["ID"]] = [
- `Magic_submission/data_builders/build_fewshot_train.py:54` dem = demos_by_id.get(pool_row["ID"], [])
- `Magic_submission/scripts/build_ensemble.py:93` return {row["ID"]: str(row[col]) for row in r}
### private_leaderboard_language
- None
### external_service
- None
### unknown_download
- `Magic_submission/environment.md:24` # LlamaFactory installed in dev mode (git clone)
- `Magic_submission/environment.md:25` git clone https://github.com/hiyouga/LLaMA-Factory.git
- `Magic_submission/requirements/train.txt:8` # git clone https://github.com/hiyouga/LLaMA-Factory.git
- `environment - Magic Card.md:24` # LlamaFactory installed in dev mode (git clone)
- `environment - Magic Card.md:25` git clone https://github.com/hiyouga/LLaMA-Factory.git

## Notes
- This is a static scan. Hits require manual review before any rule conclusion.
- References to public model downloads are not automatically violations.
