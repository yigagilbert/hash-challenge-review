# Challenge Review Summary

Source reviewed:
- Challenge info page: https://zindi.africa/competitions/multilingual-health-question-answering-in-low-resource-african-languages-challenge
- Data tab: https://zindi.africa/competitions/multilingual-health-question-answering-in-low-resource-african-languages-challenge/data
- Leaderboard tab: https://zindi.africa/competitions/multilingual-health-question-answering-in-low-resource-african-languages-challenge/leaderboard

Review date: 2026-06-30.

## 1. Challenge Objective

Build a multilingual model that answers health-related questions in low-resource African languages. The intended use case is health information support for underserved communities, especially maternal, sexual, and reproductive health (MSRH). The model should generate fluent, accurate, contextually appropriate answers in the same language as the question.

## 2. Input/Output Expectations

The official data page states that training and validation data contain health question-answer pairs. The test set contains only health questions. Participants must generate the corresponding answers for evaluation. The local submitted CSV files use the schema `ID,TargetRLF1,TargetR1F1,TargetLLM`, consistent with a multi-metric submission setup.

## 3. Supported Languages

The challenge page lists four African languages plus English:
- Akan
- Amharic
- Luganda
- Swahili/Kiswahili
- English

The data page says the data spans nine language-country configurations.

## 4. Health QA Requirements

The task is health question answering, with emphasis on maternal, sexual, and reproductive health. Static and manual review should therefore check not only score reproduction but also whether generated answers are medically safe, same-language, non-hallucinatory, and appropriate for sensitive topics such as pregnancy, HIV/STI, adolescent reproductive health, emergencies, children, and medication.

## 5. Official Scoring Metric and Weighting

The challenge uses a weighted mean of three metrics:
- ROUGE-1 F1: 0.37
- ROUGE-L F1: 0.37
- LLM-as-a-Judge: 0.26

ROUGE-1 and ROUGE-L use the `rouge-score` library. LLM-as-a-Judge evaluates factual accuracy, completeness, and language appropriateness.

## 6. Secondary Metrics

The challenge page lists the three metrics above as the leaderboard score. The local evaluation folder also contains an AfroLM/BERTScore-style script and a benchmark CSV, but this appears to be local evaluation/review material rather than a challenge-page weighted metric. Treat AfroLM/BERTScore as optional or secondary unless organisers confirm otherwise.

## 7. Official Data Files

The data tab lists:
- `Train.csv`: training question-answer pairs
- `Val.csv`: validation question-answer pairs
- `Test.csv`: test questions only
- `SampleSubmission.csv`: submission format
- Starter notebook and webinar/presentation files

The local workspace does not contain these official CSV data files at review time.

## 8. Allowed and Disallowed Resources

The challenge rules permit challenge data use under CC-BY-SA 4.0. General Zindi reproducibility rules require tools available to everyone and disallow paid services or free trials requiring a credit card. Custom packages in submission notebooks are not accepted. Any private model, gated model, paid API, authenticated service, private package index, or unavailable external data should be flagged for organiser review.

## 9. Code Submission Requirements

Top-10 teams may be asked for code after leaderboard close and must respond within 48 hours. Teams placing 1st, 2nd, or 3rd must submit their winning solution model, code, and related report for verification and make both publicly available.

## 10. Reproducibility Requirements

If submitted code does not reproduce the leaderboard score, Zindi may adjust the rank to the reproduced score. If the code does not run, the entrant may be dropped from the top 10. Seeds should be set so reruns reproduce the same leaderboard position. Randomness that materially changes rank may result in rank adjustment to the closest reproducible score.

## 11. Disqualification or Leaderboard Adjustment Conditions

The rules allow disqualification for rule violations, unusable or low-value submissions, data leaks, cheating, non-response to code requests, code that does not run, and practices compromising challenge integrity. Scores and rankings on the leaderboard page are stated to remain subject to final review until July 12, 2026.

## 12. Local Evaluation Caveat

The local evaluation folder contains `rouge_1_f1_correct_cached_par.py`, `rouge_l_f1_correct_cached_par.py`, `afrollm_judge_batched_tokens_async.py`, `afrolm_bertscore_f1_cached_par.py`, and `benchmark.csv`. Static inspection found apparent entry-point/name inconsistencies in the local ROUGE-L script. The official scoring logic should be confirmed with organisers before using local ROUGE-L reruns for score adjustment.
