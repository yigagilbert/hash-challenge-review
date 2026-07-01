"""Build submission_v15_n32.csv = v12 with the three gen subsets
(Aka_Gha, Eng_Gha, Eng_Eth) replaced by Qwen2.5-14B (train+val adapter,
MBR-32, trainval pool) test predictions.

Same recipe as build_v13.py but n=32 instead of n=16. Same-draw val scaling
(mbr_5050): Aka 0.3380->0.3407 (+0.0027), Eng_Gha 0.4102->0.4134 (+0.0032),
Eng_Eth 0.6994->0.7013 (+0.0019).
"""
from pathlib import Path

import pandas as pd

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
SUB = DATA / "solution" / "submissions"
OUT = DATA / "solution" / "outputs"

GEN_SUBSETS = {"Aka_Gha", "Eng_Gha", "Eng_Eth"}

v12 = pd.read_csv(SUB / "submission_v12_mbr16.csv")
preds = pd.read_csv(OUT / "test_pred_mbrdec_14b_final_test_n32.csv")

assert set(preds.subset) == GEN_SUBSETS, set(preds.subset)
assert preds.pred.notna().all() and (preds.pred.str.strip() != "").all(), "empty preds"
assert preds.ID.isin(v12.ID).all(), "ID mismatch vs v12"

pred_map = dict(zip(preds.ID, preds.pred))
mask = v12.ID.isin(pred_map)
assert mask.sum() == len(preds), (mask.sum(), len(preds))
for col in ["TargetRLF1", "TargetR1F1", "TargetLLM"]:
    v12.loc[mask, col] = v12.loc[mask, "ID"].map(pred_map)

out = SUB / "submission_v15_n32.csv"
v12.to_csv(out, index=False)
print(f"wrote {out}: {len(v12)} rows, replaced {mask.sum()} gen rows")
