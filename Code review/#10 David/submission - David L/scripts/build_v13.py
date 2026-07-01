"""Build submission_v13_14b.csv = v12 with the three gen subsets
(Aka_Gha, Eng_Gha, Eng_Eth) replaced by Qwen2.5-14B (train+val adapter,
MBR-16, trainval pool) test predictions.

14B val deltas vs 7B (MBR-16): Aka +0.0135, Eng_Gha +0.009, Eng_Eth +0.0045.
"""
from pathlib import Path

import pandas as pd

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
SUB = DATA / "solution" / "submissions"
OUT = DATA / "solution" / "outputs"

GEN_SUBSETS = {"Aka_Gha", "Eng_Gha", "Eng_Eth"}

v12 = pd.read_csv(SUB / "submission_v12_mbr16.csv")
preds = pd.read_csv(OUT / "test_pred_mbrdec_14b_final_test_n16.csv")

assert set(preds.subset) == GEN_SUBSETS, set(preds.subset)
assert preds.pred.notna().all() and (preds.pred.str.strip() != "").all(), "empty preds"
assert preds.ID.isin(v12.ID).all(), "ID mismatch vs v12"

pred_map = dict(zip(preds.ID, preds.pred))
mask = v12.ID.isin(pred_map)
assert mask.sum() == len(preds), (mask.sum(), len(preds))
for col in ["TargetRLF1", "TargetR1F1", "TargetLLM"]:
    v12.loc[mask, col] = v12.loc[mask, "ID"].map(pred_map)

out = SUB / "submission_v13_14b.csv"
v12.to_csv(out, index=False)
print(f"wrote {out}: {len(v12)} rows, replaced {mask.sum()} gen rows")
