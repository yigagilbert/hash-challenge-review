"""Build submission_v16_router.csv = v15 (n=32 gen + judge col) with Eng_Uga
routed by the judge-augmented per-question router.

Eng_Uga: route between gen (qlora2 RAG) and sel (v7_retrieval, the deployed
arm). The pseudo-judge feature lifted the cross-fitted val gain to +0.0072
(base lexical router was +0.0034) and — unlike the lexical router — the
val/test gen-routing fractions agree (val 0.480 vs test 0.496), so there is no
feature shift. 187/744 Eng_Uga test rows switch sel->gen. All three columns
get the routed pick (selection subsets carry no judge-column swap).
"""
from pathlib import Path

import pandas as pd

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
SUB = DATA / "solution" / "submissions"
OUT = DATA / "solution" / "outputs"

base = pd.read_csv(SUB / "submission_v15_judgecol.csv")
routed = pd.read_csv(OUT / "test_pred_router_judge_Eng_Uga.csv")

assert routed.pred.notna().all() and (routed.pred.str.strip() != "").all(), "empty routed preds"
assert routed.ID.isin(base.ID).all(), "ID mismatch vs v15"

pred_map = dict(zip(routed.ID, routed.pred))
mask = base.ID.isin(pred_map)
assert mask.sum() == len(routed), (mask.sum(), len(routed))

# count genuine changes (router switched sel->gen) before overwriting
before = base.loc[mask].set_index("ID")["TargetRLF1"]
changed = int((before.reindex(routed.ID).values != routed.pred.values).sum())

for col in ["TargetRLF1", "TargetR1F1", "TargetLLM"]:
    base.loc[mask, col] = base.loc[mask, "ID"].map(pred_map)

assert base.TargetRLF1.notna().all() and (base.TargetRLF1.str.strip() != "").all()
assert len(base) == 2618
out = SUB / "submission_v16_router.csv"
base.to_csv(out, index=False)
print(f"wrote {out}: {len(base)} rows, Eng_Uga rows touched={mask.sum()}, actually changed vs v15={changed}")
