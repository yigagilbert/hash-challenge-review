"""Build submission_v18.csv = v17 with Eng_Uga TargetLLM reverted to the
retrieved (sel) answer.

LB decomposition (v14->v17) showed the Eng_Uga router helps the ROUGE columns
(+0.0017 R1 / +0.0012 RL) but HURTS the judge column (-0.0067) because 7B-gen
answers in a selection subset's TargetLLM are penalised by the (different) LB
judge — the "selection-subset judge swaps are closed cross-model" rule. Since
the LB scores each column independently, keep the routed gen answer in the two
ROUGE columns and put the retrieved answer back in TargetLLM. Expected: keep
v17's ROUGE (0.682/0.6076) + cross-base judge gain, recover the ~0.0067 judge
loss -> projected composite ~0.6946.
"""
from pathlib import Path

import pandas as pd

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
SUB = DATA / "solution" / "submissions"
OUT = DATA / "solution" / "outputs"

base = pd.read_csv(SUB / "submission_v17_judgecol.csv")
test = pd.read_csv(DATA / "Test.csv").set_index("ID")
sel = pd.read_csv(OUT / "test_pred_v7_retrieval.csv").set_index("ID")["pred"].astype(str)

uga_ids = test.index[test.subset == "Eng_Uga"]
sel_map = sel.reindex(uga_ids)
assert sel_map.notna().all() and (sel_map.str.strip() != "").all(), "missing/empty sel"

mask = base.ID.isin(set(uga_ids))
assert mask.sum() == len(uga_ids), (mask.sum(), len(uga_ids))
before = base.loc[mask].set_index("ID")["TargetLLM"].astype(str)
base.loc[mask, "TargetLLM"] = base.loc[mask, "ID"].map(sel_map)
after = base.loc[mask].set_index("ID")["TargetLLM"].astype(str)
reverted = int((before.reindex(uga_ids).values != after.reindex(uga_ids).values).sum())

assert base.TargetLLM.notna().all() and (base.TargetLLM.str.strip() != "").all()
assert len(base) == 2618
out = SUB / "submission_v18.csv"
base.to_csv(out, index=False)
print(f"wrote {out}: {len(base)} rows, Eng_Uga TargetLLM set to sel; reverted {reverted} routed rows")
