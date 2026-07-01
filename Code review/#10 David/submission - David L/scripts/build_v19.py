"""Build submission_v19.csv = v17 (best, 0.6929) with Lug_Uga reranked by the
question-CE + answer-CE blend.

Lug is a selection subset (all 3 columns carry the same retrieved answer; no
judge-column swap). val cross-fit: 0.6642 -> 0.6873 (+0.0231, split-half gap
0.0029). Lug = 14.3% of test -> est +0.0024 LB. 110/374 Lug rows re-picked.
"""
from pathlib import Path

import pandas as pd

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
SUB = DATA / "solution" / "submissions"
OUT = DATA / "solution" / "outputs"

base = pd.read_csv(SUB / "submission_v17_judgecol.csv")
lug = pd.read_csv(OUT / "test_pred_lug_qce_ace.csv")
assert lug.pred.notna().all() and (lug.pred.str.strip() != "").all()
assert lug.ID.isin(base.ID).all()

pmap = dict(zip(lug.ID, lug.pred))
mask = base.ID.isin(pmap)
assert mask.sum() == len(lug), (mask.sum(), len(lug))
before = base.loc[mask].set_index("ID")["TargetRLF1"].astype(str)
changed = int((before.reindex(lug.ID).values != lug.pred.values).sum())
for col in ["TargetRLF1", "TargetR1F1", "TargetLLM"]:
    base.loc[mask, col] = base.loc[mask, "ID"].map(pmap)
assert base.TargetRLF1.notna().all() and (base.TargetRLF1.str.strip() != "").all()
assert len(base) == 2618
out = SUB / "submission_v19.csv"
base.to_csv(out, index=False)
print(f"wrote {out}: {len(base)} rows, Lug touched={mask.sum()}, changed vs v17={changed}")
