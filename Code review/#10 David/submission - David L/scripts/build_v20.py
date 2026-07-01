"""Build submission_v20.csv = v19 with Eng_Uga/Eng_Ken/Swa_Ken reranked by the
answer-CE-augmented selection ranker (deploy_sel_answer_ce.py).

LB re-confirmation test: the answer-CE showed +0.011/+0.0135/+0.0225 val cross-
fit gains on these subsets, but v19 (Lug, same mechanism) WASHED. This deploys
the answer-CE on the exact deployed pipeline (no pool change) so v20 vs v19
isolates whether the val gains transfer. Selection subsets -> all 3 columns =
the reranked answer (Eng_Uga keeps its routing).
"""
from pathlib import Path

import pandas as pd

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
SUB = DATA / "solution" / "submissions"
OUT = DATA / "solution" / "outputs"

base = pd.read_csv(SUB / "submission_v19.csv")
sel = pd.read_csv(OUT / "test_pred_sel_ace.csv")
assert sel.pred.notna().all() and (sel.pred.str.strip() != "").all()
assert sel.ID.isin(base.ID).all()

pmap = dict(zip(sel.ID, sel.pred))
mask = base.ID.isin(pmap)
assert mask.sum() == len(sel), (mask.sum(), len(sel))
before = base.loc[mask].set_index("ID")["TargetRLF1"].astype(str)
changed = int((before.reindex(sel.ID).values != sel.pred.values).sum())
for col in ["TargetRLF1", "TargetR1F1", "TargetLLM"]:
    base.loc[mask, col] = base.loc[mask, "ID"].map(pmap)
assert base.TargetRLF1.notna().all() and (base.TargetRLF1.str.strip() != "").all()
assert len(base) == 2618
out = SUB / "submission_v20.csv"
base.to_csv(out, index=False)
# breakdown of changes by subset
test = pd.read_csv(DATA / "Test.csv").set_index("ID")
chg_ids = before.index[before.reindex(sel.ID).values != sel.pred.values]
bd = test.loc[chg_ids, "subset"].value_counts().to_dict()
print(f"wrote {out}: {len(base)} rows, touched={mask.sum()}, changed vs v19={changed}  by-subset={bd}")
