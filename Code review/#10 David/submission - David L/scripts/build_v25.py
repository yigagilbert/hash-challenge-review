"""Build submission_v25_crossbase4tv.csv = v17 with the gen subsets replaced by
4-WAY ALL-TRAIN+VAL cross-base pooled MBR picks (Qwen2.5-14B n32 + Qwen3-14B n16 + Gemma-3-12B
n16 = 64 samples/question, self-consensus).

Val (exp_crossbase3_mbr.py) 3-way vs deployed 2-way: Aka +0.0050, Eng_Gha
+0.0043, Eng_Eth +0.0113 (all clear +0.003, no regression). Generation regime
-> transfers. Sets all 3 columns to the pooled pick; judge column applied
afterwards by build_v21_judgecol.py.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
SUB = DATA / "solution" / "submissions"
OUT = DATA / "solution" / "outputs"
WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
GEN_SUBSETS = {"Aka_Gha", "Eng_Gha", "Eng_Eth"}


def toks(t):
    return Counter(WORD_RE.findall(str(t).lower()))


def uf1(c1, c2):
    n1, n2 = sum(c1.values()), sum(c2.values())
    if not n1 or not n2:
        return 0.0
    inter = sum((c1 & c2).values())
    if not inter:
        return 0.0
    p, r = inter / n2, inter / n1
    return 2 * p * r / (p + r)


def consensus_pick(samples):
    cs = [toks(x) for x in samples]
    k = len(cs)
    if k == 1:
        return 0
    best_i, best_u = 0, -1.0
    for i in range(k):
        u = np.mean([uf1(cs[i], cs[j]) for j in range(k) if j != i])
        if u > best_u:
            best_u, best_i = u, i
    return best_i


def main():
    q25 = pd.read_csv(OUT / "mbr_samples_14b_final_test_n32.csv")
    q3 = pd.read_csv(OUT / "mbr_samples_qwen3_tv_test_n16.csv")
    gm = pd.read_csv(OUT / "mbr_samples_gemma_tv_test_n16.csv")
    mi = pd.read_csv(OUT / "mbr_samples_mistral_tv_test_n16.csv")
    for d in (q25, q3, gm, mi):
        d["text"] = d["text"].astype(str)
        assert set(d.subset.unique()) == GEN_SUBSETS, set(d.subset.unique())

    g25 = {sid: g.text.tolist() for sid, g in q25.groupby("ID")}
    g3 = {sid: g.text.tolist() for sid, g in q3.groupby("ID")}
    ggm = {sid: g.text.tolist() for sid, g in gm.groupby("ID")}
    gmi = {sid: g.text.tolist() for sid, g in mi.groupby("ID")}
    ids = [i for i in g25 if i in g3 and i in ggm and i in gmi]

    picks = {}
    for sid in ids:
        pool = g25[sid] + g3[sid] + ggm[sid] + gmi[sid]
        picks[sid] = pool[consensus_pick(pool)]

    base = pd.read_csv(SUB / "submission_v17_judgecol.csv")
    mask = base.ID.isin(picks)
    assert mask.sum() == len(picks), (mask.sum(), len(picks))
    before = base.loc[mask].set_index("ID")["TargetRLF1"]
    changed = int((before.reindex(ids).values != pd.Series(picks).reindex(ids).values).sum())
    for col in ["TargetRLF1", "TargetR1F1", "TargetLLM"]:
        base.loc[mask, col] = base.loc[mask, "ID"].map(picks)
    assert base.TargetRLF1.notna().all() and (base.TargetRLF1.str.strip() != "").all()
    assert len(base) == 2618
    out = SUB / "submission_v25_crossbase4tv.csv"
    base.to_csv(out, index=False)
    print(f"wrote {out}: {len(base)} rows, gen touched={mask.sum()}, changed vs v23={changed}, "
          f"pool/ID={len(g25[ids[0]])+len(g3[ids[0]])+len(ggm[ids[0]])+len(gmi[ids[0]])}")


if __name__ == "__main__":
    main()
