"""Build submission_v17_crossbase.csv = v16 with the gen subsets (Aka_Gha,
Eng_Gha, Eng_Eth) replaced by CROSS-BASE pooled MBR picks.

Pool Qwen2.5-14B (final adapter, test n=32) + Qwen3-14B (train-only adapter,
test n=16) samples per question and take the self-consensus pick. Val gains
vs the deployed Qwen2.5-only mbr_5050 picks: Aka +0.0062, Eng_Gha +0.0083,
Eng_Eth +0.0049 (cross-base diversity, not a stronger model — Qwen3 alone is
slightly worse). Sets all three columns to the pooled pick; the judge-column
swap is applied afterwards by build_v17_judgecol.py.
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
    q3 = pd.read_csv(OUT / "mbr_samples_qwen3_14b_final_test_n16.csv")
    q25["text"] = q25["text"].astype(str)
    q3["text"] = q3["text"].astype(str)
    assert set(q25.subset.unique()) == GEN_SUBSETS, set(q25.subset.unique())
    assert set(q3.subset.unique()) == GEN_SUBSETS, set(q3.subset.unique())

    g25 = {sid: g.text.tolist() for sid, g in q25.groupby("ID")}
    g3 = {sid: g.text.tolist() for sid, g in q3.groupby("ID")}
    ids = [i for i in g25 if i in g3]
    assert len(ids) == len(g25) == len(g3), (len(ids), len(g25), len(g3))

    picks = {}
    for sid in ids:
        pool = g25[sid] + g3[sid]
        picks[sid] = pool[consensus_pick(pool)]

    base = pd.read_csv(SUB / "submission_v16_router.csv")
    mask = base.ID.isin(picks)
    assert mask.sum() == len(picks), (mask.sum(), len(picks))
    before = base.loc[mask].set_index("ID")["TargetRLF1"]
    changed = int((before.reindex(ids).values != pd.Series(picks).reindex(ids).values).sum())
    for col in ["TargetRLF1", "TargetR1F1", "TargetLLM"]:
        base.loc[mask, col] = base.loc[mask, "ID"].map(picks)
    assert base.TargetRLF1.notna().all() and (base.TargetRLF1.str.strip() != "").all()
    assert len(base) == 2618
    out = SUB / "submission_v17_crossbase.csv"
    base.to_csv(out, index=False)
    print(f"wrote {out}: {len(base)} rows, gen rows touched={mask.sum()}, "
          f"changed vs v16={changed}, pool size/ID={len(g25[ids[0]])+len(g3[ids[0]])}")


if __name__ == "__main__":
    main()
