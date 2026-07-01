"""Build submission_v24_persubset.csv = v23 with PER-SUBSET base pools.

Per-subset selection (exp_per_subset_pool.py): Aya-Expanse HELPS Eng_Gha/
Eng_Eth (+0.0013/+0.0051 val) but DRAGS Aka_Gha (-0.0012). So:
  Aka_Gha   -> keep v23's 4-way pick (Qwen2.5+Qwen3+Gemma+Mistral), unchanged
  Eng_Gha   -> 5-way pool (+ Aya-Expanse) consensus
  Eng_Eth   -> 5-way pool (+ Aya-Expanse) consensus
Only Eng_Gha/Eng_Eth ROUGE columns change vs v23. Judge column re-done by
build_v24_judgecol.py over the per-subset 5-way pools.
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
ADD_AYA = {"Eng_Gha", "Eng_Eth"}   # subsets that get Aya-Expanse added (5-way)
BASE4 = ["mbr_samples_14b_final_test_n32.csv", "mbr_samples_qwen3_14b_final_test_n16.csv",
         "mbr_samples_gemma_final_test_n16.csv", "mbr_samples_mistral_final_test_n16.csv"]


def toks(t):
    return Counter(WORD_RE.findall(str(t).lower()))


def uf1(c1, c2):
    n1, n2 = sum(c1.values()), sum(c2.values())
    if not n1 or not n2:
        return 0.0
    inter = sum((c1 & c2).values())
    return 0.0 if not inter else 2 * (inter / n2) * (inter / n1) / ((inter / n2) + (inter / n1))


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
    base4 = pd.concat([pd.read_csv(OUT / f) for f in BASE4], ignore_index=True)
    base4 = base4[base4.subset.isin(ADD_AYA)]
    aya = pd.read_csv(OUT / "mbr_samples_aya_final_test_n16.csv")
    assert set(aya.subset.unique()) <= ADD_AYA, set(aya.subset.unique())
    alls = pd.concat([base4, aya], ignore_index=True)
    alls["text"] = alls["text"].astype(str)

    pools = {sid: g.text.tolist() for sid, g in alls.groupby("ID")}
    picks = {sid: pools[sid][consensus_pick(pools[sid])] for sid in pools}

    base = pd.read_csv(SUB / "submission_v23_judgecol.csv")
    mask = base.ID.isin(picks)
    assert mask.sum() == len(picks), (mask.sum(), len(picks))
    before = base.loc[mask].set_index("ID")["TargetRLF1"]
    changed = int((before.reindex(list(picks)).values != pd.Series(picks).reindex(list(picks)).values).sum())
    for col in ["TargetRLF1", "TargetR1F1", "TargetLLM"]:
        base.loc[mask, col] = base.loc[mask, "ID"].map(picks)
    assert base.TargetRLF1.notna().all() and (base.TargetRLF1.str.strip() != "").all()
    assert len(base) == 2618
    out = SUB / "submission_v24_persubset.csv"
    base.to_csv(out, index=False)
    print(f"wrote {out}: Eng_Gha+Eng_Eth touched={mask.sum()}, changed vs v23={changed}, "
          f"pool/ID={len(pools[list(picks)[0]])}")


if __name__ == "__main__":
    main()
