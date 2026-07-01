"""3-way cross-base MBR pooling check on the gen subsets (val).

2-way pool (Qwen2.5-14B n32 + Qwen3-14B n16) was the validated LB win
(v16->v17 +0.0026). This asks whether adding a 3rd, different-lineage base
(Gemma-3-12B n16) lifts the pooled consensus further. mbr_self consensus
(no retrieval needed). Reports per subset:
  q25-only(32) | 2-way(48) | gemma-only(16) | 3-way(64) | delta(3way-2way) | oracle
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from eval_rouge import score_pairs

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
SUBSETS = ["Aka_Gha", "Eng_Gha", "Eng_Eth"]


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


def proxy_of(samples_by_id, ids, gold_by_id):
    preds = [samples_by_id[i][consensus_pick(samples_by_id[i])] for i in ids]
    r1, rl = score_pairs([gold_by_id[i] for i in ids], preds)
    return 0.5 * (r1.mean() + rl.mean())


def oracle_of(samples_by_id, ids, gold_by_id):
    o = []
    for i in ids:
        s = samples_by_id[i]
        r1, rl = score_pairs([gold_by_id[i]] * len(s), s)
        o.append(float(np.max(0.5 * (r1 + rl))))
    return float(np.mean(o))


def main():
    val = pd.read_csv(DATA / "Val.csv")
    q25 = pd.read_csv(OUT / "mbr_samples_14b_val_n32.csv")
    q3 = pd.read_csv(OUT / "mbr_samples_qwen3_14b_val_n16.csv")
    gm = pd.read_csv(OUT / "mbr_samples_gemma_val_n16.csv")
    for d in (q25, q3, gm):
        d["text"] = d["text"].astype(str)

    rows = []
    for s in SUBSETS:
        vq = val[val.subset == s]
        gold_by_id = dict(zip(vq.ID, vq.output.astype(str)))
        g25 = {i: g.text.tolist() for i, g in q25[q25.subset == s].groupby("ID")}
        g3 = {i: g.text.tolist() for i, g in q3[q3.subset == s].groupby("ID")}
        ggm = {i: g.text.tolist() for i, g in gm[gm.subset == s].groupby("ID")}
        ids = [i for i in vq.ID if i in g25 and i in g3 and i in ggm]

        two = {i: g25[i] + g3[i] for i in ids}
        three = {i: g25[i] + g3[i] + ggm[i] for i in ids}

        p25 = proxy_of(g25, ids, gold_by_id)
        p2 = proxy_of(two, ids, gold_by_id)
        pgm = proxy_of(ggm, ids, gold_by_id)
        p3 = proxy_of(three, ids, gold_by_id)
        orc3 = oracle_of(three, ids, gold_by_id)
        rows.append({"subset": s, "n": len(ids), "q25_n32": p25, "two_way": p2,
                     "gemma_n16": pgm, "three_way": p3, "delta_3v2": p3 - p2,
                     "oracle3": orc3})
        print(f"{s:8s} n={len(ids):4d} q25={p25:.4f} 2way={p2:.4f} gemma={pgm:.4f} "
              f"3way={p3:.4f} (delta vs 2way {p3-p2:+.4f}) oracle={orc3:.4f}", flush=True)

    rep = pd.DataFrame(rows)
    rep.to_csv(OUT / "exp_crossbase3_mbr.csv", index=False)
    print("\n(deploy 3-way only if delta_3v2 > ~+0.003 and Eng_Gha/Eng_Eth don't regress)\n",
          rep.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
