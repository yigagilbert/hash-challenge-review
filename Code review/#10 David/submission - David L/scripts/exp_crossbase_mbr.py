"""Cross-base MBR pooling on the gen subsets (val).

Same-base pooling (r32+r64) was a wash. This tests DIFFERENT-base pooling:
combine Qwen2.5-14B (n=32) + Qwen3-14B (n=16) samples per question and run the
self-consensus MBR selector over the pooled set. Qwen3-14B tied Qwen2.5-14B
alone, but if its samples are stylistically different they can raise the
oracle and the consensus pick. mbr_self needs no retrieval (matched mbr_5050
at n=32; beat it on Aka), so this is CPU-only.

Reports per subset: qwen2.5-only(32), qwen3-only(16), pooled(48), and the
pooled oracle (max achievable) to size the headroom.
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
    """Index of sample maximising mean unigram-F1 vs the other samples."""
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


def picks_and_oracle(samples_by_id, ids, gold_by_id):
    picks, oracle = [], []
    for sid in ids:
        s = samples_by_id[sid]
        picks.append(s[consensus_pick(s)])
        r1, rl = score_pairs([gold_by_id[sid]] * len(s), s)
        oracle.append(float(np.max(0.5 * (r1 + rl))))
    return picks, float(np.mean(oracle))


def main():
    val = pd.read_csv(DATA / "Val.csv")
    q25 = pd.read_csv(OUT / "mbr_samples_14b_val_n32.csv")
    q3 = pd.read_csv(OUT / "mbr_samples_qwen3_14b_val_n16.csv")
    q25["text"] = q25["text"].astype(str)
    q3["text"] = q3["text"].astype(str)

    rows = []
    for s in SUBSETS:
        vq = val[val.subset == s]
        gold_by_id = dict(zip(vq.ID, vq.output.astype(str)))
        ids = [i for i in vq.ID if i in set(q25[q25.subset == s].ID)]

        g25 = {sid: g.text.tolist() for sid, g in q25[q25.subset == s].groupby("ID")}
        g3 = {sid: g.text.tolist() for sid, g in q3[q3.subset == s].groupby("ID")}
        ids = [i for i in ids if i in g3]  # keep only ids present in both
        pooled = {sid: g25[sid] + g3[sid] for sid in ids}

        gold = [gold_by_id[i] for i in ids]
        p25, _ = picks_and_oracle(g25, ids, gold_by_id)
        p3, _ = picks_and_oracle(g3, ids, gold_by_id)
        pp, orc = picks_and_oracle(pooled, ids, gold_by_id)

        def proxy(preds):
            r1, rl = score_pairs(gold, preds)
            return 0.5 * (r1.mean() + rl.mean())

        rows.append({"subset": s, "n": len(ids),
                     "q25_n32": proxy(p25), "q3_n16": proxy(p3),
                     "pooled_48": proxy(pp), "pooled_oracle": orc})
        print(f"{s:8s} n={len(ids):4d} q25={proxy(p25):.4f} q3={proxy(p3):.4f} "
              f"pooled={proxy(pp):.4f} (delta vs q25 {proxy(pp)-proxy(p25):+.4f}) "
              f"oracle={orc:.4f}", flush=True)

    rep = pd.DataFrame(rows)
    rep.to_csv(OUT / "exp_crossbase_mbr.csv", index=False)
    print("\n", rep.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
