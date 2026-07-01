"""Per-subset base selection (val ROUGE) for the gen subsets.

We currently pool ALL bases uniformly for Aka/Eng_Gha/Eng_Eth. This asks: does
dropping a base on a subset where it's weak BEAT the uniform pool? For each gen
subset, compute the self-consensus proxy for the all-5 pool and each
leave-one-out, and report the best. (ROUGE only — the judge column may still
prefer max diversity, so treat as the ROUGE-optimal, not the final word.)
"""
from __future__ import annotations

import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from eval_rouge import score_pairs

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
SUBSETS = ["Aka_Gha", "Eng_Gha", "Eng_Eth"]
BASES = {"q25": "mbr_samples_14b_val_n32.csv", "q3": "mbr_samples_qwen3_14b_val_n16.csv",
         "gm": "mbr_samples_gemma_val_n16.csv", "mi": "mbr_samples_mistral_val_n16.csv",
         "ay": "mbr_samples_aya_val_n16.csv"}


def toks(t):
    return Counter(WORD_RE.findall(str(t).lower()))


def uf1(c1, c2):
    n1, n2 = sum(c1.values()), sum(c2.values())
    if not n1 or not n2:
        return 0.0
    inter = sum((c1 & c2).values())
    return 0.0 if not inter else 2 * (inter / n2) * (inter / n1) / ((inter / n2) + (inter / n1))


def consensus_proxy(pools_by_id, ids, gold_by_id):
    preds = []
    for sid in ids:
        pool = pools_by_id[sid]
        cs = [toks(x) for x in pool]
        k = len(cs)
        if k == 1:
            preds.append(pool[0]); continue
        best_i, best_u = 0, -1.0
        for i in range(k):
            u = np.mean([uf1(cs[i], cs[j]) for j in range(k) if j != i])
            if u > best_u:
                best_u, best_i = u, i
        preds.append(pool[best_i])
    r1, rl = score_pairs([gold_by_id[i] for i in ids], preds)
    return 0.5 * (r1.mean() + rl.mean())


def main():
    val = pd.read_csv(DATA / "Val.csv")
    dfs = {k: pd.read_csv(OUT / v) for k, v in BASES.items()}
    for d in dfs.values():
        d["text"] = d["text"].astype(str)

    print(f"{'subset':9s} {'all5':>7s} | drop-each (delta vs all5):")
    for s in SUBSETS:
        vq = val[val.subset == s]
        gold_by_id = dict(zip(vq.ID, vq.output.astype(str)))
        bs = {k: {i: g.text.tolist() for i, g in d[d.subset == s].groupby("ID")} for k, d in dfs.items()}
        ids = [i for i in vq.ID if all(i in bs[k] for k in BASES)]
        all5 = {i: sum((bs[k][i] for k in BASES), []) for i in ids}
        p_all = consensus_proxy(all5, ids, gold_by_id)
        line = f"{s:9s} {p_all:7.4f} |"
        best = ("all5", p_all)
        for drop in BASES:
            keep = [k for k in BASES if k != drop]
            pool = {i: sum((bs[k][i] for k in keep), []) for i in ids}
            p = consensus_proxy(pool, ids, gold_by_id)
            line += f"  -{drop}={p-p_all:+.4f}"
            if p > best[1]:
                best = (f"drop-{drop}", p)
        print(line + f"   BEST={best[0]} {best[1]:.4f}", flush=True)


if __name__ == "__main__":
    main()
