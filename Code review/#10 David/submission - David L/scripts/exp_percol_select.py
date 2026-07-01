"""Phase A: size the headroom of per-column (R1 vs RL) sample selection
over the saved val MBR-16 samples — CPU only.

For each question's 16 samples compute:
  - consensus picks: unigram-F1 consensus (current selector ~ mbr_self)
    vs LCS-F1 consensus (RL-flavoured)
  - oracle picks per metric (upper bound, uses gold)
Report mean R1/RL of each policy per subset.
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


def lcs_len(a, b):
    n, m = len(a), len(b)
    if not n or not m:
        return 0
    prev = [0] * (m + 1)
    for i in range(n):
        cur = [0] * (m + 1)
        ai = a[i]
        for j in range(m):
            cur[j + 1] = prev[j] + 1 if ai == b[j] else max(prev[j + 1], cur[j])
        prev = cur
    return prev[m]


def lcs_f1(a, b):
    if not a or not b:
        return 0.0
    l = lcs_len(a, b)
    if not l:
        return 0.0
    p, r = l / len(b), l / len(a)
    return 2 * p * r / (p + r)


def uf1(c1, c2):
    n1, n2 = sum(c1.values()), sum(c2.values())
    if not n1 or not n2:
        return 0.0
    inter = sum((c1 & c2).values())
    if not inter:
        return 0.0
    p, r = inter / n2, inter / n1
    return 2 * p * r / (p + r)


def main():
    samples = pd.read_csv(OUT / "mbr_samples_14b_val_n16.csv")
    val = pd.read_csv(DATA / "Val.csv")[["ID", "output"]]
    gold = dict(zip(val.ID, val.output.astype(str)))

    # per-sample true scores (vectorised over the whole frame)
    g = [gold[i] for i in samples.ID]
    r1, rl = score_pairs(g, samples.text.astype(str).tolist())
    samples["r1"], samples["rl"] = r1, rl

    rows = []
    for (sid, subset), grp in samples.groupby(["ID", "subset"], sort=False):
        texts = grp.text.astype(str).tolist()
        toks = [WORD_RE.findall(t.lower()) for t in texts]
        cnts = [Counter(t) for t in toks]
        k = len(texts)
        u_cons = np.zeros(k)
        l_cons = np.zeros(k)
        for i in range(k):
            u_cons[i] = np.mean([uf1(cnts[i], cnts[j]) for j in range(k) if j != i])
            l_cons[i] = np.mean([lcs_f1(toks[i], toks[j]) for j in range(k) if j != i])
        gr1 = grp.r1.to_numpy()
        grl = grp.rl.to_numpy()
        rows.append({
            "ID": sid, "subset": subset,
            "u_pick_r1": gr1[u_cons.argmax()], "u_pick_rl": grl[u_cons.argmax()],
            "l_pick_r1": gr1[l_cons.argmax()], "l_pick_rl": grl[l_cons.argmax()],
            "oracle_r1": gr1.max(), "oracle_rl": grl.max(),
            "same_pick": int(u_cons.argmax() == l_cons.argmax()),
        })
    df = pd.DataFrame(rows)
    agg = df.groupby("subset").agg(
        n=("ID", "size"),
        u_pick_r1=("u_pick_r1", "mean"), l_pick_r1=("l_pick_r1", "mean"),
        oracle_r1=("oracle_r1", "mean"),
        u_pick_rl=("u_pick_rl", "mean"), l_pick_rl=("l_pick_rl", "mean"),
        oracle_rl=("oracle_rl", "mean"),
        same_pick=("same_pick", "mean"),
    ).round(4)
    print(agg.to_string())
    df.to_csv(OUT / "exp_percol_select_val.csv", index=False)


if __name__ == "__main__":
    main()
