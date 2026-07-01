"""5-way cross-base MBR pooling check on the gen subsets (val).

Compares 3-way (Qwen2.5 n32 + Qwen3 n16 + Gemma n16 = 64) vs 4-way (+Mistral-
Nemo n16 = 80), self-consensus. Reports per subset:
  3way(64) | mistral_alone(16) | 4way(80) | delta(4v3) | oracle
Decision: deploy 5-way only if delta_5v4 > ~+0.002 (Aya); watch Eng_Gha esp. (saturation signal otherwise).
ROUGE columns only here; judge column stays n16 per the v21 finding.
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
    files = {"q25": "mbr_samples_14b_val_n32.csv", "q3": "mbr_samples_qwen3_14b_val_n16.csv",
             "gm": "mbr_samples_gemma_val_n16.csv", "mi": "mbr_samples_mistral_val_n16.csv", "ay": "mbr_samples_aya_val_n16.csv"}
    dfs = {k: pd.read_csv(OUT / v) for k, v in files.items()}
    for d in dfs.values():
        d["text"] = d["text"].astype(str)

    rows = []
    for s in SUBSETS:
        vq = val[val.subset == s]
        gold_by_id = dict(zip(vq.ID, vq.output.astype(str)))
        g = {k: {i: gg.text.tolist() for i, gg in d[d.subset == s].groupby("ID")} for k, d in dfs.items()}
        ids = [i for i in vq.ID if all(i in g[k] for k in files)]

        three = {i: g["q25"][i] + g["q3"][i] + g["gm"][i] for i in ids}
        four = {i: g["q25"][i] + g["q3"][i] + g["gm"][i] + g["mi"][i] for i in ids}
        five = {i: four[i] + g["ay"][i] for i in ids}
        p3 = proxy_of(three, ids, gold_by_id)
        pmi = proxy_of(g["mi"], ids, gold_by_id)
        p4 = proxy_of(four, ids, gold_by_id)
        pay = proxy_of(g["ay"], ids, gold_by_id)
        p5 = proxy_of(five, ids, gold_by_id)
        orc5 = oracle_of(five, ids, gold_by_id)
        rows.append({"subset": s, "n": len(ids), "four_way": p4, "aya_n16": pay,
                     "five_way": p5, "delta_5v4": p5 - p4, "oracle5": orc5})
        print(f"{s:8s} n={len(ids):4d} 4way={p4:.4f} aya={pay:.4f} 5way={p5:.4f} "
              f"(delta vs 4way {p5-p4:+.4f}) oracle={orc5:.4f}", flush=True)

    rep = pd.DataFrame(rows)
    rep.to_csv(OUT / "exp_crossbase5_mbr.csv", index=False)
    print("\n(deploy 5-way only if delta_5v4 > ~+0.002 (Aya); watch Eng_Gha esp. = still worth it; else saturated)\n",
          rep.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
