"""Split-half stability check of the blend-grid weights.

For each subset: load saved blend score matrices (R/X/U/A over top-20
candidates), recompute per-candidate ROUGE proxy P, then
  - pick best weights on half A -> evaluate on half B (and vice versa)
  - compare to the full-val best (the number we reported)
A small generalisation gap means the chosen weights are trustworthy.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from eval_rouge import score_pairs

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"

COMBOS = [(a / 10, b / 10, c / 10, (10 - a - b - c) / 10)
          for a in range(0, 11) for b in range(0, 11 - a) for c in range(0, 11 - a - b)]


def best_on(P, S_parts, rows):
    best = None
    for w in COMBOS:
        S = sum(wi * M for wi, M in zip(w, S_parts))
        picked = P[rows, S[rows].argmax(axis=1)].mean()
        if best is None or picked > best[1]:
            best = (w, picked)
    return best


def eval_w(P, S_parts, w, rows):
    S = sum(wi * M for wi, M in zip(w, S_parts))
    return P[rows, S[rows].argmax(axis=1)].mean()


def main():
    train = pd.read_csv(DATA / "Train.csv")
    val = pd.read_csv(DATA / "Val.csv")
    rng = np.random.RandomState(0)

    for s in ["Eng_Uga", "Eng_Ken", "Swa_Ken", "Lug_Uga", "Eng_Eth", "Aka_Gha", "Amh_Eth", "Eng_Gha"]:
        z = np.load(OUT / "emb_cache" / f"blend_scores_val_{s}.npz")
        topc, R, X, U, A = z["topc"], z["R"], z["X"], z["U"], z["A"]
        tr = train[train.subset == s].reset_index(drop=True)
        vq = val[val.subset == s].reset_index(drop=True)
        tr_ans = tr["output"].astype(str).to_numpy()
        gold = vq["output"].astype(str).tolist()
        nq, C = topc.shape
        flat_refs = [gold[i] for i in range(nq) for _ in range(C)]
        flat_preds = [str(tr_ans[topc[i, a]]) for i in range(nq) for a in range(C)]
        r1, rl = score_pairs(flat_refs, flat_preds)
        P = (0.5 * (r1 + rl)).reshape(nq, C)
        S_parts = [R, X, U, A]

        perm = rng.permutation(nq)
        hA, hB = perm[: nq // 2], perm[nq // 2:]
        wA, sA = best_on(P, S_parts, hA)
        wB, sB = best_on(P, S_parts, hB)
        cross_AB = eval_w(P, S_parts, wA, hB)
        cross_BA = eval_w(P, S_parts, wB, hA)
        wfull, sfull = best_on(P, S_parts, np.arange(nq))
        gap = sfull - 0.5 * (cross_AB + cross_BA)
        print(f"{s:8s} full_best={sfull:.4f} {wfull}  crossval={(0.5*(cross_AB+cross_BA)):.4f} "
              f"gap={gap:+.4f}  (wA={wA}, wB={wB})", flush=True)


if __name__ == "__main__":
    main()
