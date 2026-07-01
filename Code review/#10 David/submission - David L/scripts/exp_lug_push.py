"""Lug_Uga push: rerank WITHIN the CE-top-K using answer-content signals.

Diagnosis: oracle@5=0.757 vs CE-blend 0.664; the oracle candidate is in the
top-5 ~75% of the time but CE ranks it #1 only 41% — the top-K questions are
near-identical so question-similarity can't discriminate; the answer content
must. Cheap answer-aware reranking strategies tested here (CPU) before
committing to training an answer-side CE.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
CACHE = OUT / "emb_cache"
WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
S = "Lug_Uga"


def toks(t):
    return Counter(WORD_RE.findall(str(t).lower()))


def uf1c(ca, na, cb, nb):
    if not na or not nb:
        return 0.0
    inter = sum((ca & cb).values())
    if not inter:
        return 0.0
    p, r = inter / nb, inter / na
    return 2 * p * r / (p + r)


def nr(M):
    mn = M.min(axis=1, keepdims=True); mx = M.max(axis=1, keepdims=True)
    return (M - mn) / (mx - mn + 1e-9)


def main():
    z = dict(np.load(CACHE / f"blend_scores_val40_{S}.npz"))
    P = np.load(CACHE / f"rank_P_val40_{S}.npy")
    CE = np.load(CACHE / f"ce_scores_val_{S}.npy")
    topc = z["topc"]; nq, C = P.shape
    R, X, U, A = z["R"], z["X"], z["U"], z["A"]
    train = pd.read_csv(DATA / "Train.csv")
    tra = train[train.subset == S].reset_index(drop=True)["output"].astype(str).to_numpy()

    CEn = nr(CE)
    ce_blend = 0.4 * CEn + 0.2 * nr(R) + 0.2 * nr(X) + 0.2 * nr(A)
    base = P[np.arange(nq), ce_blend.argmax(1)].mean()

    # precompute candidate answer tokens + pairwise consensus per row
    cons = np.zeros((nq, C), dtype=np.float32)
    ans_tok = []
    for i in range(nq):
        cs = [toks(tra[topc[i, a]]) for a in range(C)]
        ns = [sum(c.values()) for c in cs]
        ans_tok.append((cs, ns))
        for a in range(C):
            cons[i, a] = np.mean([uf1c(cs[a], ns[a], cs[b], ns[b]) for b in range(C) if b != a])
    consn = nr(cons)

    def ach(Smat): return P[np.arange(nq), Smat.argmax(1)].mean()

    print(f"baseline CE-blend = {base:.4f}   oracle@40 = {P.max(1).mean():.4f}")
    print("\n=== add consensus to the blend ===")
    bestcfg = (None, base)
    for wcons in (0.1, 0.2, 0.3, 0.4, 0.5):
        v = ach(ce_blend + wcons * consn)
        print(f"  ce_blend + {wcons}*consensus = {v:.4f}")
        if v > bestcfg[1]:
            bestcfg = ((f"+{wcons}cons",), v)

    print("\n=== rerank WITHIN CE-blend top-K by consensus ===")
    order = np.argsort(-ce_blend, axis=1)
    for K in (3, 5, 8):
        picks = np.zeros(nq, dtype=int)
        for i in range(nq):
            cand = order[i, :K]
            picks[i] = cand[np.argmax(cons[i, cand])]
        print(f"  top-{K} -> consensus pick = {P[np.arange(nq), picks].mean():.4f}")

    print("\n=== rerank WITHIN CE-blend top-K by consensus*CE (answer central AND q-relevant) ===")
    for K in (3, 5, 8):
        picks = np.zeros(nq, dtype=int)
        for i in range(nq):
            cand = order[i, :K]
            picks[i] = cand[np.argmax((consn[i, cand] + CEn[i, cand]))]
        print(f"  top-{K} -> (cons+CE) pick = {P[np.arange(nq), picks].mean():.4f}")

    print("\n=== full grid: w_ce*CE + w_cons*cons + w_a*A + w_r*R + w_x*X ===")
    best = (None, 0)
    g = np.arange(0, 1.01, 0.1)
    Rn, Xn, An = nr(R), nr(X), nr(A)
    for wce in g:
        for wco in g:
            if wce + wco > 1.01: continue
            for wa in g:
                if wce + wco + wa > 1.01: continue
                rem = 1 - wce - wco - wa
                Ssum = wce * CEn + wco * consn + wa * An + rem * Rn
                v = ach(Ssum)
                if v > best[1]:
                    best = ((round(wce,1), round(wco,1), round(wa,1), round(rem,1)), v)
    print(f"  best (ce,cons,a,r) = {best[0]} -> {best[1]:.4f}  (vs deployed {base:.4f})")


if __name__ == "__main__":
    main()
