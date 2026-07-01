"""Cross-validate the Lug qCE+aCE blend before trusting the +0.022 grid gain.

The full-val grid (qCE,aCE,A,R)=(.3,.3,.1,.3)->0.6865 can overfit 4 weights on
846 rows. Honest test: 2-fold cross-fit by query (grid-search weights on one
half, apply to the other) + split-half gap. Deploy only if the cross-fitted
proxy clears the deployed 0.6642 by a stable margin.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
CACHE = DATA / "solution" / "outputs" / "emb_cache"
S = "Lug_Uga"


def nr(M):
    mn = M.min(axis=1, keepdims=True); mx = M.max(axis=1, keepdims=True)
    return (M - mn) / (mx - mn + 1e-9)


def main():
    z = dict(np.load(CACHE / f"blend_scores_val40_{S}.npz"))
    P = np.load(CACHE / f"rank_P_val40_{S}.npy")
    qCE = nr(np.load(CACHE / f"ce_scores_val_{S}.npy"))
    aCE = nr(np.load(CACHE / f"ce_ans_scores_val_{S}.npy"))
    Rn, Xn, An = nr(z["R"]), nr(z["X"]), nr(z["A"])
    nq, C = P.shape
    feats = {"qCE": qCE, "aCE": aCE, "A": An, "R": Rn, "X": Xn}

    def proxy(weights, rows):
        M = sum(w * feats[k] for k, w in weights.items())
        idx = M[rows].argmax(1)
        return P[rows, idx].mean()

    def grid_best(rows):
        best = ({}, 0)
        g = np.arange(0, 1.01, 0.1)
        for wq in g:
            for wa in g:
                if wq + wa > 1.01: continue
                for wA in g:
                    if wq + wa + wA > 1.01: continue
                    for wr in g:
                        if wq + wa + wA + wr > 1.01: continue
                        wx = round(1 - wq - wa - wA - wr, 1)
                        W = {"qCE": wq, "aCE": wa, "A": wA, "R": wr, "X": wx}
                        v = proxy(W, rows)
                        if v > best[1]:
                            best = (W, v)
        return best

    rng = np.random.RandomState(0)
    perm = rng.permutation(nq)
    f0, f1 = perm[: nq // 2], perm[nq // 2:]

    # deployed baseline (question-CE blend) for reference, full val
    dep = proxy({"qCE": 0.4, "A": 0.2, "R": 0.2, "X": 0.2}, np.arange(nq))
    full = grid_best(np.arange(nq))

    # cross-fit: fit on f0 apply f1, fit on f1 apply f0
    W0, v0_in = grid_best(f0); v0_out = proxy(W0, f1)
    W1, v1_in = grid_best(f1); v1_out = proxy(W1, f0)
    cross = (v0_out * len(f1) + v1_out * len(f0)) / nq

    print(f"deployed (qCE-blend) full-val      = {dep:.4f}")
    print(f"full-val grid (optimistic)         = {full[1]:.4f}  W={ {k:round(v,1) for k,v in full[0].items() if v>0} }")
    print(f"fold0 fit -> in {v0_in:.4f} / out {v0_out:.4f}  W0={ {k:round(v,1) for k,v in W0.items() if v>0} }")
    print(f"fold1 fit -> in {v1_in:.4f} / out {v1_out:.4f}  W1={ {k:round(v,1) for k,v in W1.items() if v>0} }")
    print(f"CROSS-FITTED (honest)              = {cross:.4f}   (vs deployed {dep:.4f}, gain {cross-dep:+.4f})")
    print(f"split-half in/out gap              = {abs((v0_in+v1_in)/2 - cross):.4f}")


if __name__ == "__main__":
    main()
