"""Deep diagnostic of the Lug_Uga selection headroom (val, C=40).

Deployed = CE-blend (0.4 CE + 0.2 R + 0.2 X + 0.2 A) ~ 0.664; oracle@40 ~ 0.84.
Questions:
  1. Selector ladder: top1 / blend(no CE) / CE-only / CE-blend / oracle@K.
  2. How DEEP is the good answer? oracle@K for K=1,2,3,5,10,20,40.
  3. Does CE already rank the oracle candidate high (blend dilutes it) or can
     CE not find it (need a better reranker)? -> rank CE assigns to the
     oracle candidate.
  4. Fail rows (achieved<0.3): is the oracle candidate rankable (shallow) or
     deep/ambiguous?
  5. Recoverable headroom = rows where oracle>0.5, achieved<0.3, oracle cand in
     CE top-5.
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


def uf1(a, b):
    ca, cb = toks(a), toks(b)
    na, nb = sum(ca.values()), sum(cb.values())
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
    P = np.load(CACHE / f"rank_P_val40_{S}.npy")        # (nq,40) per-cand ROUGE
    CE = np.load(CACHE / f"ce_scores_val_{S}.npy")       # (nq,40)
    topc = z["topc"]; nq, C = P.shape
    R, X, U, A = z["R"], z["X"], z["U"], z["A"]

    train = pd.read_csv(DATA / "Train.csv"); val = pd.read_csv(DATA / "Val.csv")
    tr = train[train.subset == S].reset_index(drop=True)
    vq = val[val.subset == S].reset_index(drop=True)
    trq = tr["input"].astype(str).to_numpy()
    qs = vq["input"].astype(str).to_numpy()

    # ----- selector ladder -----
    CEn = nr(CE)
    blend_noCE = 0.34 * R + 0.33 * X + 0.33 * U          # approx prior blend
    ce_blend = 0.4 * CEn + 0.2 * nr(R) + 0.2 * nr(X) + 0.2 * nr(A)
    def ach(S_): return P[np.arange(nq), S_.argmax(1)]
    ladder = {
        "top1_fused": P[:, 0],
        "blend_noCE": ach(blend_noCE),
        "CE_only": ach(CE),
        "CE_blend(deployed)": ach(ce_blend),
    }
    print("=== selector ladder (val proxy) ===")
    for k, v in ladder.items():
        print(f"  {k:22s} {v.mean():.4f}")
    print(f"  {'oracle@40':22s} {P.max(1).mean():.4f}")

    # ----- depth: oracle@K -----
    print("\n=== oracle@K (best candidate within top-K fused) ===")
    for K in (1, 2, 3, 5, 10, 20, 40):
        print(f"  oracle@{K:<2d} = {P[:, :K].max(1).mean():.4f}")

    # ----- where does the oracle candidate sit, and does CE rank it high? -----
    oracle_pos = P.argmax(1)                              # fused-rank position of best cand
    ce_order = np.argsort(-CE, axis=1)                    # CE ranking
    ce_rank_of_oracle = np.array([int(np.where(ce_order[i] == oracle_pos[i])[0][0]) for i in range(nq)])
    print("\n=== position of the ORACLE candidate ===")
    print(f"  in fused order: median rank={int(np.median(oracle_pos))}, "
          f"% in top-5={100*(oracle_pos<5).mean():.0f}, top-10={100*(oracle_pos<10).mean():.0f}")
    print(f"  in CE order:    median rank={int(np.median(ce_rank_of_oracle))}, "
          f"% CE ranks it top-1={100*(ce_rank_of_oracle==0).mean():.0f}, "
          f"top-3={100*(ce_rank_of_oracle<3).mean():.0f}, top-5={100*(ce_rank_of_oracle<5).mean():.0f}")

    # ----- fail-row anatomy -----
    achieved = ladder["CE_blend(deployed)"]
    oracle = P.max(1)
    fail = achieved < 0.3
    print(f"\n=== FAIL rows (CE-blend achieved<0.3): {fail.sum()}/{nq} ({100*fail.mean():.0f}%) ===")
    print(f"  of fails: oracle>0.5 (good cand EXISTS) = {100*(oracle[fail]>0.5).mean():.0f}%")
    print(f"  of fails: oracle<0.2 (retrieval miss)   = {100*(oracle[fail]<0.2).mean():.0f}%")
    rec = fail & (oracle > 0.5) & (ce_rank_of_oracle < 5)
    rec_shallow = fail & (oracle > 0.5) & (oracle_pos < 5)
    print(f"  RECOVERABLE (oracle>0.5 & CE ranks oracle-cand top-5): {rec.sum()} rows "
          f"= +{(oracle[rec]-achieved[rec]).sum()/nq:.4f} val if captured")
    print(f"  RECOVERABLE (oracle>0.5 & oracle-cand in fused top-5): {rec_shallow.sum()} rows "
          f"= +{(oracle[rec_shallow]-achieved[rec_shallow]).sum()/nq:.4f} val")

    # ----- headroom decomposition by depth of the oracle cand -----
    print("\n=== headroom (oracle-achieved) by oracle-candidate depth ===")
    gap_tot = (oracle - achieved)
    for lo, hi in [(0, 1), (1, 3), (3, 5), (5, 10), (10, 40)]:
        m = (oracle_pos >= lo) & (oracle_pos < hi)
        print(f"  oracle cand at fused rank [{lo},{hi}): {m.sum():4d} rows, "
              f"headroom +{gap_tot[m].sum()/nq:.4f} val")

    # ----- is CE-only better than CE-blend? (does the blend dilute CE?) -----
    print("\n=== does the blend dilute CE? finer CE-weight sweep ===")
    best = (None, 0)
    for wce in np.arange(0.3, 1.01, 0.1):
        rem = 1 - wce
        for wr in np.arange(0, rem + 1e-9, 0.1):
            for wx in np.arange(0, rem - wr + 1e-9, 0.1):
                wu = rem - wr - wx
                Ssum = wce * CEn + wr * nr(R) + wx * nr(X) + wu * nr(U)
                v = P[np.arange(nq), Ssum.argmax(1)].mean()
                if v > best[1]:
                    best = ((round(wce, 1), round(wr, 1), round(wx, 1), round(wu, 1)), v)
    print(f"  best (ce,r,x,u) = {best[0]} -> {best[1]:.4f}")


if __name__ == "__main__":
    main()
