"""Does the answer-CE add value AS A RANKER2 FEATURE? (val cross-fit)

For Swa_Ken / Eng_Ken / Eng_Uga (deployed via ranker2), append the answer-CE
per-candidate score (raw + row-norm + within-row rank) to ranker2's feature
matrix and re-run the same 2-fold cross-fit-by-query LambdaRank. Compare the
cross-fitted selection proxy WITH vs WITHOUT the answer-CE feature.

Honest test: cross-fit by query, identical folds/seed for both arms. Deploy
only if the WITH-aCE arm beats WITHOUT by a stable margin.
"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from train_select_ranker2 import build_features, BLEND_VAL
from eval_rouge import score_pairs  # noqa (parity with ranker2 imports)

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
CACHE = DATA / "solution" / "outputs" / "emb_cache"
SUBSETS = ["Swa_Ken", "Eng_Ken", "Eng_Uga"]


def rownorm_flat(M):
    mn = M.min(axis=1, keepdims=True); mx = M.max(axis=1, keepdims=True)
    return ((M - mn) / (mx - mn + 1e-9)).reshape(-1)


def main():
    train = pd.read_csv(DATA / "Train.csv")
    val = pd.read_csv(DATA / "Val.csv")
    rng = np.random.RandomState(0)

    print(f"{'subset':9s} {'ranker2':>8s} {'+aCE(cv)':>9s} {'delta':>8s} {'oracle':>8s}")
    for s in SUBSETS:
        af = CACHE / f"ce_ans_scores_val_{s}.npy"
        if not af.exists():
            print(f"{s:9s}  (no answer-CE val scores yet)"); continue
        zv = dict(np.load(CACHE / f"blend_scores_val_{s}.npz"))
        tr = train[train.subset == s].reset_index(drop=True)
        vq = val[val.subset == s].reset_index(drop=True)
        Fbase, _, _ = build_features(s, "val", vq, tr, zv)
        P = np.load(CACHE / f"rank_P_val_{s}.npy")
        nq, C = P.shape

        aCE = np.load(af)                                  # (nq, C)
        arank = np.argsort(np.argsort(-aCE, axis=1), axis=1).astype(np.float32)
        Fextra = np.column_stack([aCE.reshape(-1, 1), rownorm_flat(aCE).reshape(-1, 1),
                                  arank.reshape(-1, 1)])
        Fplus = np.column_stack([Fbase, Fextra])

        labels = np.zeros((nq, C), dtype=np.int32)
        order = np.argsort(np.argsort(-P, axis=1), axis=1)
        labels = (np.clip(7 - order, 0, 7) + (P > 0.6).astype(np.int32) * 2).reshape(-1)

        perm = rng.permutation(nq)
        folds = [perm[: nq // 2], perm[nq // 2:]]

        def cross_fit(F):
            sc = np.zeros((nq, C), dtype=np.float32)
            for k in (0, 1):
                trq = folds[1 - k]; teq = folds[k]
                tri = (trq[:, None] * C + np.arange(C)).reshape(-1)
                m = lgb.LGBMRanker(objective="lambdarank", n_estimators=400, learning_rate=0.05,
                                   num_leaves=63, label_gain=list(range(32)), min_child_samples=30,
                                   random_state=0, verbose=-1)
                m.fit(F[tri], labels[tri], group=[C] * len(trq))
                tei = (teq[:, None] * C + np.arange(C)).reshape(-1)
                sc[teq] = m.predict(F[tei]).reshape(len(teq), C)
            sel = sc.argmax(1)
            return P[np.arange(nq), sel].mean()

        base_cv = cross_fit(Fbase)
        plus_cv = cross_fit(Fplus)
        print(f"{s:9s} {base_cv:8.4f} {plus_cv:9.4f} {plus_cv-base_cv:+8.4f} {P.max(1).mean():8.4f}"
              f"   (deployed {BLEND_VAL.get(s,0):.4f})")


if __name__ == "__main__":
    main()
