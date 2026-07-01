"""Lug_Uga ranker retry with C=40 candidates (oracle@20 was 0.841 vs blend 0.6045).

Cross-fit LGBMRanker on the C=40 val matrices; compare against the C=20 blend.
If it wins, save val (cross-fitted) + test preds for the v7/v8 ensembles.
NOTE: test preds here use the TRAIN-only pool npz (blend_scores_test40); the
merged-pool variant is regenerated later in the v7 build if needed.
"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from eval_rouge import score_pairs
from train_select_ranker2 import build_features

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
CACHE = OUT / "emb_cache"
S = "Lug_Uga"
BLEND_BASE = 0.6045


def labels_from(P):
    order = np.argsort(np.argsort(-P, axis=1), axis=1)
    return np.clip(7 - order, 0, 7) + (P > 0.6).astype(np.int32) * 2


def main():
    train = pd.read_csv(DATA / "Train.csv")
    val = pd.read_csv(DATA / "Val.csv")
    test = pd.read_csv(DATA / "Test.csv")
    tr = train[train.subset == S].reset_index(drop=True)
    vq = val[val.subset == S].reset_index(drop=True)
    tq = test[test.subset == S].reset_index(drop=True)
    tra = tr["output"].astype(str).to_numpy()
    gold = vq["output"].astype(str).tolist()

    zv = np.load(CACHE / f"blend_scores_val40_{S}.npz")
    zt = np.load(CACHE / f"blend_scores_test40_{S}.npz")
    nq, C = zv["topc"].shape

    pf = CACHE / f"rank_P_val40_{S}.npy"
    if pf.exists():
        P = np.load(pf)
    else:
        refs = [gold[i] for i in range(nq) for _ in range(C)]
        preds = [str(tra[zv["topc"][i, a]]) for i in range(nq) for a in range(C)]
        r1, rl = score_pairs(refs, preds)
        P = (0.5 * (r1 + rl)).reshape(nq, C)
        np.save(pf, P)
    print(f"oracle@40 = {P.max(axis=1).mean():.4f}  top1 = {P[:, 0].mean():.4f}")

    Fv, _, _ = build_features(S, "val", vq, tr, zv)
    Ft, nt, _ = build_features(S, "test", tq, tr, zt)
    labels = labels_from(P)

    def fit(rows_q):
        idx = (rows_q[:, None] * C + np.arange(C)).reshape(-1)
        m = lgb.LGBMRanker(objective="lambdarank", n_estimators=400,
                           learning_rate=0.05, num_leaves=63,
                           label_gain=list(range(32)),
                           min_child_samples=30, random_state=0, verbose=-1)
        m.fit(Fv[idx], labels.reshape(-1)[idx], group=[C] * len(rows_q))
        return m

    rng = np.random.RandomState(0)
    perm = rng.permutation(nq)
    folds = [perm[: nq // 2], perm[nq // 2:]]
    score_cv = np.zeros((nq, C), dtype=np.float32)
    for k in (0, 1):
        m = fit(folds[1 - k])
        te = folds[k]
        te_idx = (te[:, None] * C + np.arange(C)).reshape(-1)
        score_cv[te] = m.predict(Fv[te_idx]).reshape(len(te), C)
    sel = score_cv.argmax(axis=1)
    cv = P[np.arange(nq), sel].mean()
    print(f"ranker40(cv) = {cv:.4f}  vs blend {BLEND_BASE:.4f}  delta {cv-BLEND_BASE:+.4f}")

    if cv > BLEND_BASE + 0.002:
        mf = fit(np.arange(nq))
        tsel = mf.predict(Ft).reshape(nt, C).argmax(axis=1)
        vp = [str(tra[zv["topc"][i, sel[i]]]) for i in range(nq)]
        tp = [str(tra[zt["topc"][i, tsel[i]]]) for i in range(nt)]
        pd.DataFrame({"ID": vq["ID"], "subset": S, "pred": vp}).to_csv(
            OUT / "val_pred_lug40_ranker.csv", index=False)
        pd.DataFrame({"ID": tq["ID"], "subset": S, "pred": tp}).to_csv(
            OUT / "test_pred_lug40_ranker.csv", index=False)
        print("Saved lug40 ranker val/test preds")
    else:
        print("No win; keep blend for Lug_Uga")


if __name__ == "__main__":
    main()
