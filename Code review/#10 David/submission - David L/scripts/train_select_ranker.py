"""Trained candidate-selection ranker (GBM) over the blend score matrices.

Per subset:
  features per (query, candidate):
    - R, X, U, A normalised scores (+ per-row rank of each, + gap to row max)
    - original retrieval rank position
    - candidate answer word count, log ratio vs subset train-answer median
    - query word count
  target: per-candidate ROUGE proxy (0.5*(R1+RL) vs gold) on val
  model: sklearn HistGradientBoostingRegressor (open-source, not AutoML)

Evaluation: 2-fold cross-fit BY QUERY on val (honest selection estimate).
Test: model trained on full val, applied to blend_scores_test npz.

Outputs:
  outputs/val_pred_ranker_v5.csv  (cross-fitted picks -> unbiased)
  outputs/test_pred_ranker_v5.csv
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from eval_rouge import score_pairs

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
CACHE = OUT / "emb_cache"
WORD_RE = re.compile(r"\w+", flags=re.UNICODE)

SUBSETS = ["Eng_Uga", "Eng_Ken", "Swa_Ken", "Lug_Uga", "Eng_Eth", "Aka_Gha", "Amh_Eth", "Eng_Gha"]

BLEND_VAL = {  # full-val blend numbers from exp_blend_select (baseline to beat)
    "Eng_Uga": 0.7697, "Eng_Ken": 0.8089, "Swa_Ken": 0.7761, "Lug_Uga": 0.6045,
    "Eng_Eth": 0.6473, "Aka_Gha": 0.2867, "Amh_Eth": 0.2003, "Eng_Gha": 0.2869,
}


def wc(t):
    return len(WORD_RE.findall(str(t)))


def feats(z, tr_ans_len, med_len, q_len):
    """Build (nq*C, F) feature matrix from npz dict-like z."""
    topc, R, X, U, A = z["topc"], z["R"], z["X"], z["U"], z["A"]
    nq, C = topc.shape
    mats = [R, X, U, A]
    cols = []
    for M in mats:
        cols.append(M.reshape(-1))
        # per-row rank (0 = best)
        rk = np.argsort(np.argsort(-M, axis=1), axis=1)
        cols.append(rk.reshape(-1).astype(np.float32))
        cols.append((M - M.max(axis=1, keepdims=True)).reshape(-1))
    pos = np.tile(np.arange(C, dtype=np.float32), nq)
    cols.append(pos)
    clen = tr_ans_len[topc.reshape(-1)].astype(np.float32)
    cols.append(clen)
    cols.append(np.log((clen + 1) / med_len))
    cols.append(np.repeat(q_len.astype(np.float32), C))
    return np.column_stack(cols), nq, C


def p_matrix(s, topc, tr_ans, gold):
    f = CACHE / f"rank_P_val_{s}.npy"
    if f.exists():
        return np.load(f)
    nq, C = topc.shape
    refs = [gold[i] for i in range(nq) for _ in range(C)]
    preds = [str(tr_ans[topc[i, a]]) for i in range(nq) for a in range(C)]
    r1, rl = score_pairs(refs, preds)
    P = (0.5 * (r1 + rl)).reshape(nq, C)
    np.save(f, P)
    return P


def main():
    train = pd.read_csv(DATA / "Train.csv")
    val = pd.read_csv(DATA / "Val.csv")
    test = pd.read_csv(DATA / "Test.csv")
    rng = np.random.RandomState(0)

    val_parts, test_parts, report = [], [], []
    for s in SUBSETS:
        zv = np.load(CACHE / f"blend_scores_val_{s}.npz")
        zt = np.load(CACHE / f"blend_scores_test_{s}.npz")
        tr = train[train.subset == s].reset_index(drop=True)
        vq = val[val.subset == s].reset_index(drop=True)
        tq = test[test.subset == s].reset_index(drop=True)
        tr_ans = tr["output"].astype(str).to_numpy()
        tr_ans_len = np.array([wc(a) for a in tr_ans])
        med_len = float(np.median(tr_ans_len))
        gold = vq["output"].astype(str).tolist()

        Fv, nq, C = feats(zv, tr_ans_len, med_len,
                          np.array([wc(q) for q in vq["input"]]))
        Ft, nt, _ = feats(zt, tr_ans_len, med_len,
                          np.array([wc(q) for q in tq["input"]]))
        P = p_matrix(s, zv["topc"], tr_ans, gold)
        y = P.reshape(-1)

        # 2-fold cross-fit by query
        perm = rng.permutation(nq)
        folds = [perm[: nq // 2], perm[nq // 2:]]
        pred_scores = np.zeros((nq, C), dtype=np.float32)
        for k in (0, 1):
            tr_q, te_q = folds[1 - k], folds[k]
            row_idx = (tr_q[:, None] * C + np.arange(C)).reshape(-1)
            m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08,
                                              random_state=0)
            m.fit(Fv[row_idx], y[row_idx])
            te_idx = (te_q[:, None] * C + np.arange(C)).reshape(-1)
            pred_scores[te_q] = m.predict(Fv[te_idx]).reshape(len(te_q), C)
        sel = pred_scores.argmax(axis=1)
        ranker_val = P[np.arange(nq), sel].mean()

        # full-val model for test
        mf = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08,
                                           random_state=0)
        mf.fit(Fv, y)
        tsel = mf.predict(Ft).reshape(nt, C).argmax(axis=1)

        vp = [str(tr_ans[zv["topc"][i, sel[i]]]) for i in range(nq)]
        tp = [str(tr_ans[zt["topc"][i, tsel[i]]]) for i in range(nt)]
        val_parts.append(pd.DataFrame({"ID": vq["ID"], "subset": s, "pred": vp}))
        test_parts.append(pd.DataFrame({"ID": tq["ID"], "subset": s, "pred": tp}))
        oracle = P.max(axis=1).mean()
        report.append((s, BLEND_VAL[s], ranker_val, oracle))
        print(f"{s:8s} blend={BLEND_VAL[s]:.4f}  ranker(cv)={ranker_val:.4f}  "
              f"delta={ranker_val-BLEND_VAL[s]:+.4f}  oracle={oracle:.4f}", flush=True)

    pd.concat(val_parts).to_csv(OUT / "val_pred_ranker_v5.csv", index=False)
    pd.concat(test_parts).to_csv(OUT / "test_pred_ranker_v5.csv", index=False)
    print("\nSaved val/test ranker preds (tag ranker_v5)")


if __name__ == "__main__":
    main()
