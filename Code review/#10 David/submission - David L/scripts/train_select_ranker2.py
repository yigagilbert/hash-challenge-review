"""Candidate-selection ranker v2: LightGBM LambdaRank + richer features.

vs v1 (which lost to the linear blend): ranking objective instead of pointwise
regression, plus features the linear blend cannot express:
  - per-retriever cosines (e5, bge, tfidf) separately, raw + row-normalised
  - the v4 linear-blend score itself (so the model starts from the blend)
  - query<->candidate-question unigram F1, exact-question-match flag
  - candidate answer duplicate-frequency in train
  - hash-family match flag (query ID hash == candidate train ID hash)
  - candidate answer length, log ratio vs subset median, query length
  - X / U / A scores and per-row ranks (from blend npz)

Eval: 2-fold cross-fit by query on val. Picks per subset the better of
{blend, ranker2} based on cross-fitted score, and emits val/test preds for
the winning strategy per subset.

Outputs: val_pred_ranker2_v5.csv, test_pred_ranker2_v5.csv (only winning
subsets included), exp_ranker2.csv report.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from eval_rouge import score_pairs

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
CACHE = OUT / "emb_cache"
WORD_RE = re.compile(r"\w+", flags=re.UNICODE)

CFG = json.loads((DATA / "solution" / "scripts" / "blend_config_v4.json").read_text())

BLEND_VAL = {
    "Eng_Uga": 0.7697, "Eng_Ken": 0.8089, "Swa_Ken": 0.7761, "Lug_Uga": 0.6045,
    "Eng_Eth": 0.6473, "Aka_Gha": 0.2867, "Amh_Eth": 0.2003, "Eng_Gha": 0.2869,
}


def wc(t):
    return len(WORD_RE.findall(str(t)))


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


def hash_of(ids):
    return [str(x).rsplit("_", 1)[-1] for x in ids]


def norm_rows(M):
    mn = M.min(axis=1, keepdims=True)
    mx = M.max(axis=1, keepdims=True)
    return (M - mn) / (mx - mn + 1e-9)


def build_features(s, split_key, queries, tr, z, pool_key="train"):
    """Return (F, nq, C). queries: df with ID,input. tr: retrieval-pool slice df."""
    topc = z["topc"]
    nq, C = topc.shape
    trq = tr["input"].astype(str).to_numpy()
    tra = tr["output"].astype(str).to_numpy()
    qq = queries["input"].astype(str).tolist()

    # per-retriever cosines on cached embeddings
    e5_t = np.load(CACHE / f"multilingual-e5-large_{pool_key}_p_{s}.npy")
    e5_q = np.load(CACHE / f"multilingual-e5-large_{split_key}_q_{s}.npy")
    bge_t = np.load(CACHE / f"bge-m3_{pool_key}_p_{s}.npy")
    bge_q = np.load(CACHE / f"bge-m3_{split_key}_q_{s}.npy")
    s_e5 = e5_q @ e5_t.T
    s_bge = bge_q @ bge_t.T
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
    Xt = vec.fit_transform(trq)
    s_tf = linear_kernel(vec.transform(qq), Xt)

    take = lambda M: np.take_along_axis(M, topc, axis=1).astype(np.float32)
    E5, BG, TF = take(s_e5), take(s_bge), take(s_tf)

    R, X, U, A = z["R"], z["X"], z["U"], z["A"]
    w = CFG[s]["w"]
    BLEND = (w[0] * R + w[1] * X + w[2] * U + w[3] * A).astype(np.float32)

    ans_len_all = np.array([wc(a) for a in tra])
    med_len = float(np.median(ans_len_all))
    dupcnt_map = pd.Series(tra).value_counts()
    dupcnt_all = np.array([dupcnt_map[a] for a in tra], dtype=np.float32)
    qhash = hash_of(queries["ID"])
    thash = np.array(hash_of(tr["ID"]))

    qtoks = [toks(q) for q in qq]
    ttoks_cache = {}
    QF1 = np.zeros((nq, C), dtype=np.float32)
    EXACT = np.zeros((nq, C), dtype=np.float32)
    HASH = np.zeros((nq, C), dtype=np.float32)
    for i in range(nq):
        for a in range(C):
            j = topc[i, a]
            if j not in ttoks_cache:
                ttoks_cache[j] = toks(trq[j])
            QF1[i, a] = uf1(qtoks[i], ttoks_cache[j])
            EXACT[i, a] = float(qq[i].strip() == trq[j].strip())
            HASH[i, a] = float(qhash[i] == thash[j])

    clen = ans_len_all[topc].astype(np.float32)
    dupc = dupcnt_all[topc]
    qlen = np.repeat(np.array([wc(q) for q in qq], dtype=np.float32), C).reshape(nq, C)
    pos = np.tile(np.arange(C, dtype=np.float32), nq).reshape(nq, C)

    mats = [BLEND, R, X, U, A, E5, BG, TF, norm_rows(E5), norm_rows(BG), norm_rows(TF),
            QF1, EXACT, HASH, clen, np.log((clen + 1) / med_len), dupc, qlen, pos]
    for M in (BLEND, X, U, A, QF1):
        rk = np.argsort(np.argsort(-M, axis=1), axis=1).astype(np.float32)
        mats.append(rk)
    F = np.column_stack([M.reshape(-1) for M in mats])
    return F, nq, C


def main():
    train = pd.read_csv(DATA / "Train.csv")
    val = pd.read_csv(DATA / "Val.csv")
    test = pd.read_csv(DATA / "Test.csv")
    rng = np.random.RandomState(0)

    val_parts, test_parts, rows = [], [], []
    for s in CFG:
        zv = np.load(CACHE / f"blend_scores_val_{s}.npz")
        zt = np.load(CACHE / f"blend_scores_test_{s}.npz")
        tr = train[train.subset == s].reset_index(drop=True)
        vq = val[val.subset == s].reset_index(drop=True)
        tq = test[test.subset == s].reset_index(drop=True)
        tra = tr["output"].astype(str).to_numpy()
        gold = vq["output"].astype(str).tolist()

        Fv, nq, C = build_features(s, "val", vq, tr, zv)
        Ft, nt, _ = build_features(s, "test", tq, tr, zt)
        P = np.load(CACHE / f"rank_P_val_{s}.npy")
        # graded relevance for lambdarank: per-query rank of P (top candidate
        # gets highest gain), plus absolute-quality bonus
        labels = np.zeros((nq, C), dtype=np.int32)
        order = np.argsort(np.argsort(-P, axis=1), axis=1)
        labels = np.clip(7 - order, 0, 7) + (P > 0.6).astype(np.int32) * 2

        def fit(rows_q):
            idx = (rows_q[:, None] * C + np.arange(C)).reshape(-1)
            m = lgb.LGBMRanker(objective="lambdarank", n_estimators=400,
                               learning_rate=0.05, num_leaves=63,
                               label_gain=list(range(32)),
                               min_child_samples=30, random_state=0, verbose=-1)
            m.fit(Fv[idx], labels.reshape(-1)[idx],
                  group=[C] * len(rows_q))
            return m

        perm = rng.permutation(nq)
        folds = [perm[: nq // 2], perm[nq // 2:]]
        score_cv = np.zeros((nq, C), dtype=np.float32)
        for k in (0, 1):
            m = fit(folds[1 - k])
            te = folds[k]
            te_idx = (te[:, None] * C + np.arange(C)).reshape(-1)
            score_cv[te] = m.predict(Fv[te_idx]).reshape(len(te), C)
        sel = score_cv.argmax(axis=1)
        r2_val = P[np.arange(nq), sel].mean()

        use_ranker = r2_val > BLEND_VAL[s] + 0.002
        rows.append({"subset": s, "blend": BLEND_VAL[s], "ranker2_cv": r2_val,
                     "delta": r2_val - BLEND_VAL[s], "use_ranker": use_ranker,
                     "oracle": P.max(axis=1).mean()})
        print(f"{s:8s} blend={BLEND_VAL[s]:.4f} ranker2(cv)={r2_val:.4f} "
              f"delta={r2_val-BLEND_VAL[s]:+.4f} use={use_ranker}", flush=True)

        if use_ranker:
            mf = fit(np.arange(nq))
            tsel = mf.predict(Ft).reshape(nt, C).argmax(axis=1)
            vp = [str(tra[zv["topc"][i, sel[i]]]) for i in range(nq)]
            tp = [str(tra[zt["topc"][i, tsel[i]]]) for i in range(nt)]
            val_parts.append(pd.DataFrame({"ID": vq["ID"], "subset": s, "pred": vp}))
            test_parts.append(pd.DataFrame({"ID": tq["ID"], "subset": s, "pred": tp}))

    rep = pd.DataFrame(rows)
    rep.to_csv(OUT / "exp_ranker2.csv", index=False)
    print("\n", rep.round(4).to_string(index=False))
    if val_parts:
        pd.concat(val_parts).to_csv(OUT / "val_pred_ranker2_v5.csv", index=False)
        pd.concat(test_parts).to_csv(OUT / "test_pred_ranker2_v5.csv", index=False)
        print("Saved ranker2 val/test preds")
    else:
        print("Ranker2 won no subsets; no preds saved")


if __name__ == "__main__":
    main()
