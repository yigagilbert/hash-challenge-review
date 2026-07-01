"""Better selector over the cross-base 48-sample pool (gen subsets, val).

v17 selects the pooled sample by self-consensus (mbr_self). The pooled oracle
is far higher (0.41/0.51/0.79 vs achieved 0.347/0.422/0.706), so this asks
whether a better selector closes any of that gap. Two parts:

  (1) Selector tuning (no training): consensus (mbr_self), consensus+retrieval
      (mbr_5050-style), length-calibrated pick.
  (2) Trained LambdaRank reranker over per-sample features (the ranking
      objective that beat pointwise regression for candidate selection).

All features are test-computable (no gold). 2-fold cross-fit by query. Label
is the per-sample ROUGE proxy. Reports per subset vs the consensus baseline;
deploy only if a method beats consensus by > 0.002.

Usage:
  MKL_THREADING_LAYER=GNU python exp_pool_rerank.py
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from eval_rouge import score_pairs

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
CACHE = OUT / "emb_cache"
WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
SUBSETS = ["Aka_Gha", "Eng_Gha", "Eng_Eth"]


def toks(t):
    return Counter(WORD_RE.findall(str(t).lower()))


def uf1c(c1, n1, c2, n2):
    if not n1 or not n2:
        return 0.0
    inter = sum((c1 & c2).values())
    if not inter:
        return 0.0
    p, r = inter / n2, inter / n1
    return 2 * p * r / (p + r)


def norm(v):
    v = np.asarray(v, dtype=np.float64)
    rng = v.max() - v.min()
    return (v - v.min()) / (rng + 1e-9)


def main():
    val = pd.read_csv(DATA / "Val.csv")
    train = pd.read_csv(DATA / "Train.csv")
    q25 = pd.read_csv(OUT / "mbr_samples_14b_val_n32.csv")
    q3 = pd.read_csv(OUT / "mbr_samples_qwen3_14b_val_n16.csv")
    q25["text"] = q25["text"].astype(str); q3["text"] = q3["text"].astype(str)
    rng = np.random.RandomState(0)

    rep = []
    for s in SUBSETS:
        vq = val[val.subset == s].reset_index(drop=True)
        gold_by_id = dict(zip(vq.ID, vq.output.astype(str)))
        # retrieved top-3 answers per val row from the blend npz (train pool)
        z = dict(np.load(CACHE / f"blend_scores_val_{s}.npz"))
        tr_ans = train[train.subset == s].reset_index(drop=True)["output"].astype(str).to_numpy()
        retr_by_id = {vq.ID[i]: [str(tr_ans[j]) for j in z["topc"][i, :3]] for i in range(len(vq))}

        g25 = {sid: g.text.tolist() for sid, g in q25[q25.subset == s].groupby("ID")}
        g3 = {sid: g.text.tolist() for sid, g in q3[q3.subset == s].groupby("ID")}
        ids = [i for i in vq.ID if i in g25 and i in g3]

        # per-question pooled samples + base flags + within-base index
        feats, labels, groups, sel_idx = [], [], [], []
        base_consensus, base_mbr5050, base_lenpick, oracle = [], [], [], []
        for sid in ids:
            pool = g25[sid] + g3[sid]
            base = [0] * len(g25[sid]) + [1] * len(g3[sid])
            within = list(range(len(g25[sid]))) + list(range(len(g3[sid])))
            cs = [toks(x) for x in pool]
            ns = [sum(c.values()) for c in cs]
            k = len(pool)
            # self-consensus
            cons = np.array([np.mean([uf1c(cs[i], ns[i], cs[j], ns[j]) for j in range(k) if j != i])
                             for i in range(k)])
            # retrieval agreement
            rcs = [(c := toks(a), sum(c.values())) for a in retr_by_id[sid]]
            r_top1 = np.array([uf1c(cs[i], ns[i], rcs[0][0], rcs[0][1]) for i in range(k)])
            r_mean3 = np.array([np.mean([uf1c(cs[i], ns[i], rc, rn) for rc, rn in rcs]) for i in range(k)])
            lens = np.array([float(n) for n in ns])
            budget = np.mean([rn for _, rn in rcs]) or 1.0
            distinct = np.array([len(cs[i]) / (ns[i] + 1e-9) for i in range(k)])
            # labels: per-sample ROUGE proxy
            r1, rl = score_pairs([gold_by_id[sid]] * k, pool)
            P = 0.5 * (r1 + rl)

            consrank = np.argsort(np.argsort(-cons))
            for i in range(k):
                feats.append([cons[i], r_top1[i], r_mean3[i], lens[i],
                              np.log((lens[i] + 1) / budget), base[i], within[i],
                              distinct[i], float(consrank[i]),
                              norm(cons)[i] * 0.5 + norm(r_mean3)[i] * 0.5])
            labels.extend(P.tolist())
            groups.append(k)
            sel_idx.append(len(labels) - k)  # start offset of this group

            base_consensus.append(P[int(cons.argmax())])
            mbr5050 = 0.5 * norm(cons) + 0.5 * norm(r_mean3)
            base_mbr5050.append(P[int(mbr5050.argmax())])
            base_lenpick.append(P[int(np.argmin(np.abs(lens - budget)))])
            oracle.append(float(P.max()))

        F = np.asarray(feats, dtype=np.float32)
        y = np.asarray(labels, dtype=np.float32)
        nq = len(ids)
        # cross-fit ranker by query
        perm = rng.permutation(nq)
        folds = [perm[: nq // 2], perm[nq // 2:]]
        offs = np.array(sel_idx)
        gsz = np.array(groups)

        def rows_of(qset):
            r = []
            for qi in qset:
                r.extend(range(offs[qi], offs[qi] + gsz[qi]))
            return np.array(r)

        ranker_pick = np.zeros(nq)
        for kf in (0, 1):
            tr_q, te_q = folds[1 - kf], folds[kf]
            m = lgb.LGBMRanker(objective="lambdarank", n_estimators=400, learning_rate=0.05,
                               num_leaves=31, min_child_samples=30, label_gain=list(range(64)),
                               random_state=0, verbose=-1)
            # graded labels: rank within group
            tr_rows = rows_of(tr_q)
            grades = []
            for qi in tr_q:
                P = y[offs[qi]:offs[qi] + gsz[qi]]
                rkP = np.argsort(np.argsort(-P))
                grades.extend(np.clip(15 - rkP, 0, 15).tolist())
            m.fit(F[tr_rows], np.array(grades), group=[gsz[qi] for qi in tr_q])
            for qi in te_q:
                seg = slice(offs[qi], offs[qi] + gsz[qi])
                pred = m.predict(F[seg])
                ranker_pick[qi] = y[offs[qi] + int(pred.argmax())]

        cons_mean = float(np.mean(base_consensus))
        row = {"subset": s, "n": nq, "consensus": cons_mean,
               "mbr5050": float(np.mean(base_mbr5050)) - cons_mean,
               "lenpick": float(np.mean(base_lenpick)) - cons_mean,
               "ranker_cv": float(np.mean(ranker_pick)) - cons_mean,
               "oracle": float(np.mean(oracle))}
        rep.append(row)
        print(f"{s:8s} n={nq:4d} consensus={cons_mean:.4f} "
              f"mbr5050={row['mbr5050']:+.4f} lenpick={row['lenpick']:+.4f} "
              f"ranker={row['ranker_cv']:+.4f} oracle={row['oracle']:.4f}", flush=True)

    df = pd.DataFrame(rep)
    df.to_csv(OUT / "exp_pool_rerank.csv", index=False)
    print("\n(deltas vs consensus baseline; deploy if > +0.002)\n",
          df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
