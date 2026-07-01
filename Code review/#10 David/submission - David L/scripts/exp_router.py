"""Per-question router between two systems (selection vs generation) per subset.

Features (computable without gold):
  - candidate score stats from the blend npz: top-1 values of R/X/U/A,
    margins (top1 - top2), mean of top-3 R
  - gen answer: word count, ratio vs few-shot budget (mean top-3 cand answer
    len), unigram-F1 agreement gen<->cand answers (top1 and mean top3),
    gen<->question overlap
  - selected answer: word count, its unigram-F1 vs gen
  - question word count
Label: P_gen - P_sel per question (regression). Decision: route to gen when
predicted delta > 0. 2-fold cross-fit by query for an honest val estimate.
Deploy per subset only if cross-fitted routed score beats the better single
system by > 0.002.

Outputs: exp_router_report.csv + routed test picks per deployed subset in
test_pred_router_<subset>.csv (requires test-side preds for both systems).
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


# subset -> (gen val preds csv+col, sel val preds csv, val npz, test npz,
#            gen test preds, sel test preds)
CONF = {
    "Aka_Gha": dict(genv=("exp_qlora_v5_fullval_preds.csv", "gen"),
                    selv="val_pred_blend_v4.csv",
                    gent="test_pred_qlora_final_test.csv",
                    selt="test_pred_blend_v4.csv", pool20="test"),
    "Eng_Gha": dict(genv=("exp_qlora_v5_fullval_preds.csv", "gen"),
                    selv="val_pred_ranker2_v5.csv",
                    gent="test_pred_qlora_final_test.csv",
                    selt="test_pred_ranker2_v5.csv", pool20="test"),
    "Eng_Eth": dict(genv=("exp_qlora_v5_fullval_preds.csv", "gen"),
                    selv="val_pred_ranker2_v5.csv",
                    gent="test_pred_qlora_final_test.csv",
                    selt="test_pred_ranker2_v5.csv", pool20="test"),
    "Amh_Eth": dict(genv=("exp_qlora_v5_fullval_preds.csv", "gen"),
                    selv="val_pred_blend_v4.csv",
                    gent="test_pred_qlora_final_amh_test.csv",
                    selt="test_pred_v7_retrieval.csv", pool20="testpool"),
    "Eng_Uga": dict(genv=("exp_qlora2_fullval_preds.csv", "gen"),
                    selv="val_pred_ranker2_v5.csv",
                    gent="test_pred_qlora2_test.csv",
                    selt="test_pred_v7_retrieval.csv", pool20="testpool"),
    "Eng_Ken": dict(genv=("exp_qlora2_fullval_preds.csv", "gen"),
                    selv="val_pred_ranker2_v5.csv",
                    gent="test_pred_qlora2_test.csv",
                    selt="test_pred_v7_retrieval.csv", pool20="testpool"),
    "Swa_Ken": dict(genv=("exp_qlora2_fullval_preds.csv", "gen"),
                    selv="val_pred_ranker2_v5.csv",
                    gent="test_pred_qlora2_test.csv",
                    selt="test_pred_v7_retrieval.csv", pool20="testpool"),
    "Lug_Uga": dict(genv=("exp_qlora2_fullval_preds.csv", "gen"),
                    selv="val_pred_blend_v4.csv",
                    gent="test_pred_qlora2_test.csv",
                    selt="test_pred_v7_retrieval.csv", pool20="testpool"),
}


def features(z, pool_ans, queries_input, gen_preds, sel_preds):
    """z: npz dict; pool_ans: pool answers array aligned with z topc indices."""
    topc, R, X, U, A = z["topc"], z["R"], z["X"], z["U"], z["A"]
    nq, C = topc.shape
    rows = []
    for i in range(nq):
        cand_ans = [str(pool_ans[j]) for j in topc[i, :3]]
        cl = [wc(a) for a in cand_ans]
        budget = float(np.mean(cl)) if cl else 1.0
        gtok = toks(gen_preds[i])
        stok = toks(sel_preds[i])
        ctoks = [toks(a) for a in cand_ans]
        agree1 = uf1(gtok, ctoks[0])
        agree3 = float(np.mean([uf1(gtok, c) for c in ctoks]))
        glen = wc(gen_preds[i])
        rows.append([
            R[i, 0], X[i, 0], U[i, 0], A[i, 0],
            R[i, 0] - R[i, 1], X[i, 0] - X[i, 1], U[i, 0] - U[i, 1], A[i, 0] - A[i, 1],
            float(R[i, :3].mean()),
            glen, glen / max(budget, 1.0),
            agree1, agree3,
            uf1(gtok, toks(queries_input[i])),
            wc(sel_preds[i]), uf1(gtok, stok),
            wc(queries_input[i]),
        ])
    return np.asarray(rows, dtype=np.float32)


def main():
    train = pd.read_csv(DATA / "Train.csv")
    val = pd.read_csv(DATA / "Val.csv")
    test = pd.read_csv(DATA / "Test.csv")
    pool = pd.concat([train, val[train.columns]], ignore_index=True)
    rng = np.random.RandomState(0)

    report = []
    for s, cf in CONF.items():
        vq = val[val.subset == s].reset_index(drop=True)
        gold = vq["output"].astype(str).tolist()
        ids = vq["ID"]

        gv = pd.read_csv(OUT / cf["genv"][0]).set_index("ID")[cf["genv"][1]].reindex(ids).astype(str).tolist()
        sv = pd.read_csv(OUT / cf["selv"]).set_index("ID")["pred"].reindex(ids).astype(str).tolist()
        g_r1, g_rl = score_pairs(gold, gv)
        s_r1, s_rl = score_pairs(gold, sv)
        Pg, Ps = 0.5 * (g_r1 + g_rl), 0.5 * (s_r1 + s_rl)
        delta = Pg - Ps

        zv = dict(np.load(CACHE / f"blend_scores_val_{s}.npz"))
        trn = train[train.subset == s].reset_index(drop=True)
        Fv = features(zv, trn["output"].astype(str).to_numpy(),
                      vq["input"].astype(str).tolist(), gv, sv)

        nq = len(vq)
        perm = rng.permutation(nq)
        folds = [perm[: nq // 2], perm[nq // 2:]]
        pred_delta = np.zeros(nq, dtype=np.float32)
        for k in (0, 1):
            m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05,
                                  num_leaves=31, min_child_samples=30,
                                  random_state=0, verbose=-1)
            m.fit(Fv[folds[1 - k]], delta[folds[1 - k]])
            pred_delta[folds[k]] = m.predict(Fv[folds[k]])
        routed = np.where(pred_delta > 0, Pg, Ps).mean()
        single = max(Pg.mean(), Ps.mean())
        oracle = np.maximum(Pg, Ps).mean()
        deploy = routed > single + 0.002
        report.append({"subset": s, "gen": Pg.mean(), "sel": Ps.mean(),
                       "routed_cv": routed, "single": single,
                       "gain": routed - single, "oracle": oracle, "deploy": deploy})
        print(f"{s:8s} gen={Pg.mean():.4f} sel={Ps.mean():.4f} routed={routed:.4f} "
              f"gain={routed-single:+.4f} oracle={oracle:.4f} deploy={deploy}", flush=True)

        if not deploy:
            continue
        # full-val model -> route test
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                              min_child_samples=30, random_state=0, verbose=-1)
        m.fit(Fv, delta)
        tq = test[test.subset == s].reset_index(drop=True)
        tids = tq["ID"]
        gt = pd.read_csv(OUT / cf["gent"]).set_index("ID")["pred"].reindex(tids).astype(str).tolist()
        st = pd.read_csv(OUT / cf["selt"]).set_index("ID")["pred"].reindex(tids).astype(str).tolist()
        zt = dict(np.load(CACHE / f"blend_scores_{cf['pool20']}_{s}.npz"))
        pool_s = pool[pool.subset == s].reset_index(drop=True)
        Ft = features(zt, pool_s["output"].astype(str).to_numpy(),
                      tq["input"].astype(str).tolist(), gt, st)
        d = m.predict(Ft)
        picks = [gt[i] if d[i] > 0 else st[i] for i in range(len(tq))]
        pd.DataFrame({"ID": tids, "subset": s, "pred": picks}).to_csv(
            OUT / f"test_pred_router_{s}.csv", index=False)
        print(f"  routed test preds saved ({np.mean(d > 0):.2f} -> gen)", flush=True)

    rep = pd.DataFrame(report)
    rep.to_csv(OUT / "exp_router_report.csv", index=False)
    print("\n", rep.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
