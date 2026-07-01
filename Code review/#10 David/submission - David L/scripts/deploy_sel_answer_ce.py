"""Deploy answer-CE as a ranker2 feature on the DEPLOYED selection pipeline
(merged-pool, test_pred_v7_retrieval) for Eng_Uga/Eng_Ken/Swa_Ken -> test preds.

Faithful to build_v7_testpool.py: LGBMRanker trained on val (train-pool
features) + answer-CE val score, applied to test (merged trainval-pool
features) + answer-CE test score (scored here on the testpool candidates). This
isolates the answer-CE effect with NO pool change vs the deployed ranker.
Eng_Uga keeps its deployed routing (gen on routed rows; aCE-sel elsewhere).

Outputs test_pred_sel_ace.csv (3 subsets) -> for build_v20.py (LB re-confirm).
"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from train_select_ranker2 import build_features

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
CACHE = OUT / "emb_cache"
ADP = OUT / "adapters"
SUBSETS = ["Eng_Uga", "Eng_Ken", "Swa_Ken"]


def nr(M):
    mn = M.min(axis=1, keepdims=True); mx = M.max(axis=1, keepdims=True)
    return (M - mn) / (mx - mn + 1e-9)


def append_ace(F, aCE, nq, C):
    arank = np.argsort(np.argsort(-aCE, axis=1), axis=1).astype(np.float32)
    extra = np.column_stack([aCE.reshape(-1, 1), nr(aCE).reshape(-1, 1), arank.reshape(-1, 1)])
    return np.column_stack([F, extra])


def ce_test_scores(adapter, pairs, nq, C, dev):
    tok = AutoTokenizer.from_pretrained(adapter)
    model = AutoModelForSequenceClassification.from_pretrained(
        adapter, num_labels=1, problem_type="regression").to(dev).eval()
    sc = np.zeros(nq * C, dtype=np.float32)
    with torch.no_grad():
        for b0 in range(0, len(pairs), 256):
            ch = pairs[b0:b0 + 256]
            enc = tok([x[0] for x in ch], [x[1] for x in ch], truncation=True,
                      max_length=384, padding=True, return_tensors="pt").to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**enc).logits.squeeze(-1)
            sc[b0:b0 + len(ch)] = out.float().cpu().numpy()
    del model; torch.cuda.empty_cache()
    return sc.reshape(nq, C)


def main():
    dev = "cuda"
    train = pd.read_csv(DATA / "Train.csv"); val = pd.read_csv(DATA / "Val.csv")
    test = pd.read_csv(DATA / "Test.csv")
    pool = pd.concat([train, val[train.columns]], ignore_index=True)

    parts = []
    for s in SUBSETS:
        # ---- train ranker on val (train-pool features + aCE val) ----
        zv = np.load(CACHE / f"blend_scores_val_{s}.npz")
        trn = train[train.subset == s].reset_index(drop=True)
        vq = val[val.subset == s].reset_index(drop=True)
        Fv, nv, Cv = build_features(s, "val", vq, trn, zv, pool_key="train")
        aCE_v = np.load(CACHE / f"ce_ans_scores_val_{s}.npy")
        Fv = append_ace(Fv, aCE_v, nv, Cv)
        P = np.load(CACHE / f"rank_P_val_{s}.npy")
        order = np.argsort(np.argsort(-P, axis=1), axis=1)
        labels = (np.clip(7 - order, 0, 7) + (P > 0.6).astype(np.int32) * 2).reshape(-1)
        m = lgb.LGBMRanker(objective="lambdarank", n_estimators=400, learning_rate=0.05,
                           num_leaves=63, label_gain=list(range(32)), min_child_samples=30,
                           random_state=0, verbose=-1)
        m.fit(Fv, labels, group=[Cv] * nv)

        # ---- apply to test (merged-pool features + aCE test on testpool cands) ----
        z = dict(np.load(CACHE / f"blend_scores_testpool_{s}.npz"))
        tr = pool[pool.subset == s].reset_index(drop=True)
        tq = test[test.subset == s].reset_index(drop=True)
        Ft, nt, Ct = build_features(s, "test", tq, tr, z, pool_key="trainval")
        tr_ans = tr["output"].astype(str).to_numpy()
        qq = tq["input"].astype(str).tolist()
        acf = CACHE / f"ce_ans_scores_testpool_{s}.npy"
        if acf.exists():
            aCE_t = np.load(acf)
        else:
            apairs = [(qq[i], str(tr_ans[z["topc"][i, a]])) for i in range(nt) for a in range(Ct)]
            print(f"{s}: scoring {nt}x{Ct} testpool candidates with answer-CE ...", flush=True)
            aCE_t = ce_test_scores(ADP / f"ce_ans_{s.lower()}_afroxlmr", apairs, nt, Ct, dev)
            np.save(acf, aCE_t)
        Ft = append_ace(Ft, aCE_t, nt, Ct)

        sel = m.predict(Ft).reshape(nt, Ct).argmax(1)
        preds = [str(tr_ans[z["topc"][i, sel[i]]]) for i in range(nt)]

        if s == "Eng_Uga":  # re-apply deployed routing (gen on routed rows)
            d = np.load(OUT / "router_judge_test_Eng_Uga.npz")["dpred"]
            rj = pd.read_csv(OUT / "test_pred_router_judge_Eng_Uga.csv").set_index("ID")["pred"].astype(str)
            rj = rj.reindex(tq["ID"]).to_numpy()
            preds = [rj[i] if d[i] > 0 else preds[i] for i in range(nt)]

        parts.append(pd.DataFrame({"ID": tq["ID"], "subset": s, "pred": preds}))
        print(f"{s}: done", flush=True)

    df = pd.concat(parts, ignore_index=True)
    assert df.pred.str.strip().ne("").all()
    df.to_csv(OUT / "test_pred_sel_ace.csv", index=False)
    print(f"wrote test_pred_sel_ace.csv: {len(df)} rows")


if __name__ == "__main__":
    main()
