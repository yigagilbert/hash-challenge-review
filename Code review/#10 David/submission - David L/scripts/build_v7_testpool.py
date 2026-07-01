"""v7 retrieval-side test predictions using the merged Train+Val pool.

Standard final-submission practice: val is labeled, so test candidates are
retrieved from Train+Val (35k answers) instead of Train alone. Models stay as
selected on val with the train-only pool (winner map from v6):

  ranker2  : Eng_Uga, Eng_Ken, Swa_Ken  (LGBMRanker trained on val labels with
             train-pool features, applied to merged-pool test features)
  blend_v4 : Amh_Eth, Lug_Uga           (linear blend weights on merged scores)

Gen subsets (Aka_Gha, Eng_Gha, Eng_Eth) are handled separately by
exp_rag_strongmodel.py --pool trainval --lora <adapter>.

Output: outputs/test_pred_v7_retrieval.csv  (ID, subset, pred)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from exp_blend_select import single_source_candidates, mbr_utility
from exp_mbr_select import cached_emb, norm_rows
from train_select_ranker2 import build_features

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
CACHE = OUT / "emb_cache"

CFG = json.loads((DATA / "solution" / "scripts" / "blend_config_v4.json").read_text())
RANKER_SUBSETS = ["Eng_Uga", "Eng_Ken", "Swa_Ken"]
BLEND_SUBSETS = ["Amh_Eth", "Lug_Uga"]


def merged_scores(pool, test, s, cfg, dev, ce):
    tq = test[test.subset == s].reset_index(drop=True)
    tr, topc, fscore = single_source_candidates(
        pool, tq, s, "test", 20, dev, cfg["source"], pool_key="trainval")
    tr_ans = tr["output"].astype(str).to_numpy()
    trq = tr["input"].astype(str).to_numpy()
    qq = tq["input"].astype(str).tolist()
    nq, C = topc.shape
    pairs = [(qq[i], str(trq[j])) for i in range(nq) for j in topc[i]]
    X = np.asarray(ce.predict(pairs, batch_size=256, show_progress_bar=False),
                   dtype=np.float32).reshape(nq, C)
    apairs = [(qq[i], str(tr_ans[j])[:1500]) for i in range(nq) for j in topc[i]]
    A = np.asarray(ce.predict(apairs, batch_size=256, show_progress_bar=False),
                   dtype=np.float32).reshape(nq, C)
    U = mbr_utility(tr_ans, topc, fscore)
    z = {"topc": topc, "R": norm_rows(fscore), "X": norm_rows(X),
         "U": norm_rows(U), "A": norm_rows(A)}
    np.savez(CACHE / f"blend_scores_testpool_{s}.npz", **z)
    return z, tr, tq


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    train = pd.read_csv(DATA / "Train.csv")
    val = pd.read_csv(DATA / "Val.csv")
    test = pd.read_csv(DATA / "Test.csv")
    pool = pd.concat([train, val[train.columns]], ignore_index=True)

    # ensure BOTH embedders' pool passages are cached (ranker features need them)
    for s in RANKER_SUBSETS + BLEND_SUBSETS:
        ptexts = pool[pool.subset == s]["input"].astype(str).tolist()
        cached_emb("intfloat/multilingual-e5-large", f"trainval_p_{s}", ptexts,
                   "passage: ", dev)
        cached_emb("BAAI/bge-m3", f"trainval_p_{s}", ptexts, "", dev)
        print(f"pool embeddings ready: {s}", flush=True)

    from sentence_transformers import CrossEncoder
    ce = CrossEncoder("BAAI/bge-reranker-v2-m3", device=dev, max_length=512)

    parts = []
    for s in RANKER_SUBSETS + BLEND_SUBSETS:
        t0 = time.time()
        f = CACHE / f"blend_scores_testpool_{s}.npz"
        if f.exists():
            z = dict(np.load(f))
            tr = pool[pool.subset == s].reset_index(drop=True)
            tq = test[test.subset == s].reset_index(drop=True)
        else:
            z, tr, tq = merged_scores(pool, test, s, CFG[s], dev, ce)
        tr_ans = tr["output"].astype(str).to_numpy()
        nq, C = z["topc"].shape

        if s in RANKER_SUBSETS:
            # train LGBMRanker on val labels (train-pool features, as validated)
            zv = np.load(CACHE / f"blend_scores_val_{s}.npz")
            trn = train[train.subset == s].reset_index(drop=True)
            vq = val[val.subset == s].reset_index(drop=True)
            Fv, nv, Cv = build_features(s, "val", vq, trn, zv, pool_key="train")
            P = np.load(CACHE / f"rank_P_val_{s}.npy")
            order = np.argsort(np.argsort(-P, axis=1), axis=1)
            labels = np.clip(7 - order, 0, 7) + (P > 0.6).astype(np.int32) * 2
            m = lgb.LGBMRanker(objective="lambdarank", n_estimators=400,
                               learning_rate=0.05, num_leaves=63,
                               label_gain=list(range(32)),
                               min_child_samples=30, random_state=0, verbose=-1)
            m.fit(Fv, labels.reshape(-1), group=[Cv] * nv)
            Ft, nt, _ = build_features(s, "test", tq, tr, z, pool_key="trainval")
            sel = m.predict(Ft).reshape(nt, C).argmax(axis=1)
        else:
            w = CFG[s]["w"]
            S = w[0] * z["R"] + w[1] * z["X"] + w[2] * z["U"] + w[3] * z["A"]
            sel = S.argmax(axis=1)

        preds = [str(tr_ans[z["topc"][i, sel[i]]]) for i in range(nq)]
        parts.append(pd.DataFrame({"ID": tq["ID"], "subset": s, "pred": preds}))
        print(f"{s:8s} n={nq} done ({time.time()-t0:.0f}s)", flush=True)

    df = pd.concat(parts, ignore_index=True)
    df.to_csv(OUT / "test_pred_v7_retrieval.csv", index=False)
    print(f"Saved {len(df)} rows -> test_pred_v7_retrieval.csv")


if __name__ == "__main__":
    main()
