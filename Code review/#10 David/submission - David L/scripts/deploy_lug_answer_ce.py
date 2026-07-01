"""Deploy the qCE+aCE Lug_Uga reranker to test -> test_pred_lug_qce_ace.csv.

Runs BOTH afro-xlmr cross-encoders on the test Lug candidates (train-pool C=40,
the same pool/construction as the deployed CE Lug and the val experiment):
  question-CE  ce_lug_uga_afroxlmr      on (query, candidate-question)
  answer-CE    ce_ans_lug_uga_afroxlmr  on (query, candidate-answer)
Blend = 0.3*qCE + 0.4*aCE + 0.2*R + 0.1*X (full-val grid; cross-fit honest
0.6873 vs deployed 0.6642, split-half gap 0.0029). argmax -> candidate answer.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
CACHE = OUT / "emb_cache"
ADP = OUT / "adapters"
S = "Lug_Uga"
W = dict(qCE=0.3, aCE=0.4, R=0.2, X=0.1)


def nr(M):
    mn = M.min(axis=1, keepdims=True); mx = M.max(axis=1, keepdims=True)
    return (M - mn) / (mx - mn + 1e-9)


def ce_score(adapter, pairs, nq, C, dev, max_len):
    tok = AutoTokenizer.from_pretrained(adapter)
    model = AutoModelForSequenceClassification.from_pretrained(adapter, num_labels=1,
                                                               problem_type="regression").to(dev).eval()
    sc = np.zeros(nq * C, dtype=np.float32)
    with torch.no_grad():
        for b0 in range(0, len(pairs), 256):
            chunk = pairs[b0:b0 + 256]
            enc = tok([x[0] for x in chunk], [x[1] for x in chunk], truncation=True,
                      max_length=max_len, padding=True, return_tensors="pt").to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**enc).logits.squeeze(-1)
            sc[b0:b0 + len(chunk)] = out.float().cpu().numpy()
    del model; torch.cuda.empty_cache()
    return sc.reshape(nq, C)


def main():
    dev = "cuda"
    z = dict(np.load(CACHE / f"blend_scores_test40_{S}.npz"))
    topc = z["topc"]; nq, C = topc.shape
    train = pd.read_csv(DATA / "Train.csv")
    test = pd.read_csv(DATA / "Test.csv")
    tr = train[train.subset == S].reset_index(drop=True)
    tq = test[test.subset == S].reset_index(drop=True)
    trq = tr["input"].astype(str).to_numpy()
    tra = tr["output"].astype(str).to_numpy()
    qq = tq["input"].astype(str).tolist()

    qpairs = [(qq[i], str(trq[topc[i, a]])) for i in range(nq) for a in range(C)]
    apairs = [(qq[i], str(tra[topc[i, a]])) for i in range(nq) for a in range(C)]
    print(f"scoring {nq}x{C} test Lug candidates with question-CE ...", flush=True)
    qCE = ce_score(ADP / "ce_lug_uga_afroxlmr", qpairs, nq, C, dev, 256)
    print("scoring with answer-CE ...", flush=True)
    aCE = ce_score(ADP / "ce_ans_lug_uga_afroxlmr", apairs, nq, C, dev, 384)
    np.save(CACHE / f"ce_scores_test40_{S}.npy", qCE)
    np.save(CACHE / f"ce_ans_scores_test40_{S}.npy", aCE)

    M = W["qCE"] * nr(qCE) + W["aCE"] * nr(aCE) + W["R"] * nr(z["R"]) + W["X"] * nr(z["X"])
    pick = M.argmax(1)
    preds = [str(tra[topc[i, pick[i]]]) for i in range(nq)]
    out = pd.DataFrame({"ID": tq["ID"], "subset": S, "pred": preds})
    assert out.pred.str.strip().ne("").all()
    out.to_csv(OUT / "test_pred_lug_qce_ace.csv", index=False)

    # how much does it change vs the deployed CE Lug?
    dep = pd.read_csv(OUT / "test_pred_ce_lug.csv").set_index("ID")["pred"].astype(str)
    changed = (out.set_index("ID")["pred"].astype(str) != dep.reindex(tq["ID"]).values).sum()
    print(f"wrote {out.shape[0]} Lug test preds; changed vs deployed CE Lug = {changed}/{nq}")


if __name__ == "__main__":
    main()
