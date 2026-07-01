"""Production blended-selection retrieval: emit val + test predictions.

Per-subset config (source retriever, blend weights over R/X/U/A, cand count)
comes from --config JSON, typically distilled from exp_blend_select.py output:

  {"Eng_Uga": {"source": "bge", "w": [0.2, 0.5, 0.3, 0.0]},
   "Lug_Uga": {"source": "fused", "w": [1.0, 0.0, 0.0, 0.0]}, ...}

Weights order: [retrieval, question-rerank, mbr-consensus, answer-rerank].
Scores with zero weight are skipped (the CE passes are the expensive part).

Outputs:
  outputs/val_pred_<tag>.csv   (ID, subset, pred)
  outputs/test_pred_<tag>.csv  (ID, subset, pred)
  prints val ROUGE report.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from eval_rouge import evaluate
from exp_blend_select import single_source_candidates, mbr_utility
from exp_mbr_select import norm_rows

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"


def predict_subset(train, queries, s, split_key, cfg, cand, dev, ce):
    tr, topc, fscore = single_source_candidates(
        train, queries, s, split_key, cand, dev, cfg["source"])
    tr_ans = tr["output"].astype(str).to_numpy()
    trq = tr["input"].astype(str).to_numpy()
    qq = queries["input"].astype(str).tolist()
    nq, C = topc.shape
    wr, wx, wu, wa = cfg["w"]

    S = np.zeros((nq, C), dtype=np.float32)
    if wr:
        S += wr * norm_rows(fscore)
    if wx:
        pairs = [(qq[i], str(trq[j])) for i in range(nq) for j in topc[i]]
        X = np.asarray(ce.predict(pairs, batch_size=256, show_progress_bar=False),
                       dtype=np.float32).reshape(nq, C)
        S += wx * norm_rows(X)
    if wu:
        S += wu * norm_rows(mbr_utility(tr_ans, topc, fscore))
    if wa:
        apairs = [(qq[i], str(tr_ans[j])[:1500]) for i in range(nq) for j in topc[i]]
        A = np.asarray(ce.predict(apairs, batch_size=256, show_progress_bar=False),
                       dtype=np.float32).reshape(nq, C)
        S += wa * norm_rows(A)
    picked = topc[np.arange(nq), S.argmax(axis=1)]
    return [str(tr_ans[j]) for j in picked]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="JSON file or inline JSON")
    ap.add_argument("--cand", type=int, default=20)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    cfgtxt = args.config
    cfg = json.loads(Path(cfgtxt).read_text() if Path(cfgtxt).exists() else cfgtxt)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    train = pd.read_csv(DATA / "Train.csv")
    val = pd.read_csv(DATA / "Val.csv")
    test = pd.read_csv(DATA / "Test.csv")

    need_ce = any(c["w"][1] or c["w"][3] for c in cfg.values())
    ce = None
    if need_ce:
        from sentence_transformers import CrossEncoder
        ce = CrossEncoder("BAAI/bge-reranker-v2-m3", device=dev, max_length=512)

    out = {}
    for split_key, df in (("val", val), ("test", test)):
        parts = []
        for s, c in cfg.items():
            sub = df[df.subset == s].reset_index(drop=True)
            if not len(sub):
                continue
            preds = predict_subset(train, sub, s, split_key, c, args.cand, dev, ce)
            parts.append(pd.DataFrame({"ID": sub["ID"], "subset": s, "pred": preds}))
            print(f"  {split_key} {s}: {len(sub)} rows done", flush=True)
        out[split_key] = pd.concat(parts, ignore_index=True)

    val_pred = out["val"]
    merged = val[["ID", "subset", "output"]].merge(val_pred[["ID", "pred"]], on="ID")
    rep = evaluate(merged, merged["pred"].astype(str).tolist())
    print(rep)

    val_pred.to_csv(OUT / f"val_pred_{args.tag}.csv", index=False)
    out["test"].to_csv(OUT / f"test_pred_{args.tag}.csv", index=False)
    print(f"Saved val/test preds with tag {args.tag}")


if __name__ == "__main__":
    main()
