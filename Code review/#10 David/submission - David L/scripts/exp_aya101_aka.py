"""Quick test: Aya-101 (mT5-13B, Apache-2.0, trained on Twi) zero/few-shot on
Aka_Gha val. Greedy, transformers inference (vLLM lacks mT5 support).

Baseline to beat: Qwen2.5-7B QLoRA + MBR-16 = 0.3268 (sample-comparable
greedy = ~0.289). If Aya-101 greedy lands near/above 0.30 on the same 200
rows it justifies a fine-tune; far below -> drop.
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from eval_rouge import score_pairs
from exp_rag_strongmodel import topk_indices

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--k", type=int, default=2, help="few-shot examples (mT5 ctx is small)")
    ap.add_argument("--max-new", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    train = pd.read_csv(DATA / "Train.csv")
    val = pd.read_csv(DATA / "Val.csv")
    tr = train[train.subset == "Aka_Gha"].reset_index(drop=True)
    vq = val[val.subset == "Aka_Gha"].reset_index(drop=True)
    rng = np.random.RandomState(args.seed)
    if args.n and len(vq) > args.n:
        vq = vq.iloc[rng.choice(len(vq), args.n, replace=False)].reset_index(drop=True)

    idx = topk_indices(tr["input"].astype(str).tolist(),
                       vq["input"].astype(str).tolist(), args.k, None, True)

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("CohereLabs/aya-101")
    model = AutoModelForSeq2SeqLM.from_pretrained(
        "CohereLabs/aya-101", torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    preds = []
    t0 = time.time()
    for i in range(len(vq)):
        ex = [(str(tr.iloc[j]["input"]), str(tr.iloc[j]["output"])) for j in idx[i]]
        budget = int(np.mean([len(WORD_RE.findall(a)) for _, a in ex]))
        shots = "\n\n".join(f"Question: {q}\nAnswer: {a}" for q, a in ex)
        prompt = (f"{shots}\n\nAnswer the following health question in Twi (Akan), "
                  f"in about {budget} words, in the same style as the examples.\n"
                  f"Question: {vq.iloc[i]['input']}\nAnswer:")
        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=1024).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False)
        preds.append(tok.decode(out[0], skip_special_tokens=True).strip())
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{len(vq)} ({time.time()-t0:.0f}s)", flush=True)

    gold = vq["output"].astype(str).tolist()
    r1, rl = score_pairs(gold, preds)
    print(f"\nAya-101 greedy k={args.k} on {len(vq)} Aka rows: "
          f"proxy={(0.5*(r1.mean()+rl.mean())):.4f} (R1={r1.mean():.4f} RL={rl.mean():.4f})")
    vq2 = vq[["ID", "input", "output"]].copy()
    vq2["pred"] = preds
    vq2.to_csv(OUT / "exp_aya101_aka_preds.csv", index=False)


if __name__ == "__main__":
    main()
