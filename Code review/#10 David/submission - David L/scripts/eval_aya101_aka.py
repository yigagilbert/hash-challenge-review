"""Greedy eval of fine-tuned Aya-101 on Aka_Gha val (HF generate, no vLLM since
T5 support is uncertain). Signal gate: does the fine-tuned Twi-capable model
beat the general models on Akan? Compares its greedy ROUGE proxy to the
cross-base pool (~0.354) on the SAME sampled rows.

Usage: python eval_aya101_aka.py --n-rows 300
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig

from eval_rouge import score_pairs
from exp_rag_strongmodel import LANG_NAME, build_prompt, topk_indices

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
MODEL = "CohereLabs/aya-101"
S = "Aka_Gha"


def budget(ex):
    lens = [len(WORD_RE.findall(a)) for _, a in ex]
    return int(round(float(np.mean(lens)) / 5.0) * 5) or 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-rows", type=int, default=300)
    ap.add_argument("--adapter", default=str(OUT / "adapters" / "aya101_aka_seq2seq" / "final"))
    ap.add_argument("--max-new", type=int, default=256)
    args = ap.parse_args()

    train = pd.read_csv(DATA / "Train.csv")
    val = pd.read_csv(DATA / "Val.csv")
    tr = train[train.subset == S].reset_index(drop=True)
    vq = val[val.subset == S].reset_index(drop=True)
    rng = np.random.RandomState(0)
    if args.n_rows < len(vq):
        vq = vq.iloc[rng.permutation(len(vq))[: args.n_rows]].reset_index(drop=True)

    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("sentence-transformers/LaBSE", device="cuda")
    idx = topk_indices(tr["input"].astype(str).tolist(), vq["input"].astype(str).tolist(), 3, enc, True)
    del enc; torch.cuda.empty_cache()
    tin = tr["input"].astype(str).to_numpy(); tra = tr["output"].astype(str).to_numpy()

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, quantization_config=bnb, device_map="auto")
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    preds = []
    for i in range(len(vq)):
        ex = [(tin[j], str(tra[j])) for j in idx[i][:3]]
        sysm, user = build_prompt(LANG_NAME[S], ex, str(vq.iloc[i]["input"]), budget(ex))
        inp = tok(sysm + "\n\n" + user, return_tensors="pt", truncation=True, max_length=1024).to("cuda")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=args.max_new, do_sample=False, num_beams=1)
        preds.append(tok.decode(out[0], skip_special_tokens=True))
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(vq)}", flush=True)

    gold = vq["output"].astype(str).tolist()
    r1, rl = score_pairs(gold, preds)
    proxy = 0.5 * (r1.mean() + rl.mean())
    empties = sum(1 for p in preds if not p.strip())
    pd.DataFrame({"ID": vq.ID, "pred": preds, "proxy": 0.5 * (r1 + rl)}).to_csv(
        OUT / "eval_aya101_aka_greedy.csv", index=False)
    print(f"\nAya-101 fine-tuned GREEDY on {len(vq)} Aka val rows: proxy={proxy:.4f} "
          f"(R1={r1.mean():.4f} RL={rl.mean():.4f}) | empties={empties}")
    print("  reference: cross-base pool Aka_Gha ~0.354 (MBR), general-model greedy ~0.30")


if __name__ == "__main__":
    main()
