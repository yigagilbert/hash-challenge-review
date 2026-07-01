"""Multi-sample MBR decoding for the generation subsets.

Per question: sample N completions (temperature sampling) with the QLoRA
adapter + RAG prompt, then select the sample maximising
    U(c) = wS * mean_uF1(c, other samples) + wR * wmean_uF1(c, top-3 retrieved)
This optimises EXPECTED lexical overlap — the right objective under ROUGE's
paraphrase penalty (error analysis: gen P~R~0.4, unique golds).

All samples are saved to outputs/mbr_samples_<tag>.csv so alternative
selectors can be tuned offline without re-generation.

Usage:
  python exp_mbr_decode.py --subsets Aka_Gha Eng_Gha --split val \
      --lora ../outputs/adapters/qwen25_7b_qlora_rag_v5/final --n-samples 8 --tag v5_val
"""
from __future__ import annotations

import argparse
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from eval_rouge import evaluate, score_pairs
from exp_rag_strongmodel import LANG_NAME, TFIDF_SUBSETS, build_prompt, topk_indices

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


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


def select(samples, retrieved, wS, wR):
    cs = [toks(x) for x in samples]
    rs = [toks(x) for x in retrieved]
    best_i, best_u = 0, -1
    for i in range(len(samples)):
        u_self = np.mean([uf1(cs[i], cs[j]) for j in range(len(samples)) if j != i]) if len(samples) > 1 else 0
        u_retr = np.mean([uf1(cs[i], r) for r in rs]) if rs else 0
        u = wS * u_self + wR * u_retr
        if u > best_u:
            best_u, best_i = u, i
    return best_i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/qwen2.5-7b-instruct")
    ap.add_argument("--lora", required=True)
    ap.add_argument("--subsets", nargs="+", default=["Aka_Gha", "Eng_Gha"])
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--pool", choices=["train", "trainval"], default="train")
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-util", type=float, default=0.80)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--quant", action="store_true",
                    help="load base in 4-bit bitsandbytes (matches QLoRA training)")
    args = ap.parse_args()

    train = pd.read_csv(DATA / "Train.csv")
    if args.pool == "trainval":
        assert args.split == "test"
        vpool = pd.read_csv(DATA / "Val.csv")
        train = pd.concat([train, vpool[train.columns]], ignore_index=True)
    q_df = pd.read_csv(DATA / ("Val.csv" if args.split == "val" else "Test.csv"))

    parts = [q_df[q_df.subset == s] for s in args.subsets]
    vq = pd.concat(parts).reset_index(drop=True)
    print(f"{args.split} rows: {len(vq)}", flush=True)

    dev = "cuda"
    need_dense = any(s not in TFIDF_SUBSETS for s in args.subsets)
    encoder = SentenceTransformer("sentence-transformers/LaBSE", device=dev) if need_dense else None
    fewshot = {}
    for s in args.subsets:
        tr = train[train.subset == s].reset_index(drop=True)
        sub = vq[vq.subset == s]
        idx = topk_indices(tr["input"].astype(str).tolist(),
                           sub["input"].astype(str).tolist(),
                           args.k, encoder, s in TFIDF_SUBSETS)
        for row_i, gid in enumerate(sub.index):
            fewshot[gid] = [(str(tr.iloc[j]["input"]), str(tr.iloc[j]["output"])) for j in idx[row_i]]
    if encoder is not None:
        del encoder
        torch.cuda.empty_cache()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    import json as _json
    use_lora = args.lora != "none"  # "none" -> args.model is a pre-merged model (e.g. Aya: vLLM Cohere2+LoRA is broken)
    lora_rank = _json.loads((Path(args.lora) / "adapter_config.json").read_text()).get("r", 32) if use_lora else 32
    tok = AutoTokenizer.from_pretrained(args.model)
    qkw = {"quantization": "bitsandbytes", "load_format": "bitsandbytes"} if args.quant else {}
    lkw = {"enable_lora": True, "max_lora_rank": lora_rank} if use_lora else {}
    llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_util,
              max_model_len=args.max_len, enforce_eager=True, **lkw, **qkw)
    sp = SamplingParams(n=args.n_samples, temperature=args.temperature,
                        top_p=args.top_p, max_tokens=args.max_new, seed=args.seed)

    prompts = []
    for gid in vq.index:
        lang = LANG_NAME[vq.loc[gid, "subset"]]
        lens = [len(WORD_RE.findall(a)) for _, a in fewshot[gid]]
        budget = int(round(float(np.mean(lens)) / 5.0) * 5) or 5
        sys, user = build_prompt(lang, fewshot[gid], str(vq.loc[gid, "input"]), budget)
        if "mistral" in args.model.lower():
            # Mistral-Nemo's chat template drops the system role -> merge it in
            msg = [{"role": "user", "content": sys + "\n\n" + user}]
        else:
            msg = [{"role": "system", "content": sys}, {"role": "user", "content": user}]
        prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False))

    t0 = time.time()
    lreq = LoRARequest("adapter", 1, args.lora) if use_lora else None
    outs = llm.generate(prompts, sp, lora_request=lreq)
    print(f"Generation: {time.time()-t0:.0f}s", flush=True)

    rows = []
    picks = {"greedy_like": [], "mbr_5050": [], "mbr_self": [], "mbr_retr": []}
    samples_by_gid, retrieved_by_gid = [], []
    for gid, o in zip(vq.index, outs):
        samples = [c.text.strip() for c in o.outputs]
        retrieved = [a for _, a in fewshot[gid]]
        samples_by_gid.append(samples)
        retrieved_by_gid.append(retrieved)
        for si, s_text in enumerate(samples):
            rows.append({"ID": vq.loc[gid, "ID"], "subset": vq.loc[gid, "subset"],
                         "sample_idx": si, "text": s_text})
        picks["mbr_5050"].append(samples[select(samples, retrieved, 0.5, 0.5)])
        picks["mbr_self"].append(samples[select(samples, retrieved, 1.0, 0.0)])
        picks["mbr_retr"].append(samples[select(samples, retrieved, 0.0, 1.0)])
        picks["greedy_like"].append(samples[0])
    pd.DataFrame(rows).to_csv(OUT / f"mbr_samples_{args.tag}.csv", index=False)

    if args.split == "val":
        for name, p in picks.items():
            df = vq[["ID", "subset", "output"]].copy()
            rep = evaluate(df, p)
            line = "  ".join(f"{r.subset}={r.proxy:.4f}" for r in rep.per_lang.itertuples())
            print(f"{name:12s} overall={rep.proxy:.4f}  {line}", flush=True)

        # n-scaling curve from a SINGLE draw: re-run the mbr_5050 selector over
        # the first p samples of each question. Isolates the effect of n from
        # sampling noise (same underlying draw, just truncated).
        print("\n--- n-scaling (mbr_5050, prefixes of the same draw) ---", flush=True)
        df = vq[["ID", "subset", "output"]].copy()
        for p in (8, 16, 32):
            if p > args.n_samples:
                continue
            pick_p = [samples_by_gid[i][select(samples_by_gid[i][:p], retrieved_by_gid[i], 0.5, 0.5)]
                      for i in range(len(samples_by_gid))]
            rep = evaluate(df, pick_p)
            line = "  ".join(f"{r.subset}={r.proxy:.4f}" for r in rep.per_lang.itertuples())
            print(f"n={p:<3d} overall={rep.proxy:.4f}  {line}", flush=True)
    else:
        sel_df = vq[["ID", "subset"]].copy()
        sel_df["pred"] = picks["mbr_5050"]
        sel_df.to_csv(OUT / f"test_pred_mbrdec_{args.tag}.csv", index=False)
        print("saved test preds (mbr_5050)")


if __name__ == "__main__":
    main()
