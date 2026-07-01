"""Validation experiment: does a strong instruct model + RAG few-shot beat
retrieval on the hard (unique-answer) subsets?

For each val query in the chosen subset(s):
  1. Retrieve top-K most-similar same-subset train Q&A (LaBSE for most, TF-IDF
     char-wb for Aka_Gha/Lug_Uga).
  2. Build a few-shot prompt: K example Q&A pairs in the gold style, then the
     query. Instruct the model to answer in the same language and style.
  3. Generate with vLLM (greedy), score ROUGE vs gold, compare to retrieval.

Usage:
  python exp_rag_strongmodel.py --model Qwen/Qwen2.5-7B-Instruct \
      --subsets Eng_Gha --n 200 --k 3
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from eval_rouge import evaluate, score_pairs

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
TFIDF_SUBSETS = {"Aka_Gha", "Lug_Uga"}

LANG_NAME = {
    "Aka_Gha": "Akan (Twi)", "Amh_Eth": "Amharic", "Lug_Uga": "Luganda",
    "Swa_Ken": "Kiswahili", "Eng_Eth": "English", "Eng_Gha": "English",
    "Eng_Ken": "English", "Eng_Uga": "English",
}


def topk_indices(tr_inputs, q_inputs, k, encoder, use_tfidf):
    if use_tfidf:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                              sublinear_tf=True, min_df=1)
        Xt = vec.fit_transform(tr_inputs)
        Xq = vec.transform(q_inputs)
        sims = linear_kernel(Xq, Xt)
    else:
        te = encoder.encode(tr_inputs, batch_size=256, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=False)
        qe = encoder.encode(q_inputs, batch_size=256, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=False)
        sims = qe @ te.T
    k = min(k, sims.shape[1])
    idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(sims, idx, axis=1), axis=1)
    return np.take_along_axis(idx, order, axis=1)


def build_prompt(lang_name, examples, question, word_budget=None):
    """examples: list of (q,a). Few-shot in the gold answer style."""
    sys = (
        f"You are a knowledgeable, careful health information assistant for "
        f"sexual, reproductive, maternal health and gender-based violence topics. "
        f"Answer the user's question in {lang_name}. Match the style, structure, "
        f"length and tone of the example answers exactly: same kind of phrasing, "
        f"the same use of bulleted steps when appropriate. Be factual and complete. "
        f"Do not add disclaimers, greetings, or meta-commentary."
    )
    parts = []
    for q, a in examples:
        parts.append(f"Example question: {q}\nExample answer: {a}")
    shots = "\n\n".join(parts)
    budget = (f" Answer in about {word_budget} words." if word_budget else "")
    user = (
        f"{shots}\n\nNow answer this question in the same style and language."
        f"{budget}\n"
        f"Question: {question}\nAnswer:"
    )
    return sys, user


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/qwen2.5-7b-instruct")
    ap.add_argument("--subsets", nargs="+", default=["Eng_Gha"])
    ap.add_argument("--n", type=int, default=200, help="val rows per subset (0=all)")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--tag", default="rag_strong")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--len-hint", action="store_true",
                    help="add per-question word budget = mean of retrieved answer lengths")
    ap.add_argument("--split", choices=["val", "test"], default="val",
                    help="test split has no gold; saves preds without scoring")
    ap.add_argument("--lora", default=None,
                    help="path to a LoRA adapter dir to apply on top of --model")
    ap.add_argument("--pool", choices=["train", "trainval"], default="train",
                    help="retrieval pool for few-shot examples (trainval only for test split)")
    ap.add_argument("--rep-penalty", type=float, default=1.0)
    args = ap.parse_args()

    train = pd.read_csv(DATA / "Train.csv")
    if args.pool == "trainval":
        assert args.split == "test", "trainval pool would leak gold into val eval"
        vpool = pd.read_csv(DATA / "Val.csv")
        train = pd.concat([train, vpool[train.columns]], ignore_index=True)
    val = pd.read_csv(DATA / "Val.csv" if args.split == "val" else DATA / "Test.csv")

    # sample val
    parts = []
    rng = np.random.RandomState(args.seed)
    for s in args.subsets:
        g = val[val.subset == s]
        if args.n and len(g) > args.n:
            g = g.iloc[rng.choice(len(g), args.n, replace=False)]
        parts.append(g)
    vq = pd.concat(parts).reset_index(drop=True)
    print(f"Eval rows: {len(vq)}  subsets={args.subsets}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    need_dense = any(s not in TFIDF_SUBSETS for s in args.subsets)
    encoder = SentenceTransformer("sentence-transformers/LaBSE", device=device) if need_dense else None

    # retrieve few-shot indices + the top-1 retrieval answer (baseline)
    fewshot = {}      # row_id -> list[(q,a)]
    retr_top1 = {}    # row_id -> answer string
    for s in args.subsets:
        tr = train[train.subset == s].reset_index(drop=True)
        sub = vq[vq.subset == s]
        idx = topk_indices(tr["input"].astype(str).tolist(),
                           sub["input"].astype(str).tolist(),
                           args.k, encoder, s in TFIDF_SUBSETS)
        for row_i, gid in enumerate(sub.index):
            ex = [(str(tr.iloc[j]["input"]), str(tr.iloc[j]["output"])) for j in idx[row_i]]
            fewshot[gid] = ex
            retr_top1[gid] = ex[0][1]

    # free LaBSE GPU mem before loading the LLM
    if encoder is not None:
        del encoder
        torch.cuda.empty_cache()

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    lora_kwargs = {}
    if args.lora:
        lora_kwargs = {"enable_lora": True, "max_lora_rank": 32}
    llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=0.80,
              max_model_len=4096, enforce_eager=True, **lora_kwargs)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new,
                        repetition_penalty=args.rep_penalty)

    word_re = __import__("re").compile(r"\w+", flags=__import__("re").UNICODE)
    prompts = []
    for gid in vq.index:
        lang = LANG_NAME[vq.loc[gid, "subset"]]
        budget = None
        if args.len_hint:
            lens = [len(word_re.findall(a)) for _, a in fewshot[gid]]
            budget = int(round(np.mean(lens) / 5.0) * 5) or 5
        sys, user = build_prompt(lang, fewshot[gid], str(vq.loc[gid, "input"]), budget)
        msg = [{"role": "system", "content": sys}, {"role": "user", "content": user}]
        prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))

    t0 = time.time()
    if args.lora:
        from vllm.lora.request import LoRARequest
        outs = llm.generate(prompts, sp,
                            lora_request=LoRARequest("adapter", 1, args.lora))
    else:
        outs = llm.generate(prompts, sp)
    gen = [o.outputs[0].text.strip() for o in outs]
    print(f"Generation: {time.time()-t0:.1f}s for {len(gen)} rows")

    if args.split == "test":
        vq2 = vq.copy()
        vq2["pred"] = gen
        vq2[["ID", "subset", "pred"]].to_csv(OUT / f"test_pred_{args.tag}.csv", index=False)
        print(f"Saved test preds -> {OUT / f'test_pred_{args.tag}.csv'}")
        return

    # score
    refs = vq["output"].astype(str).tolist()
    gen_r1, gen_rl = score_pairs(refs, gen)
    base = [retr_top1[gid] for gid in vq.index]
    base_r1, base_rl = score_pairs(refs, base)

    print("\n=== Per-subset: GENERATION vs RETRIEVAL (proxy = (R1+RL)/2) ===")
    vq2 = vq.copy()
    vq2["gen_proxy"] = 0.5 * (gen_r1 + gen_rl)
    vq2["base_proxy"] = 0.5 * (base_r1 + base_rl)
    for s, g in vq2.groupby("subset"):
        print(f"{s:10s} n={len(g):4d}  GEN={g.gen_proxy.mean():.4f}  "
              f"RETR={g.base_proxy.mean():.4f}  delta={g.gen_proxy.mean()-g.base_proxy.mean():+.4f}")
    print(f"\nOVERALL    GEN={vq2.gen_proxy.mean():.4f}  RETR={vq2.base_proxy.mean():.4f}")

    # save preds for inspection
    vq2["gen"] = gen
    vq2["retr"] = base
    vq2[["ID", "subset", "input", "output", "gen", "retr", "gen_proxy", "base_proxy"]].to_csv(
        OUT / f"exp_{args.tag}_preds.csv", index=False)
    print(f"Saved preds -> {OUT / f'exp_{args.tag}_preds.csv'}")


if __name__ == "__main__":
    main()
