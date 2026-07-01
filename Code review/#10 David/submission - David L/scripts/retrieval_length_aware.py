"""Length-aware retrieval refinement.

Per-language retrieval (TF-IDF char-wb for Aka_Gha and Lug_Uga, LaBSE for the
rest) but instead of taking the top-1 nearest neighbor we:
  1. Take the top-K candidates by raw similarity.
  2. Score each by:  similarity - alpha * |log(answer_len) - log(per-subset-median)|
     where answer_len is the candidate's stored answer length (BPE tokens)
     and the per-subset median is computed from Train.
  3. Pick the highest-scoring candidate.

This is meant to fix the long-answer subsets (Aka_Gha gold median ≈250 BPE,
Lug_Uga ≈211, Swa_Ken ≈156) where top-1 retrieval sometimes returns very
short train answers, and short-answer subsets (Amh_Eth ≈198, Eng_Eth ≈32)
where it sometimes picks very long ones.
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

from eval_rouge import evaluate

DATA = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT = DATA / "solution" / "outputs"
SUB = DATA / "solution" / "submissions"
SUB.mkdir(parents=True, exist_ok=True)

TFIDF_SUBSETS = {"Aka_Gha", "Lug_Uga"}


def load_bpe_medians() -> dict[str, float]:
    """Median BPE answer length per subset (computed by compute_bpe_budget.py)."""
    df = pd.read_csv(OUT / "sft_data" / "answer_length_budget_bpe.csv")
    return {r["subset"]: float(r["p50_bpe"]) for _, r in df.iterrows()}


def tfidf_topk(train_inputs: list[str], queries: list[str], k: int):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
    Xt = vec.fit_transform(train_inputs)
    Xq = vec.transform(queries)
    sims = linear_kernel(Xq, Xt)  # n_q x n_t
    idx = np.argpartition(-sims, kth=min(k, sims.shape[1] - 1), axis=1)[:, :k]
    # sort within top-k by similarity desc
    sorted_sims = -np.sort(-np.take_along_axis(sims, idx, axis=1), axis=1)
    sorted_idx = np.take_along_axis(idx, np.argsort(-np.take_along_axis(sims, idx, axis=1), axis=1), axis=1)
    return sorted_idx, sorted_sims


def dense_topk(train_inputs, queries, encoder, k):
    train_emb = encoder.encode(train_inputs, batch_size=256, normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    q_emb = encoder.encode(queries, batch_size=256, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    sims = q_emb @ train_emb.T
    idx = np.argpartition(-sims, kth=min(k, sims.shape[1] - 1), axis=1)[:, :k]
    sorted_sims = -np.sort(-np.take_along_axis(sims, idx, axis=1), axis=1)
    sorted_idx = np.take_along_axis(idx, np.argsort(-np.take_along_axis(sims, idx, axis=1), axis=1), axis=1)
    return sorted_idx, sorted_sims


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=10, help="number of candidates to rerank")
    p.add_argument("--alpha", type=float, default=0.10,
                   help="weight of the log-length-distance penalty")
    p.add_argument("--tag", default=None)
    p.add_argument("--skip-test", action="store_true")
    return p.parse_args()


def precompute_answer_bpe_lens(train: pd.DataFrame) -> np.ndarray:
    """Use the Aya tokenizer to compute BPE length of each train answer."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("CohereLabs/aya-expanse-8b")
    texts = train["output"].astype(str).tolist()
    lens = np.zeros(len(texts), dtype=np.float32)
    bs = 1024
    for i in range(0, len(texts), bs):
        encs = tok(texts[i : i + bs], add_special_tokens=False)
        for j, ids in enumerate(encs["input_ids"]):
            lens[i + j] = len(ids)
    return lens


def length_aware_retrieval(
    train: pd.DataFrame,
    queries: pd.DataFrame,
    encoder: SentenceTransformer,
    train_bpe_lens: np.ndarray,
    medians: dict[str, float],
    k: int,
    alpha: float,
) -> pd.DataFrame:
    """For each subset present in queries, run per-language retrieval and re-rank."""
    out = pd.DataFrame({
        "ID": queries["ID"].values,
        "subset": queries["subset"].values,
        "pred": "",
        "sim_top1": 0.0,
        "sim_chosen": 0.0,
    })
    out["pred"] = out["pred"].astype(object)

    for lang in sorted(queries["subset"].unique()):
        tr_mask = (train["subset"] == lang).values
        tr = train[tr_mask].reset_index(drop=True)
        tr_lens = train_bpe_lens[tr_mask]
        qz = queries[queries["subset"] == lang]
        if len(tr) == 0:
            print(f"  WARN: no train for {lang}")
            continue
        t0 = time.time()
        if lang in TFIDF_SUBSETS:
            idx, sims = tfidf_topk(
                tr["input"].astype(str).tolist(),
                qz["input"].astype(str).tolist(),
                k=k,
            )
            method = "tfidf"
        else:
            idx, sims = dense_topk(
                tr["input"].astype(str).tolist(),
                qz["input"].astype(str).tolist(),
                encoder, k=k,
            )
            method = "labse"

        m = medians.get(lang, 200.0)
        log_m = np.log(max(m, 1.0))
        for row_i, gid in enumerate(qz.index):
            cand_idx = idx[row_i]
            cand_sims = sims[row_i]
            cand_lens = tr_lens[cand_idx]
            # length penalty in [0, +inf): | log(len) - log(median) |
            log_lens = np.log(np.maximum(cand_lens, 1.0))
            length_pen = np.abs(log_lens - log_m)
            score = cand_sims - alpha * length_pen
            chosen = int(np.argmax(score))
            chosen_tr_idx = int(cand_idx[chosen])
            out.loc[gid, "pred"] = str(tr.iloc[chosen_tr_idx]["output"])
            out.loc[gid, "sim_top1"] = float(cand_sims[0])
            out.loc[gid, "sim_chosen"] = float(cand_sims[chosen])

        print(
            f"  {lang:10s} ({method}) train={len(tr):>5d} q={len(qz):>5d} "
            f"top1_sim={sims[:,0].mean():.3f} chosen_sim={out.loc[qz.index, 'sim_chosen'].mean():.3f}  "
            f"({time.time()-t0:.1f}s)"
        )

    return out


def to_submission(out: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "ID": out["ID"].values,
        "TargetRLF1": out["pred"].astype(str).values,
        "TargetR1F1": out["pred"].astype(str).values,
        "TargetLLM": out["pred"].astype(str).values,
    })


def main() -> None:
    args = parse_args()
    if args.tag is None:
        args.tag = f"len_aware_k{args.k}_a{args.alpha:g}"

    train = pd.read_csv(DATA / "Train.csv")
    val = pd.read_csv(DATA / "Val.csv")
    test = pd.read_csv(DATA / "Test.csv")

    medians = load_bpe_medians()
    print(f"Per-subset BPE medians: {medians}")
    print("Computing train answer BPE lengths ...")
    bpe_lens = precompute_answer_bpe_lens(train)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading LaBSE on {device} ...")
    encoder = SentenceTransformer("sentence-transformers/LaBSE", device=device)

    print(f"\n=== Length-aware retrieval (k={args.k}, alpha={args.alpha}) ===")
    print("[VAL]")
    val_out = length_aware_retrieval(train, val, encoder, bpe_lens, medians,
                                     args.k, args.alpha)
    rep = evaluate(val, val_out["pred"].astype(str).tolist())
    print("\nVAL ROUGE:")
    print(rep)
    val_out.to_csv(OUT / f"val_pred_{args.tag}.csv", index=False)
    rep.per_lang.to_csv(OUT / f"val_score_{args.tag}.csv", index=False)
    with open(OUT / f"val_score_{args.tag}.txt", "w") as f:
        f.write(str(rep) + "\n")

    if args.skip_test:
        return
    print("\n[TEST]")
    test_out = length_aware_retrieval(train, test, encoder, bpe_lens, medians,
                                       args.k, args.alpha)
    sub = to_submission(test_out)
    sub_path = SUB / f"submission_{args.tag}.csv"
    sub.to_csv(sub_path, index=False)
    sample = pd.read_csv(DATA / "SampleSubmission.csv")
    assert len(sub) == len(sample) and set(sub["ID"]) == set(sample["ID"])
    assert list(sub.columns) == list(sample.columns)
    print(f"Wrote submission: {sub_path}")


if __name__ == "__main__":
    main()
