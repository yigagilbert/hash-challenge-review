"""RAG inference: prepend top-k retrieved Train Q&A as in-context examples.

Strategy:
  - For each query, use the same per-language hybrid retrieval that built the
    submission_hybrid_tfidf_labse_per_lang baseline (TF-IDF char-wb 3-5 for
    Aka_Gha and Lug_Uga; LaBSE for everything else).
  - Take top-k=3 retrieved (input, output) pairs from Train, drop any whose
    `input` is identical to the query (avoids gold leakage if any), keep the
    top-3 remaining.
  - Build a single user turn that contains the examples followed by the
    actual question, then have the assistant answer. The fine-tuned model is
    single-turn-trained, so multi-turn formatting can confuse it; we keep
    everything inside one user message.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from data_prep import LANG_NAME, system_prompt as base_system_prompt

DATA_DIR = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT_DIR = DATA_DIR / "solution" / "outputs"
SUB_DIR = DATA_DIR / "solution" / "submissions"
SUB_DIR.mkdir(parents=True, exist_ok=True)

# Per-EDA finding, these subsets do better with TF-IDF char-wb than LaBSE.
TFIDF_SUBSETS = {"Aka_Gha", "Lug_Uga"}


def load_budget() -> dict[str, int]:
    bpe_csv = OUT_DIR / "sft_data" / "answer_length_budget_bpe.csv"
    df = pd.read_csv(bpe_csv)
    return {r["subset"]: int(r["max_new_tokens"]) for _, r in df.iterrows()}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="CohereLabs/aya-expanse-8b")
    p.add_argument("--adapter", required=True)
    p.add_argument("--input", required=True, help="JSONL with chat messages (test or val)")
    p.add_argument("--tag", required=True)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=4,
                   help="Lower than v1 because RAG context is longer.")
    p.add_argument("--num-beams", type=int, default=1)
    p.add_argument("--length-penalty", type=float, default=1.0)
    p.add_argument("--repetition-penalty", type=float, default=1.05)
    p.add_argument("--no-repeat-ngram-size", type=int, default=3)
    p.add_argument("--encoder-model", default="sentence-transformers/LaBSE")
    p.add_argument("--limit", type=int, default=-1)
    p.add_argument("--only-subsets", nargs="*", default=None,
                   help="Restrict generation to these subsets (debugging).")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def build_retrievers(train: pd.DataFrame, encoder: SentenceTransformer):
    """Return (per-subset TF-IDF vectorisers/matrices), and (per-subset embeds)."""
    tfidf: dict[str, dict] = {}
    embeds: dict[str, np.ndarray] = {}
    for lang, df in train.groupby("subset"):
        if lang in TFIDF_SUBSETS:
            vec = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5),
                min_df=1, sublinear_tf=True,
            )
            X = vec.fit_transform(df["input"].astype(str).tolist())
            tfidf[lang] = {"vec": vec, "X": X, "df": df.reset_index(drop=True)}
        else:
            emb = encoder.encode(
                df["input"].astype(str).tolist(),
                batch_size=128,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype(np.float32)
            embeds[lang] = emb
            # Stash the (output, df) alongside via dict in tfidf for unified lookup.
            tfidf[lang] = {"vec": None, "X": None, "df": df.reset_index(drop=True), "emb": emb}
    return tfidf


def topk_for(query_input: str, lang: str, store: dict, encoder, k: int) -> list[tuple[str, str]]:
    """Return [(input, output), ...] of top-k train rows of the same language."""
    s = store.get(lang)
    if s is None or len(s["df"]) == 0:
        return []
    df = s["df"]
    if s.get("vec") is not None:
        Xq = s["vec"].transform([query_input])
        sims = linear_kernel(Xq, s["X"])[0]
    else:
        q_emb = encoder.encode(
            [query_input], normalize_embeddings=True, convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)
        sims = (q_emb @ s["emb"].T)[0]
    # Drop exact-input duplicates (potential gold leakage on val).
    qn = query_input.strip().lower()
    is_dup = (df["input"].astype(str).str.strip().str.lower() == qn).values
    sims = np.where(is_dup, -np.inf, sims)
    idx = np.argsort(-sims)[:k]
    return [(df.iloc[i]["input"], df.iloc[i]["output"]) for i in idx]


def build_rag_messages(query: dict, examples: list[tuple[str, str]]) -> list[dict]:
    sub = query["subset"]
    lang = LANG_NAME.get(sub, sub)
    sys = base_system_prompt(sub)
    if not examples:
        return [
            {"role": "system", "content": sys},
            {"role": "user", "content": str(query["messages"][-1]["content"]).strip()},
        ]
    blocks = []
    for i, (q, a) in enumerate(examples, 1):
        blocks.append(
            f"Example {i}:\nQuestion: {q.strip()}\nAnswer: {a.strip()}"
        )
    user_text = (
        "Here are reference Q&A pairs from related health topics in "
        f"{lang}. Use them as a stylistic and factual guide, but produce a "
        "fresh answer to the new question — do not copy the examples verbatim.\n\n"
        + "\n\n".join(blocks)
        + "\n\nNew question:\n"
        + str(query["messages"][-1]["content"]).strip()
    )
    return [
        {"role": "system", "content": sys},
        {"role": "user", "content": user_text},
    ]


def main() -> None:
    args = parse_args()

    rows = load_jsonl(Path(args.input))
    if args.only_subsets:
        rows = [r for r in rows if r["subset"] in set(args.only_subsets)]
    if args.limit > 0:
        rows = rows[: args.limit]
    print(f"Loaded {len(rows)} rows from {args.input}")

    train = pd.read_csv(DATA_DIR / "Train.csv").dropna(subset=["input", "output"])
    train = train[
        train["input"].astype(str).str.strip().ne("")
        & train["output"].astype(str).str.strip().ne("")
    ].reset_index(drop=True)

    print(f"Loading encoder: {args.encoder_model}")
    enc_device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = SentenceTransformer(args.encoder_model, device=enc_device)
    print("Building per-subset retrievers ...")
    store = build_retrievers(train, encoder)

    # Free encoder GPU memory before loading the LLM.
    del encoder
    torch.cuda.empty_cache()

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    print(f"Loading base {args.base} (4-bit) ...")
    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    base = AutoModelForCausalLM.from_pretrained(
        args.base,
        quantization_config=bnb,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    print(f"Loading adapter {args.adapter} ...")
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    budget = load_budget()
    print("max_new_tokens per subset:", budget)

    # We need the encoder again inside topk_for for non-TFIDF subsets but the
    # encoded train matrix is already stashed in `store`. Single queries only
    # need the encoder for the query side. Lazy-reinstantiate only if needed.
    has_dense = any(k not in TFIDF_SUBSETS for k in store.keys())
    if has_dense:
        encoder = SentenceTransformer(args.encoder_model, device=enc_device)
    else:
        encoder = None

    by_subset: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_subset.setdefault(r["subset"], []).append(i)

    preds: list[str] = [""] * len(rows)
    t_start = time.time()

    with torch.inference_mode():
        for subset, idxs in by_subset.items():
            mnt = budget.get(subset, 256)
            print(f"\n[{subset}] {len(idxs)} rows, max_new_tokens={mnt}")
            for chunk_start in range(0, len(idxs), args.batch_size):
                chunk = idxs[chunk_start : chunk_start + args.batch_size]
                # Build per-row RAG prompts.
                prompts: list[str] = []
                for i in chunk:
                    q = rows[i]
                    user_q = str(q["messages"][-1]["content"])
                    examples = topk_for(user_q, q["subset"], store, encoder, args.top_k)
                    msgs = build_rag_messages(q, examples)
                    prompts.append(
                        tok.apply_chat_template(
                            msgs, tokenize=False, add_generation_prompt=True
                        )
                    )
                enc = tok(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=4096,
                ).to(model.device)
                t0 = time.time()
                out = model.generate(
                    **enc,
                    max_new_tokens=mnt,
                    num_beams=args.num_beams,
                    do_sample=False,
                    length_penalty=args.length_penalty,
                    repetition_penalty=args.repetition_penalty,
                    no_repeat_ngram_size=args.no_repeat_ngram_size,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
                input_lens = enc["attention_mask"].sum(dim=1).tolist()
                for i, gid in enumerate(chunk):
                    new_tokens = out[i, enc["input_ids"].shape[1] :]
                    text = tok.decode(new_tokens, skip_special_tokens=True).strip()
                    preds[gid] = text
                if chunk_start % (args.batch_size * 5) == 0:
                    dt = time.time() - t0
                    elapsed = time.time() - t_start
                    done = sum(1 for p in preds if p)
                    eta = elapsed / max(done, 1) * (len(rows) - done)
                    print(
                        f"  [{subset}] {chunk_start + len(chunk):>5d}/{len(idxs)}  "
                        f"batch_dt={dt:.1f}s   ETA={eta/60:.1f} min"
                    )

    print(f"\nGenerated {len(preds)} predictions in {(time.time()-t_start)/60:.1f} min")

    out_df = pd.DataFrame(
        {
            "ID": [r["ID"] for r in rows],
            "subset": [r["subset"] for r in rows],
            "pred": preds,
        }
    )
    pred_path = OUT_DIR / f"pred_{args.tag}.csv"
    out_df.to_csv(pred_path, index=False)
    print(f"Wrote predictions: {pred_path}")

    if "test" in args.input.lower():
        sub = pd.DataFrame(
            {
                "ID": out_df["ID"].values,
                "TargetRLF1": out_df["pred"].values,
                "TargetR1F1": out_df["pred"].values,
                "TargetLLM": out_df["pred"].values,
            }
        )
        sub_path = SUB_DIR / f"submission_{args.tag}.csv"
        sub.to_csv(sub_path, index=False)
        sample = pd.read_csv(DATA_DIR / "SampleSubmission.csv")
        if len(sub) == len(sample) and set(sub["ID"]) == set(sample["ID"]) \
                and list(sub.columns) == list(sample.columns):
            print(f"Wrote submission: {sub_path}  ✓ shape OK")
        else:
            print(f"WARN: submission shape mismatch (likely partial subset run)")


if __name__ == "__main__":
    main()
