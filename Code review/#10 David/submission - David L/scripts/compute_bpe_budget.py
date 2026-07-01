"""Compute true BPE-token length budgets per subset using the Aya tokenizer.

Old budget (`answer_length_budget.csv`) was in whitespace tokens — too tight
for Amharic (3-5 BPE per char) and slightly tight for Akan. This script
re-tokenises every Train answer with the Aya-Expanse-8B tokenizer and reports
per-subset p50 / p95 / p99 BPE-token counts, then writes
`answer_length_budget_bpe.csv` for `infer.py` to consume.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

DATA_DIR = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT_DIR = DATA_DIR / "solution" / "outputs" / "sft_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    tok = AutoTokenizer.from_pretrained("CohereLabs/aya-expanse-8b")
    train = pd.read_csv(DATA_DIR / "Train.csv")
    train = train.dropna(subset=["output"])
    train = train[train["output"].astype(str).str.strip().ne("")]

    print(f"Tokenizing {len(train)} train answers ...")
    # batched tokenize
    bpe_lens: list[int] = []
    texts = train["output"].astype(str).tolist()
    bs = 1024
    for i in range(0, len(texts), bs):
        encs = tok(texts[i : i + bs], add_special_tokens=False)
        bpe_lens.extend(len(x) for x in encs["input_ids"])
    train = train.assign(bpe_tokens=bpe_lens)

    print("\nWhitespace-vs-BPE (mean tokens per answer):")
    train["ws_tokens"] = train["output"].astype(str).str.split().str.len()
    print(
        train.groupby("subset")[["ws_tokens", "bpe_tokens"]]
        .mean()
        .round(1)
        .to_string()
    )

    print("\nBPE token p50/p95/p99 per subset:")
    p50 = train.groupby("subset")["bpe_tokens"].quantile(0.50).round().astype(int)
    p95 = train.groupby("subset")["bpe_tokens"].quantile(0.95).round().astype(int)
    p99 = train.groupby("subset")["bpe_tokens"].quantile(0.99).round().astype(int)
    budget = pd.DataFrame({
        "p50_bpe": p50,
        "p95_bpe": p95,
        "p99_bpe": p99,
        "max_new_tokens": (p95 * 1.2).clip(upper=768).round().astype(int).clip(lower=64),
    })
    print(budget.to_string())
    budget.to_csv(OUT_DIR / "answer_length_budget_bpe.csv")
    print(f"\nWrote: {OUT_DIR / 'answer_length_budget_bpe.csv'}")


if __name__ == "__main__":
    main()
