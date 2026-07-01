"""Multilingual sentence-embedding retrieval baseline.

Indexes Train inputs with a multilingual encoder (default
`sentence-transformers/LaBSE`, swap with `intfloat/multilingual-e5-large`
via --model). Retrieves nearest-neighbor Train question per Val/Test query
and returns that train row's `output` as the prediction.

Two flavours, controlled by --scope:
  - per_lang  : restrict the train pool to rows of the same `subset`
  - global    : search across all languages (cross-lingual fallback)

Optional --hash-bias: boost similarity for train rows whose ID hash matches
the query's ID hash (topic-family prior; every val/test hash exists in
train per EDA).
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from eval_rouge import evaluate

DATA_DIR = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT_DIR = DATA_DIR / "solution" / "outputs"
SUB_DIR = DATA_DIR / "solution" / "submissions"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUB_DIR.mkdir(parents=True, exist_ok=True)

ID_RE = re.compile(r"^ID_(TR|VL|TS)_(.+)_([0-9A-F]{8})$")


def parse_hash(s: str) -> str | None:
    m = ID_RE.match(s)
    return m.group(3) if m else None


def encode(model: SentenceTransformer, texts: list[str], batch_size: int = 256) -> np.ndarray:
    return model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)


def retrieve(
    train: pd.DataFrame,
    queries: pd.DataFrame,
    model: SentenceTransformer,
    *,
    scope: str = "per_lang",
    hash_bias: float = 0.0,
    batch_size: int = 256,
) -> pd.DataFrame:
    """Returns DataFrame [ID, subset, pred, top1_sim] aligned to queries order."""
    print(f"  encoding {len(train)} train inputs ...")
    t0 = time.time()
    train_emb = encode(model, train["input"].astype(str).tolist(), batch_size=batch_size)
    print(f"    {time.time() - t0:.1f}s, shape={train_emb.shape}")

    print(f"  encoding {len(queries)} query inputs ...")
    t0 = time.time()
    q_emb = encode(model, queries["input"].astype(str).tolist(), batch_size=batch_size)
    print(f"    {time.time() - t0:.1f}s")

    train_subset = train["subset"].values
    train_outputs = train["output"].astype(str).values
    train_hashes = np.array([parse_hash(x) or "" for x in train["ID"].astype(str).values])

    out = pd.DataFrame(
        {
            "ID": queries["ID"].values,
            "subset": queries["subset"].values,
            "pred": "",
            "top1_sim": 0.0,
        }
    )
    out["pred"] = out["pred"].astype(object)

    q_subset = queries["subset"].values
    q_hashes = np.array([parse_hash(x) or "" for x in queries["ID"].astype(str).values])

    # For per-lang scope, build per-language indices once.
    if scope == "per_lang":
        lang_to_idx: dict[str, np.ndarray] = {}
        for lang in np.unique(train_subset):
            lang_to_idx[lang] = np.where(train_subset == lang)[0]

    # Compute on GPU for speed (chunked queries).
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_t = torch.from_numpy(train_emb).to(device)

    for start in range(0, len(queries), 512):
        end = min(start + 512, len(queries))
        q_chunk = torch.from_numpy(q_emb[start:end]).to(device)
        # full sims (n_queries_chunk x n_train)
        sims = (q_chunk @ train_t.T).cpu().numpy()  # cosine since both normalized

        for i in range(start, end):
            sim_row = sims[i - start].copy()
            # scope filter
            if scope == "per_lang":
                mask = np.zeros(len(train_subset), dtype=bool)
                mask[lang_to_idx.get(q_subset[i], np.array([], dtype=int))] = True
                if not mask.any():
                    # fallback: no train of this language → keep all
                    mask = np.ones(len(train_subset), dtype=bool)
                sim_row = np.where(mask, sim_row, -np.inf)
            # hash bias
            if hash_bias != 0.0:
                hb = (train_hashes == q_hashes[i]).astype(np.float32) * hash_bias
                sim_row = sim_row + hb

            j = int(np.argmax(sim_row))
            out.loc[i, "pred"] = train_outputs[j]
            out.loc[i, "top1_sim"] = float(sims[i - start, j])  # raw cosine (no bias)

    return out


def to_submission(out: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ID": out["ID"].values,
            "TargetRLF1": out["pred"].values,
            "TargetR1F1": out["pred"].values,
            "TargetLLM": out["pred"].values,
        }
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sentence-transformers/LaBSE")
    ap.add_argument("--scope", default="per_lang", choices=["per_lang", "global"])
    ap.add_argument("--hash-bias", type=float, default=0.0,
                    help="add this to cosine for train rows whose ID hash matches query hash")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--skip-test", action="store_true")
    args = ap.parse_args()

    if args.tag is None:
        slug = args.model.split("/")[-1].lower().replace("-", "_")
        args.tag = f"emb_{slug}_{args.scope}"
        if args.hash_bias:
            args.tag += f"_hb{args.hash_bias:g}"

    train = pd.read_csv(DATA_DIR / "Train.csv")
    val = pd.read_csv(DATA_DIR / "Val.csv")
    test = pd.read_csv(DATA_DIR / "Test.csv")

    print(f"\n=== Embedding retrieval :: model={args.model}  scope={args.scope}  hash_bias={args.hash_bias} ===")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    model = SentenceTransformer(args.model, device=device)

    print("\n[VAL]")
    val_out = retrieve(train, val, model, scope=args.scope, hash_bias=args.hash_bias,
                       batch_size=args.batch_size)
    print("\nVAL ROUGE:")
    rep = evaluate(val, val_out["pred"].tolist())
    print(rep)
    val_out.to_csv(OUT_DIR / f"val_pred_{args.tag}.csv", index=False)
    rep.per_lang.to_csv(OUT_DIR / f"val_score_{args.tag}.csv", index=False)
    with open(OUT_DIR / f"val_score_{args.tag}.txt", "w") as f:
        f.write(str(rep) + "\n")

    if args.skip_test:
        return

    print("\n[TEST]")
    test_out = retrieve(train, test, model, scope=args.scope, hash_bias=args.hash_bias,
                        batch_size=args.batch_size)
    sub = to_submission(test_out)
    sub_path = SUB_DIR / f"submission_{args.tag}.csv"
    sub.to_csv(sub_path, index=False)
    print(f"\nWrote submission: {sub_path}  rows={len(sub)}")

    sample = pd.read_csv(DATA_DIR / "SampleSubmission.csv")
    assert len(sub) == len(sample)
    assert set(sub["ID"]) == set(sample["ID"])
    assert list(sub.columns) == list(sample.columns)
    print("Submission shape matches SampleSubmission.csv ✓")


if __name__ == "__main__":
    main()
