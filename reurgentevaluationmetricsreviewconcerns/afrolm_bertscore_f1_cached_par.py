# -*- coding: utf-8 -*-

import csv
import sys
import os
import torch
import torch.nn.functional as F
from transformers import XLMRobertaModel, XLMRobertaTokenizer
import warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
MODEL_NAME   = "bonadossou/afrolm_active_learning"
BATCH_SIZE   = 32          # increased from 16 — safe on most GPUs
MAX_LENGTH   = 256
MAX_WORKERS  = 4           # parallel embedding workers (CPU-bound preprocessing)

HF_CACHE_DIR = os.environ.get(
    "HF_CACHE_DIR",
    str(Path.home() / ".cache" / "hf_models")
)


# ─────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────
def load_model():
    print(f"\nUsing cache dir: {HF_CACHE_DIR}")

    try:
        print("Trying local cache...")
        tokenizer = XLMRobertaTokenizer.from_pretrained(
            MODEL_NAME, cache_dir=HF_CACHE_DIR, local_files_only=True
        )
        model = XLMRobertaModel.from_pretrained(
            MODEL_NAME, cache_dir=HF_CACHE_DIR, local_files_only=True
        )
        print("Loaded from local cache ✅")

    except Exception as e:
        print(f"Local cache failed — downloading model... (reason: {e})")
        tokenizer = XLMRobertaTokenizer.from_pretrained(
            MODEL_NAME, cache_dir=HF_CACHE_DIR
        )
        model = XLMRobertaModel.from_pretrained(
            MODEL_NAME, cache_dir=HF_CACHE_DIR
        )
        print("Model downloaded and cached ✅")

    try:
        print(f"Model name_or_path: {model.name_or_path}")
    except Exception:
        pass

    print("\nCache directory contents:")
    for root, dirs, files in os.walk(HF_CACHE_DIR):
        if "config.json" in files:
            print(f"  Model config found at: {root}")
            break

    tokenizer.model_max_length = MAX_LENGTH
    model.eval()

    return tokenizer, model


print("Loading AfroLM model...")
tokenizer, model = load_model()


# ─────────────────────────────────────────────────────────────
# EXCEPTIONS
# ─────────────────────────────────────────────────────────────
class MissingValueError(Exception):
    pass


# ─────────────────────────────────────────────────────────────
# TEXT CLEANING
# ─────────────────────────────────────────────────────────────
def clean_text(x):
    if not isinstance(x, str):
        return "empty"
    x = x.strip()
    return x if x else "empty"


# ─────────────────────────────────────────────────────────────
# COLUMN DETECTION
# ─────────────────────────────────────────────────────────────
def detect_text_column(row):
    for k, v in row.items():
        if k.lower() not in ["id", "row_id", "uid"] and isinstance(v, str):
            return k
    return list(row.keys())[0]


# ─────────────────────────────────────────────────────────────
# CSV READER
# ─────────────────────────────────────────────────────────────
def read_csv(path):
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            id_col   = next(iter(row.keys()))
            text_col = detect_text_column(row)
            yield row[id_col], row, text_col


# ─────────────────────────────────────────────────────────────
# EXTRACT PAIRS
# ─────────────────────────────────────────────────────────────
def extract_pair(ref_row, pred_row, text_col):
    ref  = clean_text(ref_row[text_col])
    pred = clean_text(pred_row[text_col])
    if not pred:
        raise MissingValueError("Empty prediction")
    return ref, pred


# ─────────────────────────────────────────────────────────────
# LOAD PAIRS
# ─────────────────────────────────────────────────────────────
def load_pairs(ref_path, pred_path):
    reference = {
        row_id: (row, text_col)
        for row_id, row, text_col in read_csv(ref_path)
    }
    results = {}

    for row_id, pred_row, _ in read_csv(pred_path):
        ref_data = reference.get(row_id)
        if ref_data:
            ref_row, ref_text_col = ref_data
            try:
                results[row_id] = extract_pair(ref_row, pred_row, ref_text_col)
            except MissingValueError:
                continue

    missing = set(reference.keys()) - set(results.keys())
    if missing:
        print(f"error: Missing entries {list(missing)[:5]}")
        sys.exit(1)

    return list(results.values())


# ─────────────────────────────────────────────────────────────
# DEVICE SELECTION
# ─────────────────────────────────────────────────────────────
def get_device():
    try:
        device = torch.device("cuda")
        torch.zeros(1).to(device)
        return device
    except Exception:
        print("⚠️  CUDA not available — using CPU")
        return torch.device("cpu")


# ─────────────────────────────────────────────────────────────
# SINGLE BATCH EMBEDDING
# ─────────────────────────────────────────────────────────────
def _embed_batch(batch, device):
    """
    Tokenise and embed a single batch of texts.
    Returns a CPU tensor of shape (len(batch), hidden_size).
    """
    encoded = tokenizer(
        batch,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
        return_attention_mask=True,
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}

    with torch.no_grad():
        outputs = model(**encoded)

    mask             = encoded["attention_mask"].unsqueeze(-1).float()
    token_embeddings = outputs.last_hidden_state
    summed           = (token_embeddings * mask).sum(dim=1)
    counts           = mask.sum(dim=1).clamp(min=1e-9)

    return (summed / counts).cpu()


# ─────────────────────────────────────────────────────────────
# PARALLEL EMBEDDING
# ─────────────────────────────────────────────────────────────
def embed_texts_parallel(texts, device):
    """
    Embed a list of texts in parallel across batches.
    Batches are submitted concurrently; results are reassembled in order.

    Note: GPU inference is serialised by PyTorch's internal CUDA stream,
    so parallelism here primarily accelerates CPU tokenisation pre-processing
    and overlaps data transfer with computation.
    """
    chunks      = [texts[i:i + BATCH_SIZE] for i in range(0, len(texts), BATCH_SIZE)]
    num_batches = len(chunks)
    results     = [None] * num_batches

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(_embed_batch, chunk, device): idx
            for idx, chunk in enumerate(chunks)
        }
        for future in as_completed(futures):
            idx          = futures[future]
            results[idx] = future.result()

    return torch.cat(results, dim=0)


# ─────────────────────────────────────────────────────────────
# SCORING
# ─────────────────────────────────────────────────────────────
def compute_score(pairs, device):
    """
    Embed references and predictions in parallel, then compute
    mean cosine similarity across all pairs.
    """
    model.to(device)

    references  = [r for r, _ in pairs]
    predictions = [p for _, p in pairs]

    print(f"  Embedding {len(references)} reference texts...",  file=sys.stderr)
    print(f"  Embedding {len(predictions)} prediction texts...", file=sys.stderr)

    # ── Embed references and predictions concurrently ─────────────
    with ThreadPoolExecutor(max_workers=2) as executor:
        future_ref  = executor.submit(embed_texts_parallel, references,  device)
        future_pred = executor.submit(embed_texts_parallel, predictions, device)
        ref_emb     = future_ref.result()
        pred_emb    = future_pred.result()

    scores = F.cosine_similarity(pred_emb, ref_emb, dim=-1).clamp(min=0.0)
    return float(scores.mean().item())


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    ref_path  = sys.argv[1]
    pred_path = sys.argv[2]

    print("\n── AfroLM BERTScore F1 ─────────────────────")

    pairs = load_pairs(ref_path, pred_path)

    if not pairs:
        print("0.0")
        return

    device = get_device()

    try:
        score = compute_score(pairs, device)
    except RuntimeError as e:
        if "CUDA" in str(e) and device.type == "cuda":
            print(f"⚠️  CUDA error ({e}) — retrying on CPU")
            device = torch.device("cpu")
            model.to(device)
            score = compute_score(pairs, device)
        else:
            raise

    print(f"\nFINAL SCORE: {score:.4f}")
    return score


if __name__ == "__main__":
    main()
