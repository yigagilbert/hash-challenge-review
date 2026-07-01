# -*- coding: utf-8 -*-
"""rouge_l_f1_correct_cached.py

Script to compute the mean ROUGE-L F1 score with parallel batched scoring
and submission/result caching.

Usage:
  python rouge_l_f1_correct_cached.py reference.csv submission.csv
"""

import csv
import hashlib
import json
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from rouge_score import rouge_scorer

warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

BATCH_SIZE      = 64
MAX_WORKERS     = 8

SCORE_CACHE_DIR = os.environ.get(
    "SCORE_CACHE_DIR",
    str(Path.home() / ".cache" / "submission_score_cache")
)
CACHE_NAMESPACE = "rouge_1_f1_v1"


# ──────────────────────────────────────────────────────────────────────────────
# Custom Exceptions
# ──────────────────────────────────────────────────────────────────────────────

class MissingValueError(Exception):
    """Raised when a prediction cell is empty or null."""
    pass


class WhitespaceTokenizer:
    """Simple multilingual-safe tokenizer based on whitespace."""
    def tokenize(self, text):
        if text is None:
            return []
        return str(text).strip().split()


# ──────────────────────────────────────────────────────────────────────────────
# Cache Utilities
# ──────────────────────────────────────────────────────────────────────────────

def sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_cache_key(ref_path: str, pred_path: str) -> str:
    payload = {
        "namespace"       : CACHE_NAMESPACE,
        "metric"          : "rouge_1_f1",
        "reference_sha256": sha256_file(ref_path),
        "submission_sha256": sha256_file(pred_path),
        "tokenizer"       : "whitespace",
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def get_cache_path(cache_key: str) -> Path:
    cache_dir = Path(SCORE_CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{cache_key}.json"


def load_cached_score(ref_path: str, pred_path: str):
    cache_key  = build_cache_key(ref_path, pred_path)
    cache_path = get_cache_path(cache_key)

    if not cache_path.exists():
        return None, cache_key, cache_path

    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload, cache_key, cache_path
    except Exception:
        return None, cache_key, cache_path


def save_cached_score(cache_path: Path, payload: dict):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, cache_path)


# ──────────────────────────────────────────────────────────────────────────────
# I/O Utilities
# ──────────────────────────────────────────────────────────────────────────────

def read_csv(path):
    """Read a CSV file, yielding (id, values_dict) pairs."""
    try:
        with open(path, encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                id_key   = next(iter(row.keys()))
                id_value = row.pop(id_key)
                yield id_value, row
    except UnicodeDecodeError:
        print("error: unknown file type")
        sys.exit(1)


def score_row(reference_dict, prediction_dict):
    """Extract and validate text from a single reference/prediction row pair."""
    reference_text  = str(next(iter(reference_dict.values()), "")).strip()
    prediction_text = str(next(iter(prediction_dict.values()), "")).strip()

    if not prediction_text:
        raise MissingValueError("Empty prediction encountered.")

    return reference_text, prediction_text


def load_row_pairs(reference_path, submission_path):
    """Load and validate aligned (reference_text, prediction_text) pairs."""
    reference = {row_id: values for row_id, values in read_csv(reference_path)}
    result    = {}

    for row_id, prediction_dict in read_csv(submission_path):
        reference_dict = reference.get(row_id)
        if reference_dict:
            try:
                result[row_id] = score_row(reference_dict, prediction_dict)
            except MissingValueError:
                result.pop(row_id, None)

    missing_ids = list(reference.keys() - result.keys())

    if missing_ids:
        shown = missing_ids[:5]
        error = "Missing entries for IDs %s" % ", ".join(shown)
        if len(missing_ids) > 5:
            error += " and more"
        print("error: %s" % error)
        sys.exit(1)

    return list(result.values())


# ──────────────────────────────────────────────────────────────────────────────
# Batching Utilities
# ──────────────────────────────────────────────────────────────────────────────

def chunk_list(items, chunk_size):
    """Yield successive fixed-size chunks from a list."""
    for start in range(0, len(items), chunk_size):
        yield items[start:start + chunk_size]


# ──────────────────────────────────────────────────────────────────────────────
# ROUGE-1 F1
# ──────────────────────────────────────────────────────────────────────────────

def _score_batch(batch_idx, pairs):
    """
    Score a single batch of (reference, prediction) pairs.
    Each worker instantiates its own RougeScorer — rouge_scorer is not
    thread-safe when shared across threads.
    Returns (batch_idx, list of F1 scores).
    """
    scorer = rouge_scorer.RougeScorer(
        ["rougeL"],
        tokenizer=WhitespaceTokenizer(),
        use_stemmer=False,
    )
    scores = [
        scorer.score(ref, pred)["rougeL"].fmeasure
        for ref, pred in pairs
    ]
    return batch_idx, scores


def compute_rouge_L_f1(pairs):
    """
    Compute mean ROUGE-L F1 across all pairs using parallel batched scoring.
    Batches are scored concurrently and reassembled in the original order.
    """
    batches     = list(chunk_list(pairs, BATCH_SIZE))
    num_batches = len(batches)
    all_scores  = [None] * num_batches

    print(
        f"  Scoring {len(pairs)} pairs across {num_batches} batches "
        f"({MAX_WORKERS} workers)...",
        file=sys.stderr,
    )

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(_score_batch, idx, batch): idx
            for idx, batch in enumerate(batches)
        }
        for future in as_completed(futures):
            batch_idx, batch_scores = future.result()
            all_scores[batch_idx]   = batch_scores

    flat_scores = [s for batch in all_scores for s in batch]
    mean_score  = float(np.mean(flat_scores)) if flat_scores else 0.0

    print(
        f"  [ROUGE-1 F1] {len(pairs)} pairs → {mean_score:.4f}",
        file=sys.stderr,
    )

    return mean_score


# ──────────────────────────────────────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────────────────────────────────────

def rouge_L_f1(reference_path, submission_path):
    """Compute the ROUGE-L F1 score for the given reference and submission."""
    pairs = load_row_pairs(reference_path, submission_path)
    if not pairs:
        return 0.0

    print("\n── ROUGE-L F1 ───────────────────────────────", file=sys.stderr)
    return compute_rouge_1_f1(pairs)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) != 3:
        print("Usage: python rouge_1_f1_correct_cached.py reference.csv submission.csv")
        sys.exit(1)

    reference_path  = sys.argv[1]
    submission_path = sys.argv[2]

    # ── Cache check ───────────────────────────────────────────────
    print(f"Using score cache dir: {SCORE_CACHE_DIR}")
    cached_payload, cache_key, cache_path = load_cached_score(reference_path, submission_path)

    if cached_payload is not None:
        print("Score cache hit ✅")
        print(f"Cache key : {cache_key}")
        print(f"Cache file: {cache_path}")
        score = float(cached_payload["score"])
        print(f"\nFINAL SCORE: {score:.4f}")
        return score

    # ── No cache hit — proceed with scoring ───────────────────────
    print("Score cache miss — scoring submission...")
    print(f"Cache key : {cache_key}")
    print(f"Cache file: {cache_path}")

    t0    = time.time()
    score = rouge_l_f1(reference_path, submission_path)

    payload = {
        "cache_namespace"  : CACHE_NAMESPACE,
        "metric"           : "rouge_l_f1",
        "score"            : score,
        "reference_path"   : os.path.abspath(reference_path),
        "submission_path"  : os.path.abspath(submission_path),
        "reference_sha256" : sha256_file(reference_path),
        "submission_sha256": sha256_file(submission_path),
        "created_at_unix"  : time.time(),
        "elapsed_seconds"  : time.time() - t0,
        "tokenizer"        : "whitespace",
        "batch_size"       : BATCH_SIZE,
        "max_workers"      : MAX_WORKERS,
    }

    save_cached_score(cache_path, payload)
    print("Score cached ✅")
    print(f"\nFINAL SCORE: {score:.4f}")
    return score


if __name__ == "__main__":
    main()
