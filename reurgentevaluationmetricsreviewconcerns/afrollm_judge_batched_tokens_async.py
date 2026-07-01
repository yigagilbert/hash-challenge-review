# -*- coding: utf-8 -*-
"""afrollm_judge_batched_tokens_async.py

Script to compute the LLM Judge score using fully async API calls.
All batches are dispatched concurrently via AsyncOpenAI, bounded by a
semaphore to respect rate limits.

Usage:
  python afrollm_judge_batched_tokens_async.py reference.csv submission.csv .env
"""
import asyncio
import csv
import hashlib
import json
import os
import re
import sys
import time
import warnings

import numpy as np
import openai
from openai import AsyncOpenAI
from dotenv import load_dotenv

warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

JUDGE_MODEL        = "gpt-4o-mini"
JUDGE_MAX_TOKENS   = 1024
JUDGE_RETRIES      = 10
JUDGE_RETRY_DELAY  = 2.0
JUDGE_SCORE_MIN    = 1
JUDGE_SCORE_MAX    = 5
JUDGE_BATCH_SIZE   = 20
JUDGE_DEFAULT_ZERO = 0.0
JUDGE_CONCURRENCY  = 10
CACHE_FILE         = "llm_judge_cache.json"


# ──────────────────────────────────────────────────────────────────────────────
# Cache Utilities
# ──────────────────────────────────────────────────────────────────────────────

def compute_submission_hash(submission_path):
    sha256 = hashlib.sha256()
    with open(submission_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def load_cache(cache_file=CACHE_FILE):
    if not os.path.exists(cache_file):
        return {}
    try:
        with open(cache_file, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError):
        print(
            f"  warning: cache file '{cache_file}' could not be read. "
            "Starting with an empty cache.",
            file=sys.stderr,
        )
        return {}


def save_cache(cache, cache_file=CACHE_FILE):
    try:
        with open(cache_file, "w", encoding="utf-8") as fh:
            json.dump(cache, fh, indent=2, ensure_ascii=False)
    except OSError as exc:
        print(f"  warning: could not save cache to '{cache_file}': {exc}", file=sys.stderr)


def get_cached_result(submission_hash, cache):
    return cache.get(submission_hash, None)


def set_cached_result(submission_hash, submission_path, score, usage, cache):
    cache[submission_hash] = {
        "submission" : os.path.basename(submission_path),
        "score"      : score,
        "usage"      : usage,
        "timestamp"  : time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


# ──────────────────────────────────────────────────────────────────────────────
# LLM-as-a-Judge prompt
# ──────────────────────────────────────────────────────────────────────────────

_JUDGE_SYSTEM = """\
You are an expert multilingual medical evaluator specialising in sexual and \
reproductive health (SRH). You will be shown batched reference answers and \
predicted answers to health questions. Each pair may be written in any \
language (English, Luganda, Kiswahili, Akan, Amharic, or others).

For each item, evaluate the predicted answer on the following criteria:
  1. Factual accuracy         — Is the medical information correct?
  2. Completeness             — Does it cover the key points in the reference?
  3. Language appropriateness — Is it fluent and clear in the language used?

Respond with ONLY a JSON array and nothing else. Each element must be an object
in this exact format:
{"index": <integer>, "score": <integer 1-5>, "reason": "<one sentence>"}

The "index" must match the input item index exactly.

Scoring rubric:
  5 — Excellent: accurate, complete, and clearly expressed.
  4 — Good: mostly accurate and complete with minor gaps.
  3 — Adequate: partially correct or missing some key points.
  2 — Poor: significant inaccuracies or major omissions.
  1 — Very poor: incorrect, irrelevant, or incomprehensible.\
"""


# ──────────────────────────────────────────────────────────────────────────────
# Custom Exceptions
# ──────────────────────────────────────────────────────────────────────────────

class MissingValueError(Exception):
    """Raised when a prediction cell is empty or null."""
    pass


# ──────────────────────────────────────────────────────────────────────────────
# I/O Utilities
# ──────────────────────────────────────────────────────────────────────────────

def read_csv(path):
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
    reference_text  = next(iter(reference_dict.values()), "").strip()
    prediction_text = next(iter(prediction_dict.values()), "").strip()
    if not prediction_text:
        raise MissingValueError("Empty prediction encountered.")
    return reference_text, prediction_text


def load_row_pairs(reference_path, submission_path):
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
    for start in range(0, len(items), chunk_size):
        yield items[start:start + chunk_size]


def normalise_score(raw_score):
    clamped = max(JUDGE_SCORE_MIN, min(JUDGE_SCORE_MAX, float(raw_score)))
    return (clamped - JUDGE_SCORE_MIN) / (JUDGE_SCORE_MAX - JUDGE_SCORE_MIN)


def strip_code_fences(text):
    return re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()


def build_batch_user_message(pairs):
    items = [
        {"index": idx, "reference": ref, "prediction": pred}
        for idx, (ref, pred) in enumerate(pairs)
    ]
    return "Score the following items independently.\n\n" + json.dumps(items, ensure_ascii=False, indent=2)


def parse_batch_response(raw_text, expected_size):
    raw_text = strip_code_fences(raw_text)
    parsed   = json.loads(raw_text)

    if not isinstance(parsed, list):
        raise ValueError("Judge response must be a JSON array.")

    scores = [JUDGE_DEFAULT_ZERO] * expected_size

    for item in parsed:
        if not isinstance(item, dict):
            continue
        index = item.get("index")
        score = item.get("score")
        if not isinstance(index, int) or index < 0 or index >= expected_size:
            continue
        scores[index] = normalise_score(score)

    return scores


def extract_usage(response):
    usage = getattr(response, "usage", None)
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    return {
        "prompt_tokens"     : int(getattr(usage, "prompt_tokens",     0) or 0),
        "completion_tokens" : int(getattr(usage, "completion_tokens", 0) or 0),
        "total_tokens"      : int(getattr(usage, "total_tokens",      0) or 0),
    }


def unwrap_parsed_dict(parsed, batch_idx):
    """
    Unwrap a JSON object response into a list.
    Tries known wrapper keys first, then falls back to any list-valued key.
    """
    for key in ("results", "items", "scores", "data", "output"):
        if key in parsed:
            return parsed[key]

    list_values = [v for v in parsed.values() if isinstance(v, list)]
    if list_values:
        return list_values[0]

    print(
        f"  warning: batch {batch_idx} — unrecognised JSON structure: "
        f"{list(parsed.keys())}. Retrying...",
        file=sys.stderr,
    )
    raise ValueError(f"Unrecognised JSON object structure. Keys: {list(parsed.keys())}")


# ──────────────────────────────────────────────────────────────────────────────
# Async Judge
# ──────────────────────────────────────────────────────────────────────────────

async def _call_judge_batch_async(client, batch_idx, num_batches, pairs, semaphore):
    """
    Async version of _call_judge_batch.
    Bounded by a shared semaphore to respect OpenAI rate limits.
    Uses asyncio.sleep for non-blocking retries.
    Returns (batch_idx, scores, usage).
    """
    user_message = build_batch_user_message(pairs)

    async with semaphore:
        for attempt in range(1, JUDGE_RETRIES + 1):
            try:
                response = await client.chat.completions.create(
                    model           = JUDGE_MODEL,
                    max_tokens      = JUDGE_MAX_TOKENS,
                    messages        = [
                        {"role": "system", "content": _JUDGE_SYSTEM},
                        {"role": "user",   "content": user_message},
                    ],
                    response_format = {"type": "json_object"},
                )

                usage = extract_usage(response)

                # ── Guard: empty choices ───────────────────────────
                if not response.choices:
                    raise ValueError("Empty choices in API response.")

                # ── Guard: None content ────────────────────────────
                raw_content = response.choices[0].message.content
                if raw_content is None:
                    raise ValueError(
                        f"API returned None content. "
                        f"Finish reason: {response.choices[0].finish_reason!r}"
                    )

                raw_text = raw_content.strip()
                if not raw_text:
                    raise ValueError("API returned empty content string.")

                cleaned = strip_code_fences(raw_text)
                parsed  = json.loads(cleaned)

                # ── Unwrap dict response if needed ─────────────────
                if isinstance(parsed, dict):
                    unwrapped = unwrap_parsed_dict(parsed, batch_idx)
                    cleaned   = json.dumps(unwrapped, ensure_ascii=False)

                scores = parse_batch_response(cleaned, len(pairs))
                return batch_idx, scores, usage

            except (
                openai.APIError,
                json.JSONDecodeError,
                KeyError,
                TypeError,
                ValueError,
                AttributeError,
            ) as exc:
                if attempt < JUDGE_RETRIES:
                    wait = JUDGE_RETRY_DELAY * attempt
                    print(
                        f"  warning: batch {batch_idx}/{num_batches} attempt {attempt} failed "
                        f"({type(exc).__name__}: {exc}). Retrying in {wait:.1f}s...",
                        file=sys.stderr,
                    )
                    await asyncio.sleep(wait)
                else:
                    print(
                        f"  warning: batch {batch_idx}/{num_batches} failed after "
                        f"{JUDGE_RETRIES} attempts ({type(exc).__name__}: {exc}). "
                        "Defaulting to 0.",
                        file=sys.stderr,
                    )
                    return batch_idx, [JUDGE_DEFAULT_ZERO] * len(pairs), {
                        "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0
                    }


async def compute_llm_judge_async(pairs, client):
    """
    Dispatch all batches concurrently using asyncio.gather.
    All batches are in-flight simultaneously, bounded by JUDGE_CONCURRENCY.
    Returns (final_score, total_usage).
    """
    batches     = list(chunk_list(pairs, JUDGE_BATCH_SIZE))
    num_batches = len(batches)
    total       = len(pairs)
    semaphore   = asyncio.Semaphore(JUDGE_CONCURRENCY)

    print(
        f"\n── LLM Judge (async) — {total} rows | {num_batches} batches | "
        f"concurrency={JUDGE_CONCURRENCY} ────────────────",
        file=sys.stderr,
    )

    tasks   = [
        _call_judge_batch_async(client, idx + 1, num_batches, batch, semaphore)
        for idx, batch in enumerate(batches)
    ]
    results = await asyncio.gather(*tasks)
    results.sort(key=lambda x: x[0])

    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    all_scores  = []

    for batch_idx, batch_scores, batch_usage in results:
        all_scores.extend(batch_scores)
        total_usage["prompt_tokens"]     += batch_usage["prompt_tokens"]
        total_usage["completion_tokens"] += batch_usage["completion_tokens"]
        total_usage["total_tokens"]      += batch_usage["total_tokens"]

        batch_mean = float(np.mean(batch_scores)) if batch_scores else 0.0
        print(
            f"  [LLM Judge] batch {batch_idx}/{num_batches} → {batch_mean:.4f} "
            f"| prompt={batch_usage['prompt_tokens']} "
            f"| completion={batch_usage['completion_tokens']} "
            f"| total={batch_usage['total_tokens']}",
            file=sys.stderr,
        )

    final_score = float(np.mean(all_scores)) if all_scores else 0.0
    return final_score, total_usage


# ──────────────────────────────────────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────────────────────────────────────

async def score_llm_judge_async():
    reference_path  = sys.argv[1]
    submission_path = sys.argv[2]
    env_path        = sys.argv[3]

    submission_hash = compute_submission_hash(submission_path)
    cache           = load_cache()
    cached_result   = get_cached_result(submission_hash, cache)

    if cached_result is not None:
        cached_score = cached_result.get("score", 0.0)
        cached_usage = cached_result.get(
            "usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        )
        print(f"  [Cache] Already scored. Returning cached score: {cached_score:.4f}", file=sys.stderr)
        print(
            f"  [Cache] Token usage → prompt={cached_usage.get('prompt_tokens', 0)}, "
            f"completion={cached_usage.get('completion_tokens', 0)}, "
            f"total={cached_usage.get('total_tokens', 0)}",
            file=sys.stderr,
        )
        return cached_score, cached_usage

    load_dotenv(env_path)
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        print("error: OPENAI_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    client = AsyncOpenAI(api_key=api_key)
    pairs  = list(load_row_pairs(reference_path, submission_path))

    if not pairs:
        return 0.0, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    score, usage = await compute_llm_judge_async(pairs, client)

    set_cached_result(submission_hash, submission_path, score, usage, cache)
    save_cache(cache)

    print(f"\n  [Cache] Score saved: {score:.4f}", file=sys.stderr)
    print(
        f"  [Usage] Total → prompt={usage['prompt_tokens']}, "
        f"completion={usage['completion_tokens']}, "
        f"total={usage['total_tokens']}",
        file=sys.stderr,
    )

    return score, usage


if __name__ == "__main__":
    final_score, usage = asyncio.run(score_llm_judge_async())
    print(f"FINAL SCORE: {final_score:.4f}")
    print(
        f"TOKEN USAGE: prompt={usage['prompt_tokens']}, "
        f"completion={usage['completion_tokens']}, "
        f"total={usage['total_tokens']}"
    )
