"""Generate predictions from the QLoRA-fine-tuned Aya model.

Loads base in 4-bit + adapter, runs batched generation over a JSONL file
(produced by data_prep.py) with per-language max_new_tokens budget, and
writes predictions to a CSV with columns [ID, subset, pred].

Example:
    # generate Val predictions with the v1 adapter
    python3 infer.py --adapter outputs/adapters/aya_expanse_8b_qlora_v1/final \
                     --input outputs/sft_data/val.jsonl --tag v1_val
    # generate Test predictions
    python3 infer.py --adapter outputs/adapters/aya_expanse_8b_qlora_v1/final \
                     --input outputs/sft_data/test.jsonl --tag v1_test
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

DATA_DIR = Path("/home/davidlow/Documents/multilingual-health-question-answering")
OUT_DIR = DATA_DIR / "solution" / "outputs"
SUB_DIR = DATA_DIR / "solution" / "submissions"
SUB_DIR.mkdir(parents=True, exist_ok=True)


def load_budget() -> dict[str, int]:
    """Map subset -> max_new_tokens.

    Prefer the BPE budget (`answer_length_budget_bpe.csv`) which contains a
    `max_new_tokens` column already tuned to 1.2x BPE p95. Fall back to the
    older whitespace budget (`answer_length_budget.csv`) for compatibility.
    The whitespace fallback drastically underbudgets non-Latin scripts —
    the BPE file is the right answer for Amharic/Akan/Luganda/Swahili.
    """
    bpe_csv = OUT_DIR / "sft_data" / "answer_length_budget_bpe.csv"
    if bpe_csv.exists():
        df = pd.read_csv(bpe_csv)
        return {r["subset"]: int(r["max_new_tokens"]) for _, r in df.iterrows()}
    budget_csv = OUT_DIR / "sft_data" / "answer_length_budget.csv"
    df = pd.read_csv(budget_csv)
    out: dict[str, int] = {}
    for _, r in df.iterrows():
        budget = max(64, min(int(r["p95_tokens"] * 1.4), 384))
        out[r["subset"]] = budget
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="CohereLabs/aya-expanse-8b")
    p.add_argument("--adapter", required=True, help="path to LoRA adapter dir")
    p.add_argument("--input", required=True, help="JSONL with chat messages")
    p.add_argument("--tag", required=True,
                   help="suffix for predictions filename")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-beams", type=int, default=4)
    p.add_argument("--length-penalty", type=float, default=1.0)
    p.add_argument("--repetition-penalty", type=float, default=1.05)
    p.add_argument("--no-repeat-ngram-size", type=int, default=3)
    p.add_argument("--limit", type=int, default=-1,
                   help="generate at most N examples (debug)")
    p.add_argument("--no-csv-submission", action="store_true",
                   help="skip writing the SampleSubmission-shaped CSV")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def build_user_prompt(messages: list[dict], tokenizer) -> str:
    """Strip the assistant turn and let the chat template add the assistant
    generation prefix via add_generation_prompt=True."""
    # Keep system + user only.
    no_assistant = [m for m in messages if m["role"] != "assistant"]
    return tokenizer.apply_chat_template(
        no_assistant, tokenize=False, add_generation_prompt=True
    )


def main() -> None:
    args = parse_args()

    rows = load_jsonl(Path(args.input))
    if args.limit > 0:
        rows = rows[: args.limit]
    print(f"Loaded {len(rows)} rows from {args.input}")

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print(f"Loading base model {args.base} (4-bit)...")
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
    print(f"Loading adapter {args.adapter}...")
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    budget = load_budget()
    print("Length budget per subset (max_new_tokens):", budget)

    # Group rows by subset so each batch shares a length budget and we can
    # keep the shorter Amharic batches small.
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
                prompts = [build_user_prompt(rows[i]["messages"], tok) for i in chunk]
                enc = tok(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=2048,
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
                # Strip the prompt portion to get only the new tokens.
                input_lens = enc["attention_mask"].sum(dim=1).tolist()
                for i, gid in enumerate(chunk):
                    new_tokens = out[i, enc["input_ids"].shape[1] :]
                    text = tok.decode(new_tokens, skip_special_tokens=True).strip()
                    preds[gid] = text
                if chunk_start % (args.batch_size * 10) == 0:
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

    if not args.no_csv_submission and "test" in args.input.lower():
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
        assert len(sub) == len(sample)
        assert set(sub["ID"]) == set(sample["ID"])
        assert list(sub.columns) == list(sample.columns)
        print(f"Wrote submission: {sub_path}  ✓ shape OK")


if __name__ == "__main__":
    main()
