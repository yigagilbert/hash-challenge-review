"""QLoRA SFT of Aya-Expanse-8B on the Zindi multilingual health QA train set.

Defaults are tuned for a single 32GB GPU (RTX 5090 / A100 40GB).

Smoke test (50 steps, 100 rows, 1 epoch):
    python3 train_qlora.py --smoke

Full run:
    python3 train_qlora.py --epochs 3
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    set_seed,
)
from trl import SFTConfig, SFTTrainer

DATA_DIR = Path("/home/davidlow/Documents/multilingual-health-question-answering")
SFT_DIR = DATA_DIR / "solution" / "outputs" / "sft_data"
ADAPTERS_DIR = DATA_DIR / "solution" / "outputs" / "adapters"
ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="CohereLabs/aya-expanse-8b")
    p.add_argument("--run-name", default="aya_expanse_8b_qlora_v1")
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--max-seq-length", type=int, default=1536)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true",
                   help="Tiny run: 100 train rows, 50 max steps, no eval.")
    p.add_argument("--eval-rows", type=int, default=512,
                   help="Subsample Val for in-training eval (full val is too slow).")
    p.add_argument("--gradient-checkpointing", action="store_true", default=True)
    p.add_argument("--train-file", default="train.jsonl",
                   help="Filename in solution/outputs/sft_data/ (default: train.jsonl).")
    p.add_argument("--val-file", default="val.jsonl")
    return p.parse_args()


def make_random_subset(ds, n: int, seed: int):
    return ds.shuffle(seed=seed).select(range(min(n, len(ds))))


def build_model_and_tokenizer(args):
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if "gemma-3" in args.model.lower():
        # gemma-3-12b is multimodal: load the conditional-generation wrapper
        # (LoRA is restricted to the language model below) and use eager
        # attention for training-time correctness with Gemma's attention.
        from transformers import Gemma3ForConditionalGeneration
        model = Gemma3ForConditionalGeneration.from_pretrained(
            args.model,
            quantization_config=bnb,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="eager",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            quantization_config=bnb,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="sdpa",
        )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=args.gradient_checkpointing
    )
    return model, tok


def main() -> None:
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    set_seed(args.seed)

    train = load_dataset(
        "json", data_files=str(SFT_DIR / args.train_file), split="train"
    )
    val = load_dataset(
        "json", data_files=str(SFT_DIR / args.val_file), split="train"
    )
    print(f"  train rows: {len(train)}")
    print(f"  val rows:   {len(val)}")

    if args.smoke:
        train = make_random_subset(train, 100, args.seed)
        val = make_random_subset(val, 32, args.seed)
        args.epochs = 1.0
        max_steps = 50
        save_steps = 50
        eval_steps = 25
        logging_steps = 5
        print("  SMOKE TEST: 100 train, 32 val, max_steps=50")
    else:
        max_steps = -1
        save_steps = 500
        eval_steps = 500
        logging_steps = 25
        if args.eval_rows < len(val):
            val = make_random_subset(val, args.eval_rows, args.seed)
            print(f"  using eval subset of {len(val)} rows")

    model, tokenizer = build_model_and_tokenizer(args)

    # LoRA targets — all linear projections in the attention + MLP blocks.
    # For gemma-3 (multimodal) use a regex restricted to the language model so
    # LoRA does NOT attach to the SigLIP vision tower's q/k/v projections.
    if "gemma-3" in args.model.lower():
        target_modules = (r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|"
                          r"gate_proj|up_proj|down_proj)$")
    else:
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )

    out_dir = ADAPTERS_DIR / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    sft = SFTConfig(
        output_dir=str(out_dir),
        run_name=args.run_name,
        num_train_epochs=args.epochs,
        max_steps=max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.0,
        bf16=True,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_seq_length,
        packing=False,
        completion_only_loss=True,
        logging_steps=logging_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=2,
        eval_strategy="steps" if len(val) > 0 else "no",
        eval_steps=eval_steps,
        load_best_model_at_end=False,
        report_to="none",
        seed=args.seed,
        dataset_text_field="messages",
        dataset_kwargs={"skip_prepare_dataset": False},
        remove_unused_columns=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft,
        train_dataset=train,
        eval_dataset=val if len(val) > 0 else None,
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    print("\n=== Trainable parameters ===")
    trainer.model.print_trainable_parameters()

    print("\n=== Starting training ===")
    trainer.train()

    print("\n=== Saving adapter ===")
    trainer.save_model(str(out_dir / "final"))
    tokenizer.save_pretrained(str(out_dir / "final"))

    with open(out_dir / "run_args.json", "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"Saved adapter -> {out_dir / 'final'}")


if __name__ == "__main__":
    main()
