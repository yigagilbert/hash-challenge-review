#!/usr/bin/env python3
"""Fine-tune one run with Unsloth LoRA + TRL (single GPU).

    CUDA_VISIBLE_DEVICES=0 python main.py --config configs/qwen3_14b_k3.yaml \
        --dataset-jsonl out/train_k3.jsonl --out-dir out/adapters/qwen3_14b_k3

IMPORTANT: unsloth is imported before transformers/trl so its patches (chat
template + EOS handling) apply; otherwise the trainer rejects the EOS token at
start-up.
"""
from __future__ import annotations

import unsloth  # noqa: F401  # isort: skip  -- must be first

import argparse
from pathlib import Path

from config import RunConfig


def chat_text(tok, messages, add_generation_prompt):
    """Render with Qwen3.x reasoning off; fall back when the kwarg is unsupported."""
    try:
        return tok.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=add_generation_prompt,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=add_generation_prompt)


def stop_at(step):
    from transformers import TrainerCallback

    class _Stop(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            if step and state.global_step >= step:
                control.should_training_stop = True
            return control

    return _Stop()


def finetune(cfg: RunConfig, dataset_jsonl: Path, out_dir: Path) -> None:
    from unsloth import FastLanguageModel
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    t, i = cfg.train, cfg.infer
    model, tok = FastLanguageModel.from_pretrained(
        model_name=t.base_model, max_seq_length=t.max_seq_len,
        dtype=None, load_in_4bit=False)
    model = FastLanguageModel.get_peft_model(
        model, r=t.lora_rank, lora_alpha=t.lora_alpha, lora_dropout=t.lora_dropout,
        target_modules=list(t.target_modules), bias="none",
        use_gradient_checkpointing="unsloth", random_state=t.seed)

    ds = load_dataset("json", data_files=str(dataset_jsonl), split="train")
    ds = ds.map(lambda b: {"text": [chat_text(tok, m, False) for m in b["messages"]]},
                batched=True, remove_columns=ds.column_names)

    proc = getattr(tok, "tokenizer", tok)           # unwrap multimodal processor
    last = max(i.steps)                             # stop once the last-needed step is saved
    args = SFTConfig(
        output_dir=str(out_dir),
        per_device_train_batch_size=t.micro_batch,
        gradient_accumulation_steps=t.grad_accum,
        warmup_ratio=t.warmup_ratio, num_train_epochs=t.epochs,
        learning_rate=t.learning_rate, lr_scheduler_type=t.lr_scheduler,
        weight_decay=t.weight_decay, optim="adamw_torch_fused", logging_steps=10,
        save_strategy="steps", save_steps=t.save_every,
        save_total_limit=last // t.save_every + 2,
        seed=t.seed, dataset_text_field="text", max_length=t.max_seq_len,
        packing=False, report_to=[])
    trainer = SFTTrainer(model=model, processing_class=proc, train_dataset=ds,
                         args=args, callbacks=[stop_at(last)])
    trainer.train()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--dataset-jsonl", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    a = ap.parse_args()
    cfg = RunConfig.load(a.config)
    print(f"[main] fine-tuning {cfg.run_id}; stop at step {max(cfg.infer.steps)}")
    finetune(cfg, a.dataset_jsonl, a.out_dir)
    print(f"[main] done {cfg.run_id}")


if __name__ == "__main__":
    main()
