#!/usr/bin/env python3
"""Greedy vLLM inference for every saved step of a run.

    CUDA_VISIBLE_DEVICES=0 python vllm_inference.py --config configs/qwen3_14b_k3.yaml \
        --adapters-root out/adapters/qwen3_14b_k3 --test-jsonl out/test_k3.jsonl \
        --pred-dir out/preds

Writes one prediction CSV per step: ``preds/<run_id>_s<step>.csv`` (``id,prediction``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from config import RunConfig
from prompt import format_prompt, system_prompt


def chat_text(tok, system, user):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--adapters-root", required=True, type=Path)
    ap.add_argument("--test-jsonl", required=True, type=Path)
    ap.add_argument("--pred-dir", required=True, type=Path)
    ap.add_argument("--tp-size", type=int, default=1)
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from transformers import AutoTokenizer

    cfg = RunConfig.load(a.config)
    i = cfg.infer
    rows = [json.loads(l) for l in a.test_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    tok = AutoTokenizer.from_pretrained(cfg.train.base_model, trust_remote_code=True)
    prompts = [
        chat_text(tok, system_prompt(r["subset"]),
                  format_prompt(r["question"], [tuple(x) for x in r.get("retrieved", [])]))
        for r in rows
    ]

    llm = LLM(model=cfg.train.base_model, tensor_parallel_size=a.tp_size,
              max_model_len=i.max_model_len, max_num_seqs=i.max_num_seqs,
              gpu_memory_utilization=i.gpu_mem_util, enable_lora=True,
              max_lora_rank=i.max_lora_rank, dtype="bfloat16", trust_remote_code=True)
    greedy = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=i.max_new_tokens,
                            stop=["<|im_end|>", "<end_of_turn>", "</s>"])

    a.pred_dir.mkdir(parents=True, exist_ok=True)
    for n, step in enumerate(i.steps, start=1):
        adapter = a.adapters_root / f"checkpoint-{step}"
        req = LoRARequest(f"lora_{n}", n, str(adapter))
        outs = llm.generate(prompts, greedy, lora_request=req)
        preds = [o.outputs[0].text.strip() for o in outs]
        fp = a.pred_dir / f"{cfg.run_id}_s{step}.csv"
        pd.DataFrame({"id": [r["id"] for r in rows], "prediction": preds}).to_csv(fp, index=False)
        print(f"[vllm] {cfg.run_id} step {step} -> {fp.name}")


if __name__ == "__main__":
    main()
