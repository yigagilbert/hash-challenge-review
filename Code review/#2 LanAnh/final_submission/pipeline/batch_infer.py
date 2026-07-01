from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import click
import yaml


_GPU_MEMORY_UTILIZATION = 0.85  # hardcoded for LanAnh runs


@dataclass(frozen=True)
class GenSpec:
    base: Path
    adapter: Path
    test_jsonl: Path
    out_csv: Path
    max_model_len: int
    max_num_seqs: int
    max_new: int
    lora_rank: int


def _load_recipe(path: Path) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def _resolve(ws: Path, recipe: dict) -> GenSpec:
    runtime = recipe.get("runtime", {})
    return GenSpec(
        base=ws / "models" / "base" / recipe["base_model"],
        adapter=ws / "adapters" / recipe["id"] / f"checkpoint-{int(recipe['peak_step'])}",
        test_jsonl=ws / "data" / f"n{recipe['n_shots']}" / f"test_n{recipe['n_shots']}.jsonl",
        out_csv=ws / "predictions" / recipe["id"] / f"{recipe['id']}.csv",
        max_model_len=int(runtime.get("max_model_len", 8192)),
        max_num_seqs=int(runtime.get("max_num_seqs", 32)),
        max_new=int(runtime.get("max_new_tokens", 512)),
        lora_rank=int(recipe.get("lora_rank", 128)),
    )


def _read_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def _to_prompts(rows: list[dict], tokenizer) -> tuple[list[str], list[str]]:
    ids, prompts = [], []
    for r in rows:
        ids.append(r["ID"])
        prompts.append(
            tokenizer.apply_chat_template(
                r["messages"],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    return ids, prompts


def _emit_csv(predictions: dict[str, str], sample_csv: Path, out_csv: Path) -> None:
    with open(sample_csv) as fh:
        sample = list(csv.DictReader(fh))
    fields = list(sample[0].keys())
    target_cols = [c for c in fields if c.startswith("Target")]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in sample:
            ans = predictions.get(row["ID"], "")
            for tc in target_cols:
                row[tc] = ans
            writer.writerow(row)


@click.command(help="Stage C — vLLM batched generation for one recipe.")
@click.option("--recipe", "recipe_path", required=True, type=click.Path(exists=True))
@click.option("--workspace", "ws_path", default="/srv/lananh", type=click.Path())
@click.option("--gpu", "gpu_id", default="0")
def cli(recipe_path, ws_path, gpu_id):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    ws = Path(ws_path)
    recipe = _load_recipe(Path(recipe_path))
    spec = _resolve(ws, recipe)

    click.echo(f"[C] base    = {spec.base}")
    click.echo(f"[C] adapter = {spec.adapter}")
    click.echo(f"[C] test    = {spec.test_jsonl}")
    click.echo(f"[C] gen     = (max_len={spec.max_model_len}, max_seqs={spec.max_num_seqs}, "
               f"mem_util={_GPU_MEMORY_UTILIZATION}, rank={spec.lora_rank})")

    llm = LLM(
        model=str(spec.base),
        enable_lora=True,
        max_loras=1,
        max_lora_rank=spec.lora_rank,
        gpu_memory_utilization=_GPU_MEMORY_UTILIZATION,
        max_model_len=spec.max_model_len,
        max_num_seqs=spec.max_num_seqs,
        dtype="bfloat16",
        trust_remote_code=True,
    )

    rows = _read_jsonl(spec.test_jsonl)
    tokenizer = llm.get_tokenizer()
    ids, prompts = _to_prompts(rows, tokenizer)
    click.echo(f"[C] {len(prompts)} prompts rendered")

    sp = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=spec.max_new,
        repetition_penalty=1.0,
    )
    t0 = time.time()
    outputs = llm.generate(prompts, sp, lora_request=LoRARequest("la", 1, str(spec.adapter)))
    click.echo(f"[C] generation done in {(time.time() - t0) / 60:.1f} min")

    predictions = {rid: out.outputs[0].text for rid, out in zip(ids, outputs)}
    _emit_csv(predictions, ws / "data" / "SampleSubmission.csv", spec.out_csv)
    click.echo(f"[C] wrote {spec.out_csv}")


if __name__ == "__main__":
    cli()
