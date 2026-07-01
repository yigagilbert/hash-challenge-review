#!/usr/bin/env python3
"""Stage 04 — batched vLLM generation against a LoRA adapter."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import typer
from rich.console import Console

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.prompts import PromptBuilder, PromptBundle  # noqa: E402
from lib.retrieval import AfriE5Encoder, EncodedCorpus, TopKSelector  # noqa: E402
from lib.settings import CandidateRecipe  # noqa: E402


app = typer.Typer(add_completion=False)
log = Console()


class BatchGenerator:
    """Glue around vllm.LLM that knows how to load Nailiw's recipe."""

    def __init__(self, recipe: CandidateRecipe, adapter_dir: Path, tp_size: int) -> None:
        self.recipe = recipe
        self.adapter_dir = adapter_dir
        self.tp_size = tp_size

    def _build_engine(self):
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        engine = LLM(
            model=self.recipe.train.base_model,
            tensor_parallel_size=self.tp_size,
            max_model_len=self.recipe.infer.max_model_len,
            max_num_seqs=self.recipe.infer.max_num_seqs,
            gpu_memory_utilization=self.recipe.infer.gpu_memory_util,
            swap_space=self.recipe.infer.swap_space_gib,
            enable_lora=True,
            max_lora_rank=self.recipe.infer.max_lora_rank,
            trust_remote_code=True,
            dtype="bfloat16",
        )
        sampler = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            max_tokens=self.recipe.infer.max_new_tokens,
            stop=["<|im_end|>", "</s>"],
        )
        lora_req = LoRARequest("nailiw_lora", 1, str(self.adapter_dir))
        return engine, sampler, lora_req

    def render(self, test_rows: list[dict], exemplars_per_row: list[list[tuple[str, str]]]) -> list[str]:
        builder = PromptBuilder()
        prompts: list[str] = []
        for row, exemplars in zip(test_rows, exemplars_per_row):
            bundle = PromptBundle(
                question=row["question"],
                subset=row["subset"],
                sources=row["sources"],
                exemplars=exemplars,
            )
            prompts.append(bundle.as_user_turn())
        return prompts

    def generate(self, prompts: list[str]) -> list[str]:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(self.recipe.train.base_model, trust_remote_code=True)
        chat_inputs = [
            tok.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for p in prompts
        ]
        engine, sampler, lora_req = self._build_engine()
        outs = engine.generate(chat_inputs, sampler, lora_request=lora_req)
        return [o.outputs[0].text.strip() for o in outs]


def _load_test(test_jsonl: Path) -> list[dict]:
    rows: list[dict] = []
    for line in test_jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _gather_exemplars(
    test_rows: list[dict],
    pool_csv: Path,
    n_shots: int,
    encoder_id: str,
) -> list[list[tuple[str, str]]]:
    if n_shots == 0:
        return [[] for _ in test_rows]
    pool = pd.read_csv(pool_csv)
    enc = AfriE5Encoder(model_id=encoder_id)
    pool_vecs = enc.encode(pool["Question"].astype(str).tolist())
    selector = TopKSelector(
        corpus=EncodedCorpus(ids=pool.index.astype(str).tolist(), matrix=pool_vecs),
        subsets=pool["subset"].astype(str).tolist(),
    )
    q_vecs = enc.encode([r["question"] for r in test_rows])
    picks = selector.pick(q_vecs, k=n_shots, query_subsets=[r["subset"] for r in test_rows])
    return [
        [(str(pool.iloc[j]["Question"]), str(pool.iloc[j]["Answer"])) for j in idxs]
        for idxs in picks
    ]


@app.command()
def main(
    recipe_yaml: Path = typer.Option(...),
    adapter_dir: Path = typer.Option(...),
    test_jsonl: Path = typer.Option(..., help="Test rows: {id, question, subset, sources}"),
    pool_csv: Path = typer.Option(..., help="Train.csv used as exemplar pool"),
    out_csv: Path = typer.Option(..., help="Where to write id,prediction CSV"),
    tp_size: int = typer.Option(4),
    encoder_id: str = typer.Option("McGill-NLP/AfriE5-Large-instruct"),
) -> None:
    recipe = CandidateRecipe.from_file(recipe_yaml)
    log.print(f"[bold]Stage 04[/bold] generating with {recipe.cand_id}")
    rows = _load_test(test_jsonl)
    exemplars = _gather_exemplars(rows, pool_csv, recipe.n_shots, encoder_id)
    gen = BatchGenerator(recipe, adapter_dir, tp_size)
    prompts = gen.render(rows, exemplars)
    preds = gen.generate(prompts)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": [r["id"] for r in rows], "prediction": preds}).to_csv(out_csv, index=False)
    log.print(f"[green]wrote[/green] {out_csv}")


if __name__ == "__main__":
    app()
