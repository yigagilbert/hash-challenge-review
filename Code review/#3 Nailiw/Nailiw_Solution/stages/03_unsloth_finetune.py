#!/usr/bin/env python3
"""Stage 03 — Unsloth LoRA fine-tune driven by a recipe YAML."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import typer
from rich.console import Console

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.settings import CandidateRecipe  # noqa: E402


app = typer.Typer(add_completion=False)
log = Console()


class LoraTrainer:
    """Encapsulates an Unsloth FastLanguageModel run."""

    def __init__(self, recipe: CandidateRecipe, dataset_path: Path, out_dir: Path) -> None:
        self.recipe = recipe
        self.dataset_path = dataset_path
        self.out_dir = out_dir

    def _load_model(self):
        from unsloth import FastLanguageModel  # local import

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.recipe.train.base_model,
            max_seq_length=self.recipe.train.max_seq_len,
            dtype=None,
            load_in_4bit=False,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=self.recipe.train.lora_rank,
            target_modules=list(self.recipe.train.target_modules),
            lora_alpha=self.recipe.train.lora_alpha,
            lora_dropout=self.recipe.train.lora_dropout,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=self.recipe.train.seed,
        )
        return model, tokenizer

    def _load_dataset(self, tokenizer):
        from datasets import load_dataset

        ds = load_dataset("json", data_files=str(self.dataset_path), split="train")

        def _format(batch):
            texts: list[str] = []
            for msgs in batch["messages"]:
                texts.append(
                    tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=False
                    )
                )
            return {"text": texts}

        return ds.map(_format, batched=True, remove_columns=ds.column_names)

    def run(self) -> Path:
        from trl import SFTConfig, SFTTrainer

        model, tokenizer = self._load_model()
        dataset = self._load_dataset(tokenizer)

        cfg = SFTConfig(
            output_dir=str(self.out_dir),
            per_device_train_batch_size=self.recipe.train.micro_batch,
            gradient_accumulation_steps=self.recipe.train.grad_accum,
            warmup_ratio=self.recipe.train.warmup_ratio,
            num_train_epochs=self.recipe.train.epochs,
            learning_rate=self.recipe.train.learning_rate,
            logging_steps=10,
            optim="adamw_torch_fused",
            weight_decay=self.recipe.train.weight_decay,
            lr_scheduler_type="cosine",
            seed=self.recipe.train.seed,
            save_strategy="steps",
            save_steps=self.recipe.train.save_every_n_steps,
            save_total_limit=20,
            dataset_text_field="text",
            max_seq_length=self.recipe.train.max_seq_len,
            packing=False,
            report_to=[],
        )

        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=dataset,
            args=cfg,
        )
        trainer.train()
        adapter_dir = self.out_dir / f"checkpoint-final"
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        return adapter_dir


@app.command()
def main(
    recipe_yaml: Path = typer.Option(...),
    dataset_jsonl: Path = typer.Option(...),
    out_dir: Path = typer.Option(...),
) -> None:
    recipe = CandidateRecipe.from_file(recipe_yaml)
    log.print(f"[bold]Stage 03[/bold] cand={recipe.cand_id} base={recipe.train.base_model}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "recipe.json").write_text(
        json.dumps({"cand_id": recipe.cand_id, "family": recipe.family, "n_shots": recipe.n_shots}, indent=2)
    )
    final_dir = LoraTrainer(recipe, dataset_jsonl, out_dir).run()
    log.print(f"[green]saved LoRA → {final_dir}[/green]")


if __name__ == "__main__":
    app()
