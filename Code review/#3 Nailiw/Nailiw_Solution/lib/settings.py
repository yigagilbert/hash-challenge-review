"""Typed configuration containers shared across stages."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml


@dataclass(slots=True, frozen=True)
class PathLayout:
    work_dir: Path
    data_dir: Path
    adapter_dir: Path
    output_dir: Path

    @classmethod
    def under(cls, root: str | Path) -> "PathLayout":
        root = Path(root)
        return cls(
            work_dir=root,
            data_dir=root / "data",
            adapter_dir=root / "adapters",
            output_dir=root / "outputs",
        )


@dataclass(slots=True, frozen=True)
class TrainKnobs:
    base_model: str
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    learning_rate: float
    epochs: float
    micro_batch: int
    grad_accum: int
    max_seq_len: int
    target_modules: tuple[str, ...]
    seed: int
    warmup_ratio: float
    weight_decay: float
    save_every_n_steps: int


@dataclass(slots=True, frozen=True)
class InferKnobs:
    max_lora_rank: int
    max_model_len: int
    max_num_seqs: int
    max_new_tokens: int
    gpu_memory_util: float
    swap_space_gib: int


@dataclass(slots=True)
class CandidateRecipe:
    """One row of recipes/<cand_id>.yaml as a typed object."""

    cand_id: str
    family: str             # "qwen35-27b" / "qwen36-27b" / "qwen35-9b" / "gemma3-27b"
    n_shots: int            # 0 / 5 / 7
    target_step: int        # peak checkpoint to use at inference
    train: TrainKnobs
    infer: InferKnobs
    extra: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_file(cls, path: str | Path) -> "CandidateRecipe":
        raw = yaml.safe_load(Path(path).read_text())
        train = TrainKnobs(
            base_model=raw["train"]["base_model"],
            lora_rank=raw["train"]["lora_rank"],
            lora_alpha=raw["train"]["lora_alpha"],
            lora_dropout=raw["train"]["lora_dropout"],
            learning_rate=raw["train"]["learning_rate"],
            epochs=raw["train"]["epochs"],
            micro_batch=raw["train"]["micro_batch"],
            grad_accum=raw["train"]["grad_accum"],
            max_seq_len=raw["train"]["max_seq_len"],
            target_modules=tuple(raw["train"]["target_modules"]),
            seed=raw["train"]["seed"],
            warmup_ratio=raw["train"]["warmup_ratio"],
            weight_decay=raw["train"]["weight_decay"],
            save_every_n_steps=raw["train"]["save_every_n_steps"],
        )
        infer = InferKnobs(
            max_lora_rank=raw["infer"]["max_lora_rank"],
            max_model_len=raw["infer"]["max_model_len"],
            max_num_seqs=raw["infer"]["max_num_seqs"],
            max_new_tokens=raw["infer"]["max_new_tokens"],
            gpu_memory_util=raw["infer"]["gpu_memory_util"],
            swap_space_gib=raw["infer"]["swap_space_gib"],
        )
        return cls(
            cand_id=raw["cand_id"],
            family=raw["family"],
            n_shots=int(raw["n_shots"]),
            target_step=int(raw["target_step"]),
            train=train,
            infer=infer,
            extra=raw.get("extra", {}),
        )
