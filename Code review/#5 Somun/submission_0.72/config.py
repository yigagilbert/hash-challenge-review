"""Run configuration.

One YAML in ``configs/`` describes a single fine-tuning *run*. A run can produce
predictions from more than one saved step (``infer.steps``) — that is how the
Qwen3.5-27B run contributes two of the four prediction sets.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True, slots=True)
class TrainCfg:
    base_model: str
    n_shots: int
    max_seq_len: int
    lora_rank: int = 64
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    learning_rate: float = 2.0e-4
    epochs: float = 3.0
    micro_batch: int = 2
    grad_accum: int = 8
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    lr_scheduler: str = "cosine"
    save_every: int = 100
    seed: int = 17
    target_modules: tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    )


@dataclass(frozen=True, slots=True)
class InferCfg:
    steps: tuple[int, ...]                 # saved steps to generate predictions from
    max_model_len: int = 8192
    max_new_tokens: int = 512
    max_num_seqs: int = 64
    gpu_mem_util: float = 0.90
    max_lora_rank: int = 64


@dataclass(frozen=True, slots=True)
class RunConfig:
    run_id: str
    train: TrainCfg
    infer: InferCfg

    @classmethod
    def load(cls, path: str | Path) -> "RunConfig":
        raw = yaml.safe_load(Path(path).read_text())
        t, i = raw["train"], raw["infer"]
        tkw = {k: t[k] for k in (
            "lora_rank", "lora_alpha", "lora_dropout", "learning_rate",
            "epochs", "micro_batch", "grad_accum", "warmup_ratio",
            "weight_decay", "lr_scheduler", "save_every", "seed",
        ) if k in t}
        if "target_modules" in t:                     # else use the dataclass default
            tkw["target_modules"] = tuple(t["target_modules"])
        train = TrainCfg(
            base_model=t["base_model"], n_shots=int(t["n_shots"]),
            max_seq_len=int(t["max_seq_len"]), **tkw,
        )
        infer = InferCfg(
            steps=tuple(int(s) for s in i["steps"]),
            **{k: i[k] for k in (
                "max_model_len", "max_new_tokens", "max_num_seqs",
                "gpu_mem_util", "max_lora_rank",
            ) if k in i},
        )
        return cls(run_id=raw["run_id"], train=train, infer=infer)
