from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import click
import yaml


def _register_lf_dataset(dataset_dir: Path, name: str) -> None:
    info_path = dataset_dir / "dataset_info.json"
    info = json.load(open(info_path)) if info_path.exists() else {}
    info[name] = {
        "file_name": f"{name}.jsonl",
        "formatting": "sharegpt",
        "columns": {"messages": "messages"},
        "tags": {
            "role_tag": "role",
            "content_tag": "content",
            "user_tag": "user",
            "assistant_tag": "assistant",
        },
    }
    with open(info_path, "w") as fh:
        json.dump(info, fh, indent=2)


@click.command(help="Stage B — LlamaFactory LoRA SFT for one merged config YAML.")
@click.option("--config", "config_path", required=True, type=click.Path(exists=True))
@click.option("--workspace", "ws_path", default="/srv/lananh", type=click.Path())
@click.option("--nproc_per_node", type=int, default=8)
def cli(config_path, ws_path, nproc_per_node):
    config_path = Path(config_path)
    bundle = yaml.safe_load(open(config_path))
    train_cfg = bundle["train"]

    dataset_dir = Path(train_cfg["dataset_dir"])
    dataset_name = train_cfg["dataset"]
    train_jsonl = dataset_dir / f"{dataset_name}.jsonl"
    if not train_jsonl.exists():
        sys.exit(f"missing training file: {train_jsonl}")
    _register_lf_dataset(dataset_dir, dataset_name)

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tf:
        yaml.safe_dump(train_cfg, tf, sort_keys=False)
        lf_yaml = tf.name
    click.echo(f"[B] wrote LF config to {lf_yaml}")

    env = dict(os.environ)
    env["FORCE_TORCHRUN"] = "1"
    env["NNODES"] = "1"
    env["NPROC_PER_NODE"] = str(nproc_per_node)
    env.setdefault("CUDA_VISIBLE_DEVICES",
                   ",".join(str(i) for i in range(nproc_per_node)))
    env.setdefault("HF_DATASETS_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")

    click.echo(f"[B] llamafactory-cli train {lf_yaml}")
    rc = subprocess.call(["llamafactory-cli", "train", lf_yaml], env=env)
    if rc != 0:
        sys.exit(f"llamafactory-cli exited with {rc}")
    click.echo(f"[B] DONE — adapter saved to {train_cfg['output_dir']}")


if __name__ == "__main__":
    cli()
