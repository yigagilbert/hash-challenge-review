from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import click
import numpy as np
import pandas as pd


PRIOR_BLOCK_OPEN = "<priors>"
PRIOR_BLOCK_CLOSE = "</priors>"
RESPONSE_ANCHOR = "<response>"


@dataclass
class DemoSet:
    by_id: dict[str, list[tuple[str, str]]]


def _embed(model, texts: Iterable[str]) -> np.ndarray:
    from pipeline.retrieve import RETRIEVER_PROMPT
    payload = [RETRIEVER_PROMPT + str(t) for t in texts]
    return model.encode(payload, batch_size=32, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False)


def _gather_neighbours(pool: pd.DataFrame, queries: pd.DataFrame, encoder, k: int) -> DemoSet:
    out: dict[str, list[tuple[str, str]]] = {}
    for subset in sorted(queries["subset"].unique()):
        ps = pool[pool["subset"] == subset].reset_index(drop=True)
        qs = queries[queries["subset"] == subset].reset_index(drop=True)
        if ps.empty or qs.empty:
            continue
        pe = _embed(encoder, ps["input"])
        qe = _embed(encoder, qs["input"])
        sim = qe @ pe.T
        for i, qrow in qs.iterrows():
            sim[i, ps["ID"].eq(qrow["ID"]).to_numpy()] = -np.inf
            top = np.argsort(-sim[i])[:k]
            out[qrow["ID"]] = [
                (str(ps.iloc[int(j)]["input"]), str(ps.iloc[int(j)]["output"]))
                for j in top
            ]
    return DemoSet(by_id=out)


def render_priors(pairs: list[tuple[str, str]]) -> str:
    """LanAnh's prior-exemplar block.

    Format: <priors><exemplar id="i"><prior_q>...</prior_q><prior_a>...</prior_a>
    </exemplar>...</priors>. Always inserted directly BEFORE the <query> tag of
    the user turn produced by :func:`retrieve.compose_user_turn`.
    """
    chunks = []
    for idx, (q, a) in enumerate(pairs, start=1):
        chunks.append(
            f'<exemplar id="{idx}">\n'
            f'  <prior_q>{q}</prior_q>\n'
            f'  <prior_a>{a}</prior_a>\n'
            f'</exemplar>'
        )
    return f"{PRIOR_BLOCK_OPEN}\n" + "\n".join(chunks) + f"\n{PRIOR_BLOCK_CLOSE}"


def attach_priors(user_turn: str, pairs: list[tuple[str, str]]) -> str:
    """Insert the prior-block before the <query> tag (or response anchor as a fallback)."""
    block = render_priors(pairs)
    anchor = user_turn.find("<query>")
    if anchor < 0:
        anchor = user_turn.find(RESPONSE_ANCHOR)
    head = user_turn[:anchor].rstrip()
    tail = user_turn[anchor:]
    return f"{head}\n\n{block}\n\n{tail}"


def _persist_split(src: Path, dst: Path, demos: DemoSet) -> tuple[int, int]:
    n_ok = n_skip = 0
    with open(src) as fin, open(dst, "w") as fout:
        for line in fin:
            rec = json.loads(line)
            pairs = demos.by_id.get(rec["ID"])
            if pairs:
                rec["messages"][0]["content"] = attach_priors(
                    rec["messages"][0]["content"], pairs
                )
                n_ok += 1
            else:
                n_skip += 1
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return n_ok, n_skip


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


@click.command(help="Stage A.2 — attach prior exemplars to retrieval JSONLs.")
@click.option("--workspace", "ws_path", default="/srv/lananh", type=click.Path())
@click.option("--encoder", "encoder_path", default="/srv/lananh/models/afrie5")
@click.option("--n", "depth", type=int, required=True,
              help="number of priors to inject per row")
def cli(ws_path, encoder_path, depth):
    from sentence_transformers import SentenceTransformer

    ws = Path(ws_path)
    retrieval = ws / "data" / "retrieval"
    out_dir = ws / "data" / f"n{depth}"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_csv = pd.read_csv(ws / "data" / "Train.csv").reset_index(drop=True)
    val_csv = pd.read_csv(ws / "data" / "Val.csv").reset_index(drop=True)
    test_csv = pd.read_csv(ws / "data" / "Test.csv").reset_index(drop=True)
    pool = pd.concat([train_csv, val_csv], ignore_index=True)

    model = SentenceTransformer(encoder_path, device="cuda", trust_remote_code=True)
    click.echo(f"[demo_prep] encoder ready")

    pool_demos = _gather_neighbours(pool, pool, model, depth)
    test_demos = _gather_neighbours(pool, test_csv, model, depth)
    click.echo(f"[demo_prep] priors gathered (pool={len(pool_demos.by_id)}, "
               f"test={len(test_demos.by_id)})")

    train_src = retrieval / "train_with_contexts_n3.jsonl"
    test_src = retrieval / "test_with_contexts_n3.jsonl"

    train_out = out_dir / f"train_n{depth}.jsonl"
    test_out = out_dir / f"test_n{depth}.jsonl"

    a, b = _persist_split(train_src, train_out, pool_demos)
    click.echo(f"[demo_prep] train → {train_out} (with_priors={a}, fallback={b})")

    c, d = _persist_split(test_src, test_out, test_demos)
    click.echo(f"[demo_prep] test  → {test_out} (with_priors={c}, fallback={d})")

    _register_lf_dataset(out_dir, f"train_n{depth}")
    click.echo(f"[demo_prep] dataset_info.json updated with key train_n{depth}")


if __name__ == "__main__":
    cli()
