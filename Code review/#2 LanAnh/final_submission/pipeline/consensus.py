from __future__ import annotations

import csv
import hashlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import click
import numpy as np
import yaml


_PUNCT = re.compile(r"[\W_]+", flags=re.UNICODE)


@dataclass(frozen=True)
class PoolMember:
    stem: str
    csv_path: Path


def _shingle_grams(text: str, sizes: Iterable[int]) -> list[set[tuple[str, ...]]]:
    toks = [tok for tok in _PUNCT.split(text.lower()) if tok]
    result = []
    for k in sizes:
        if k <= 0 or len(toks) < k:
            result.append(set())
        else:
            result.append({tuple(toks[i:i + k]) for i in range(len(toks) - k + 1)})
    return result


def _f1_score(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    overlap = len(a & b)
    if overlap == 0:
        return 0.0
    p = overlap / len(b)
    r = overlap / len(a)
    return 2 * p * r / (p + r)


def _affinity_score(text_a: str, text_b: str, sizes: tuple[int, ...] = (1, 2)) -> float:
    grams_a = _shingle_grams(text_a, sizes)
    grams_b = _shingle_grams(text_b, sizes)
    return sum(_f1_score(ga, gb) for ga, gb in zip(grams_a, grams_b))


def _pairwise_matrix(candidates: list[str]) -> np.ndarray:
    n = len(candidates)
    mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            v = _affinity_score(candidates[j], candidates[i])
            mat[i, j] = v
            mat[j, i] = v
    return mat


def _agreement_winner(candidates: list[str]) -> int:
    if not candidates:
        return 0
    aff = _pairwise_matrix(candidates)
    return int(np.argmax(aff.sum(axis=1)))


def _collect_pool(ws: Path, member_stems: list[str]) -> Mapping[str, Mapping[str, str]]:
    table: dict[str, dict[str, str]] = {}
    pool_dir = ws / "predictions" / "_pool"
    pool_dir.mkdir(parents=True, exist_ok=True)

    for stem in member_stems:
        src = ws / "predictions" / stem / f"{stem}.csv"
        dst = pool_dir / f"{stem}.csv"
        if not dst.exists() and src.exists():
            dst.symlink_to(src)
        if not dst.exists():
            click.echo(f"  ! missing candidate CSV: {src}", err=True)
            sys.exit(2)
        with open(dst) as fh:
            reader = csv.DictReader(fh)
            target_col = "TargetRLF1" if "TargetRLF1" in reader.fieldnames else reader.fieldnames[1]
            table[stem] = {row["ID"]: str(row[target_col]) for row in reader}
        click.echo(f"  ✓ loaded {stem}.csv ({len(table[stem])} rows)")
    return table


@click.command(help="Stage D — Pairwise Agreement consensus over the candidate pool.")
@click.option("--config", "config_path", required=True, type=click.Path(exists=True))
@click.option("--workspace", "ws_path", default="/srv/lananh", type=click.Path())
@click.option("--out", "out_path", default=None, type=click.Path())
def cli(config_path, ws_path, out_path):
    pool_cfg = yaml.safe_load(open(config_path))
    members: list[str] = pool_cfg["pool"]
    click.echo(f"[D] Consensus across {len(members)} candidates")
    for stem in members:
        click.echo(f"     · {stem}")

    ws = Path(ws_path)
    table = _collect_pool(ws, members)

    sample_csv = ws / "data" / "SampleSubmission.csv"
    with open(sample_csv) as fh:
        sample = list(csv.DictReader(fh))
    fields = list(sample[0].keys())
    target_cols = [c for c in fields if c.startswith("Target")]

    winners: list[str] = []
    tally: list[int] = [0] * len(members)
    for i, row in enumerate(sample):
        if i and i % 500 == 0:
            click.echo(f"[D] row {i}/{len(sample)}")
        rid = row["ID"]
        cands = [table[stem].get(rid, "") for stem in members]
        idx = _agreement_winner(cands)
        tally[idx] += 1
        winners.append(cands[idx])

    out_csv = Path(out_path) if out_path else ws / "submission.csv"
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row, ans in zip(sample, winners):
            payload = {"ID": row["ID"]}
            for tc in target_cols:
                payload[tc] = ans
            writer.writerow(payload)

    md5 = hashlib.md5(open(out_csv, "rb").read()).hexdigest()
    click.echo("")
    click.echo("=" * 56)
    click.echo(f"output  : {out_csv}")
    click.echo(f"md5     : {md5}")
    click.echo("")
    click.echo("Pick distribution:")
    total = sum(tally)
    for stem, n in zip(members, tally):
        click.echo(f"  {stem:<50s} {n:>4} ({100.0 * n / max(total, 1):>5.1f}%)")


if __name__ == "__main__":
    cli()
