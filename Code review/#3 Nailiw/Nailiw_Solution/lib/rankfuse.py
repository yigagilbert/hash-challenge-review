"""chrF-affinity Reciprocal Rank Fusion (RRF) ensemble.

For every row:

  1. Build an N×N affinity matrix with a chrF-style character n-gram F1
     (no token assumptions, so Amharic / Akan / Luganda all behave well).
  2. Sort candidates by total agreement mass to obtain a per-row ranking.
  3. Convert each rank into a Reciprocal-Rank-Fusion vote (1 / (k + rank)).
  4. The candidate with the largest RRF mass wins the row.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence


_CHRF_ORDER: tuple[int, ...] = (2, 3, 4, 5, 6)
_RRF_K: int = 60


@dataclass(slots=True, frozen=True)
class FusionResult:
    row_winners: list[int]      # candidate index chosen per row
    rrf_scores: list[list[float]]  # per row, per cand

    @property
    def picks_per_cand(self) -> Counter:
        return Counter(self.row_winners)


class CharNGramAffinity:
    """Character-n-gram F1 (chrF flavour), order-aggregated."""

    def __init__(self, orders: Sequence[int] = _CHRF_ORDER) -> None:
        self._orders = tuple(orders)

    @staticmethod
    def _grams(text: str, n: int) -> Counter:
        text = text.replace(" ", "▁")
        if len(text) < n:
            return Counter()
        return Counter(text[i : i + n] for i in range(len(text) - n + 1))

    def _order_f1(self, a: str, b: str, n: int) -> float:
        ga, gb = self._grams(a, n), self._grams(b, n)
        if not ga or not gb:
            return 0.0
        overlap = sum((ga & gb).values())
        if overlap == 0:
            return 0.0
        precision = overlap / sum(ga.values())
        recall = overlap / sum(gb.values())
        return 2.0 * precision * recall / (precision + recall)

    def score(self, a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        return sum(self._order_f1(a, b, n) for n in self._orders) / len(self._orders)


class RankFusion:
    """Reciprocal Rank Fusion driven by chrF affinity."""

    def __init__(
        self,
        affinity: CharNGramAffinity | None = None,
        rrf_k: int = _RRF_K,
    ) -> None:
        self._affinity = affinity or CharNGramAffinity()
        self._rrf_k = rrf_k

    def _row_winner(self, predictions: Sequence[str]) -> tuple[int, list[float]]:
        n = len(predictions)
        sims = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                s = self._affinity.score(predictions[i], predictions[j])
                sims[i][j] = sims[j][i] = s

        row_sums = [sum(row) for row in sims]
        order = sorted(range(n), key=lambda i: row_sums[i], reverse=True)
        rank_of = {cand: rank for rank, cand in enumerate(order)}

        rrf = [1.0 / (self._rrf_k + rank_of[i] + 1) for i in range(n)]
        winner = max(range(n), key=lambda i: rrf[i])
        return winner, rrf

    def fuse(self, predictions_per_row: Sequence[Sequence[str]]) -> FusionResult:
        winners: list[int] = []
        scores: list[list[float]] = []
        for preds in predictions_per_row:
            w, r = self._row_winner(preds)
            winners.append(w)
            scores.append(r)
        return FusionResult(row_winners=winners, rrf_scores=scores)
