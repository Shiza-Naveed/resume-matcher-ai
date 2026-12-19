"""Ranking metrics. ``labels`` are graded relevance (0-3) in ranked order, best first."""
from __future__ import annotations

import math
from typing import Sequence


def precision_at_k(labels: Sequence[int], k: int, relevant_from: int = 2) -> float:
    """Share of the top-k that are 'relevant' (label >= relevant_from)."""
    if k <= 0:
        raise ValueError("k must be positive")
    top = list(labels)[:k]
    return sum(1 for l in top if l >= relevant_from) / k


def dcg_at_k(labels: Sequence[int], k: int) -> float:
    return sum((2 ** l - 1) / math.log2(i + 2) for i, l in enumerate(list(labels)[:k]))


def ndcg_at_k(labels: Sequence[int], k: int) -> float:
    ideal = dcg_at_k(sorted(labels, reverse=True), k)
    return dcg_at_k(labels, k) / ideal if ideal > 0 else 0.0
