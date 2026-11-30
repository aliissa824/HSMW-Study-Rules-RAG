"""Retrieval metrics on a ranked list of section keys.

Labels are sections ("doc_id" + "§ 12"), not chunk ids. That way the labeled questions stay valid when
the chunk size changes, which is exactly the kind of experiment we want to run.
"""

import math
import random
from collections.abc import Sequence

Key = tuple[str, str]  # (doc_id, section_id)


def dedupe(keys: Sequence[Key]) -> list[Key]:
    """Several chunks of the same § count once, at the rank of the best one."""
    seen: set[Key] = set()
    out = []
    for k in keys:
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


def hit_at_k(ranked: Sequence[Key], relevant: set[Key], k: int) -> float:
    return 1.0 if any(key in relevant for key in ranked[:k]) else 0.0


def recall_at_k(ranked: Sequence[Key], relevant: set[Key], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def mrr_at_k(ranked: Sequence[Key], relevant: set[Key], k: int) -> float:
    for rank, key in enumerate(ranked[:k], start=1):
        if key in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[Key], relevant: set[Key], k: int) -> float:
    dcg = sum(1.0 / math.log2(rank + 1) for rank, key in enumerate(ranked[:k], start=1) if key in relevant)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def bootstrap_ci(values: Sequence[float], n_resamples: int = 2000, alpha: float = 0.05, seed: int = 42):
    """Percentile bootstrap confidence interval for the mean. With ~50-100 questions the
    interval is wide, and showing it keeps us honest about which differences are real."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(n_resamples))
    lo = means[int((alpha / 2) * n_resamples)]
    hi = means[min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))]
    return (lo, hi)
