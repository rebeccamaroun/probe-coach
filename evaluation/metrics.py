"""Metrics of the evaluation. Counts are kept next to every rate."""

import random
from collections.abc import Callable, Sequence
from typing import Any


def rate(hits: int, total: int) -> dict[str, Any]:
    return {"value": round(hits / total, 4) if total else None, "hits": hits, "total": total}


def precision_recall_f1(pairs: Sequence[tuple[set[str], set[str]]]) -> dict[str, Any]:
    """Micro-averaged over (expected, found) sets."""
    tp = sum(len(expected & found) for expected, found in pairs)
    fp = sum(len(found - expected) for expected, found in pairs)
    fn = sum(len(expected - found) for expected, found in pairs)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    values = {"precision": precision, "recall": recall, "f1": f1}
    rounded = {k: None if v is None else round(v, 4) for k, v in values.items()}
    return rounded | {"tp": tp, "fp": fp, "fn": fn}


def cohen_kappa(pairs: Sequence[tuple[bool, bool]]) -> float:
    """Agreement corrected for chance between annotations and grader."""
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    left, right = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    chance = left * right + (1 - left) * (1 - right)
    return round((observed - chance) / (1 - chance), 4) if chance < 1 else 1.0


def bootstrap_interval[T](
    items: Sequence[T],
    statistic: Callable[[Sequence[T]], float | None],
    *,
    samples: int = 2000,
    seed: int = 7,
) -> list[float]:
    """95% percentile interval obtained by resampling the items."""
    rng = random.Random(seed)
    draws = (statistic(rng.choices(items, k=len(items))) for _ in range(samples))
    values = sorted(value for value in draws if value is not None)
    return [round(values[int(q * (len(values) - 1))], 4) for q in (0.025, 0.975)]
