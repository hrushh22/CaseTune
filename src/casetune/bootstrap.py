"""Paired bootstrap over cases (pages of one case are correlated, so the case is the resampling unit)."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass

from .metrics import summarize


@dataclass(frozen=True)
class Difference:
    metric: str
    difference: float
    low: float
    high: float

    @property
    def significant(self) -> bool:
        return self.low > 0 or self.high < 0


def _total(counts: list[Counter[str]]) -> Counter[str]:
    total: Counter[str] = Counter()
    for c in counts:
        total.update(c)
    return total


def paired_difference(
    a: dict[str, Counter[str]], b: dict[str, Counter[str]], metric: str, resamples: int = 10_000, seed: int = 0
) -> Difference:
    """95% interval of metric(a) - metric(b); a and b map case id to summed counts."""
    if a.keys() != b.keys():
        raise ValueError("systems were scored on different cases")
    cases = sorted(a)
    rng = random.Random(seed)

    def diff(sample: list[str]) -> float:
        return summarize(_total([a[k] for k in sample]))[metric] - summarize(_total([b[k] for k in sample]))[metric]

    draws = sorted(diff(rng.choices(cases, k=len(cases))) for _ in range(resamples))
    return Difference(metric, diff(cases), draws[int(0.025 * resamples)], draws[int(0.975 * resamples) - 1])
