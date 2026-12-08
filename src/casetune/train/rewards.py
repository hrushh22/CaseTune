"""Adapts the reward to TRL: one function for the total, and one per component so each is logged."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from .. import reward
from ..schema import Unit

COMPONENTS = (*reward.WEIGHTS, *reward.PENALTIES)


def reward_functions(units: Mapping[str, Unit], weights: Mapping[str, float]) -> list[Callable[..., list[float]]]:
    """The first function is the optimized total; the rest are logged only (give them weight 0)."""

    def parts(completions: list[str], unit_id: list[str]) -> list[dict[str, float]]:
        return [reward.components(units[i], c) for c, i in zip(completions, unit_id, strict=True)]

    def total(completions: list[str], unit_id: list[str], **_: Any) -> list[float]:
        return [reward.total(p, weights) for p in parts(completions, unit_id)]

    def one(name: str) -> Callable[..., list[float]]:
        def f(completions: list[str], unit_id: list[str], **_: Any) -> list[float]:
            return [p[name] for p in parts(completions, unit_id)]

        f.__name__ = name
        return f

    return [total, *(one(name) for name in COMPONENTS)]
