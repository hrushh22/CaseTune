"""Checks that nothing the model trains on gives away a reporting split."""

from __future__ import annotations

import re

from .schema import Unit

THRESHOLD = 0.6


def shingles(text: str, n: int = 5) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z]+|\d+", text.lower())
    return {tuple(words[i : i + n]) for i in range(max(1, len(words) - n + 1))}


def near_duplicates(train: list[Unit], other: list[Unit], threshold: float = THRESHOLD) -> list[tuple[str, str, float]]:
    """(train id, other id, Jaccard of word 5-grams) for every pair at or above the threshold."""
    index: dict[tuple[str, ...], list[int]] = {}
    grams = [shingles(u.text) for u in train]
    for i, g in enumerate(grams):
        for s in g:
            index.setdefault(s, []).append(i)
    found = []
    for u in other:
        mine = shingles(u.text)
        overlap: dict[int, int] = {}
        for s in mine:
            for i in index.get(s, ()):
                overlap[i] = overlap.get(i, 0) + 1
        for i, shared in overlap.items():
            score = shared / (len(mine) + len(grams[i]) - shared)
            if score >= threshold and len(mine) >= 3:  # one-line fields are too short to compare
                found.append((train[i].unit_id, u.unit_id, round(score, 3)))
    return found


def shared_names(train: list[Unit], other: list[Unit]) -> set[str]:
    """Person, provider and payer names that appear as gold values on both sides."""

    def names(units: list[Unit]) -> set[str]:
        return {i.value for u in units for i in u.gold if i.field.endswith("_name")}

    return names(train) & names(other)
