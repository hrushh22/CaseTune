"""The one prompt used for training, evaluation and serving."""

from __future__ import annotations

import json

from .schema import FIELDS, Unit

_FIELD_LINES = "\n".join(f"- {name}: {meaning}" for name, (_, meaning) in FIELDS.items())

SYSTEM = f"""You read one source from a personal-injury case file and list the facts it states.

Reply with a JSON list and nothing else. Each element has:
  "field": one of the fields below
  "value": dates as YYYY-MM-DD, money as digits with two decimals, other values as written
  "quote": the exact words from the source that state the value, at most 40 words
  "source_id" and "page": copied from the source header

Fields:
{_FIELD_LINES}

List each distinct value once. Extract only what the source states. Dates of birth, letter dates, future
appointments, fees, estimates and other amounts that match no field are not facts. If there is nothing, reply []."""


def user_message(unit: Unit) -> str:
    return f"source_id: {unit.source_id}\npage: {json.dumps(unit.page)}\nkind: {unit.source_type}\n\n{unit.text}"


def answer(unit: Unit) -> str:
    return json.dumps([i.to_dict() for i in unit.gold], ensure_ascii=False, separators=(",", ":"))


def messages(unit: Unit, shots: list[Unit] | None = None) -> list[dict[str, str]]:
    out = [{"role": "system", "content": SYSTEM}]
    for shot in shots or []:
        out.append({"role": "user", "content": user_message(shot)})
        out.append({"role": "assistant", "content": answer(shot)})
    out.append({"role": "user", "content": user_message(unit)})
    return out


def pick_shots(train: list[Unit], n: int = 3) -> list[Unit]:
    """Fixed few-shot examples: fact-rich sources of different kinds, plus one with nothing to find."""
    chosen: list[Unit] = []
    for unit in sorted(train, key=lambda u: (u.unit_id.split("/")[0], -len(u.gold))):
        kind = unit.unit_id.rsplit("-", 1)[-1]
        if 2 <= len(unit.gold) <= 5 and all(kind != c.unit_id.rsplit("-", 1)[-1] for c in chosen):
            chosen.append(unit)
        if len(chosen) == n - 1:
            break
    empty = next((u for u in train if not u.gold), None)
    return [*chosen, empty] if empty else chosen
