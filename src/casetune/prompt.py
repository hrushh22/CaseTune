"""The one prompt used for training, evaluation and serving."""

from __future__ import annotations

import json

from .schema import TASKS, Unit

_INTRO = {
    "pi": "You read one source from a personal-injury case file and list the facts it states.",
    "contracts": "You read one page of a commercial contract and list the clauses and terms it states.",
    "receipts": "You read the text of one receipt and list the items and amounts it states.",
}
_EXTRA = {
    "pi": (
        "Dates of birth, letter dates, future appointments, fees, estimates and other amounts that match no field "
        "are not facts."
    ),
    "contracts": "For clauses, the value is the clause wording itself (its first 40 words if longer).",
    "receipts": "Copy prices as printed.",
}


def system(task: str) -> str:
    fields = "\n".join(f"- {name}: {meaning}" for name, (_, meaning) in TASKS[task].items())
    return f"""{_INTRO[task]}

Reply with a JSON list and nothing else. Each element has:
  "field": one of the fields below
  "value": dates as YYYY-MM-DD, money as digits with two decimals, other values as written
  "quote": the exact words from the source that state the value, at most 40 words
  "source_id" and "page": copied from the source header

Fields:
{fields}

List each distinct value once. Extract only what the source states. {_EXTRA[task]} If there is nothing, reply []."""


def user_message(unit: Unit) -> str:
    return user_text(unit.text, unit.source_id, unit.page, unit.source_type)


def user_text(text: str, source_id: str, page: int | None, kind: str) -> str:
    return f"source_id: {source_id}\npage: {json.dumps(page)}\nkind: {kind}\n\n{text}"


def request(
    task: str, text: str, source_id: str = "doc-1", page: int | None = 1, kind: str = "document"
) -> list[dict[str, str]]:
    """The messages for one source given as plain values, for callers without a Unit.

    task is "pi", "contracts" or "receipts"; kind is "document", "note", "communication" or "custom_field".
    """
    return [
        {"role": "system", "content": system(task)},
        {"role": "user", "content": user_text(text, source_id, page, kind)},
    ]


def answer(unit: Unit) -> str:
    return json.dumps([i.to_dict() for i in unit.gold], ensure_ascii=False, separators=(",", ":"))


def messages(unit: Unit, shots: list[Unit] | None = None) -> list[dict[str, str]]:
    out = [{"role": "system", "content": system(unit.task)}]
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
