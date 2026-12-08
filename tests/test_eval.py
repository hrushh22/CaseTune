import json
import urllib.error
from email.message import Message
from pathlib import Path
from typing import Any

import pytest

from casetune import report
from casetune.api import Client
from casetune.gen.build import build_split
from casetune.prompt import answer, messages, pick_shots

UNITS = build_split("test-large", 4)


def test_prompt_shows_source_and_shots() -> None:
    shots = pick_shots(build_split("train", 5))
    assert len(shots) == 3 and any(not s.gold for s in shots)
    built = messages(UNITS[0], shots)
    assert [m["role"] for m in built] == ["system", *["user", "assistant"] * 3, "user"]
    assert UNITS[0].text in built[-1]["content"]


def test_score_table_and_gate(tmp_path: Path) -> None:
    perfect = {u.unit_id: {"completion": answer(u), "seconds": 1.0} for u in UNITS}
    silent = {u.unit_id: {"completion": "[]"} for u in UNITS}
    results = [report.score(UNITS, perfect, "gold"), report.score(UNITS, silent, "silent")]
    assert results[0]["metrics"]["grounded_f1"] == 1.0
    assert results[1]["metrics"]["grounded_f1"] == 0.0
    text = report.table(results, compare_to="silent")
    assert text.splitlines()[2].startswith("| gold") and "+1.000" in text
    (tmp_path / "test-large").mkdir()
    (tmp_path / "test-large" / "silent.json").write_text(json.dumps(results[1]))
    assert report.gate({"test-large/silent": {"grounded_f1": 0.5}, "_c": 1}, tmp_path)
    assert not report.gate({"test-large/silent": {"grounded_f1": 0.0}}, tmp_path)
    with pytest.raises(SystemExit):
        report.score(UNITS, {}, "missing")


def test_client_caches_and_retries(tmp_path: Path) -> None:
    calls: list[int] = []

    def transport(url: str, headers: dict[str, str], body: bytes) -> dict[str, Any]:
        calls.append(1)
        if len(calls) == 1:
            hdrs = Message()
            hdrs["retry-after"] = "0.01"
            raise urllib.error.HTTPError(url, 429, "slow down", hdrs, None)
        return {"choices": [{"message": {"content": "[]"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 1}}

    client = Client("http://x/v1", "m", tmp_path, transport=transport)
    assert client.complete(UNITS[0], [])["completion"] == "[]"
    assert client.complete(UNITS[0], [])["completion"] == "[]"
    assert len(calls) == 2


def test_subset_scores_are_kept_apart() -> None:
    first = report.subset(UNITS, 2)
    assert {u.case_id for u in first} == {u.case_id for u in UNITS[: len(first)]}
    assert first[0].split == "test-large@2" and UNITS[0].split == "test-large"
