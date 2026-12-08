import json
from collections import Counter

import pytest

from casetune import reward
from casetune.bootstrap import paired_difference
from casetune.metrics import parse_items, score_unit, summarize
from casetune.schema import Item, Unit
from casetune.values import find_amounts, find_dates, normalize, quote_supports, same_value

TEXT = """Harborline Mutual Insurance
Re: your insured. Date of loss: March 26, 2025. Claim number HM-22-104.
The bodily injury limit is $50,000 per person and $100,000 per accident.
Date of this letter: April 2, 2025."""

GOLD = [
    Item("insurer_name", "Harborline Mutual Insurance", "Harborline Mutual Insurance", "doc-1", 1),
    Item("incident_date", "2025-03-26", "Date of loss: March 26, 2025.", "doc-1", 1),
    Item("claim_number", "HM-22-104", "Claim number HM-22-104.", "doc-1", 1),
    Item("policy_limit", "50000.00", "The bodily injury limit is $50,000 per person", "doc-1", 1),
]
UNIT = Unit("u1", "c1", "test", "document", "doc-1", 1, TEXT, GOLD, "t")


def dump(items: list[Item]) -> str:
    return json.dumps([i.to_dict() for i in items])


def score(completion: str) -> float:
    return reward.total(reward.components(UNIT, completion))


@pytest.mark.parametrize("raw", ["2025-03-26", "3/26/2025", "03/26/25", "March 26, 2025", "26 Mar 2025"])
def test_date_formats_agree(raw: str) -> None:
    assert find_dates(raw) == ["2025-03-26"]


def test_money_and_names() -> None:
    assert find_amounts("billed $1,234.50 and 50,000 in 2025") == ["1234.50", "50000.00"]
    assert same_value("money", "$50,000", "50000.00")
    assert normalize("name", "Dr. Lena Varga, M.D.") == "lena varga"
    assert not same_value("text", "tear", "right shoulder superior labral tear")
    assert quote_supports("date", "2025-03-26", "Date of loss: March 26, 2025.")
    assert not quote_supports("money", "100000", "limit is $50,000 per person")


def test_perfect_answer() -> None:
    m = summarize(score_unit(UNIT, dump(GOLD)))
    assert m["grounded_f1"] == m["field_f1"] == m["citation_precision"] == m["money_exact"] == 1.0
    assert score(dump(GOLD)) == pytest.approx(1.0)


def test_right_value_wrong_quote_is_not_grounded() -> None:
    wrong = [Item(i.field, i.value, "Date of this letter: April 2, 2025.", "doc-1", 1) for i in GOLD]
    m = summarize(score_unit(UNIT, dump(wrong)))
    assert m["field_f1"] == 1.0
    assert m["grounded_f1"] == 0.0
    assert score(dump(wrong)) < score(dump(GOLD))


def test_wrong_source_is_not_cited() -> None:
    other = [Item(i.field, i.value, i.quote, "doc-2", 1) for i in GOLD]
    assert summarize(score_unit(UNIT, dump(other)))["citation_precision"] == 0.0


@pytest.mark.parametrize(
    "hack",
    [
        "not json",
        "[]",
        dump([Item(i.field, i.value, " ".join([TEXT] * 2), "doc-1", 1) for i in GOLD]),
        dump(GOLD[:1] * 20),
        dump([Item("demand_amount", "50000", GOLD[3].quote, "doc-1", 1)] * 4),
    ],
    ids=["garbage", "silence", "quote-everything", "duplicates", "invented"],
)
def test_reward_hacks_score_low(hack: str) -> None:
    assert score(hack) < 0.55 < score(dump(GOLD))


def test_silence_is_right_on_an_empty_source() -> None:
    empty = Unit("u2", "c1", "test", "note", "n-1", None, "Left a voicemail.", [], "t")
    assert reward.total(reward.components(empty, "[]")) == pytest.approx(1.0)


def test_unreadable_items_are_neutral() -> None:
    extra = Item("lien_amount", "10.00", "limit is $50,000", "doc-1", 1)
    unit = Unit("u3", "c1", "test", "document", "doc-1", 1, TEXT, GOLD, "t", unreadable=[extra])
    assert summarize(score_unit(unit, dump([*GOLD, extra])))["precision"] == 1.0


def test_ablation_ignores_grounding() -> None:
    wrong = [Item(i.field, i.value, "nowhere in this file", "doc-1", 1) for i in GOLD]
    parts = reward.components(UNIT, dump(wrong))
    assert reward.total(parts, reward.NO_GROUNDING) > reward.total(parts)


def test_parser_accepts_fences_and_think_blocks() -> None:
    assert parse_items("<think>\n</think>\n```json\n[]\n```") == []
    assert parse_items('{"field": 1}') is None


def test_paired_bootstrap() -> None:
    good = {f"c{i}": score_unit(UNIT, dump(GOLD)) for i in range(8)}
    bad = {f"c{i}": score_unit(UNIT, dump(GOLD[: 1 + i % 3])) for i in range(8)}
    d = paired_difference(good, bad, "grounded_f1", resamples=500)
    assert d.significant and d.low > 0
    assert not paired_difference(good, good, "grounded_f1", resamples=100).significant
    with pytest.raises(ValueError):
        paired_difference(good, {"x": Counter()}, "grounded_f1")
