import pytest

from casetune import judge
from casetune.schema import Item, Unit


def test_kappa() -> None:
    assert judge.kappa([True, False, True], [True, False, True]) == 1.0
    assert judge.kappa([True, True, False, False], [True, False, True, False]) == 0.0
    with pytest.raises(ValueError):
        judge.kappa([], [])


def test_pairs_cover_text_fields_only_and_keep_verdicts_hidden() -> None:
    gold = [Item("diagnosis", "lumbar disc herniation", "q", "s", 1), Item("billed_amount", "10.00", "q", "s", 1)]
    unit = Unit("u", "c", "test-large", "record", "s", 1, "text", gold, "t", False)
    completion = (
        '[{"field":"diagnosis","value":"herniated lumbar disc","quote":"q","source_id":"s","page":1},'
        '{"field":"billed_amount","value":"11.00","quote":"q","source_id":"s","page":1}]'
    )
    pairs = judge.candidates([unit], {"u": completion})
    assert [p["field"] for p in pairs] == ["diagnosis"]
    assert set(pairs[0]) == {"id", "field", "predicted", "reference", "source", "similarity"}
    assert judge.stratified(pairs, 5) == pairs
    result = judge.agreement(pairs, {pairs[0]["id"]: True}, {pairs[0]["id"]: True})
    assert result["pairs"] == 1 and result["judge_agreement"] == 1.0
