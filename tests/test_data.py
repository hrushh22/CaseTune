import json
import re

from casetune.gen import phrases as P
from casetune.gen.build import SPLITS, build_split, read, write
from casetune.gen.ocr import relabel
from casetune.leakage import near_duplicates, shared_names
from casetune.metrics import score_unit, summarize
from casetune.schema import FIELDS, PI_FIELDS, Unit
from casetune.values import quote_supports

TRAIN = build_split("train", 40)
TEST = build_split("test-large", 10)


def test_deterministic_and_round_trips(tmp_path) -> None:  # type: ignore[no-untyped-def]
    assert [u.to_dict() for u in build_split("train", 2)] == [u.to_dict() for u in TRAIN[: 2 * len(TRAIN) // 40]]
    write(TEST[:5], tmp_path / "x.jsonl")
    assert read(tmp_path / "x.jsonl") == TEST[:5]


def test_every_gold_item_is_scorable() -> None:
    """The gold answer must itself get a perfect score, or the labels and the metric disagree."""
    bad: list[tuple[str, str, str]] = []
    for u in [*TRAIN, *TEST]:
        counts = score_unit(u, json.dumps([i.to_dict() for i in u.gold]))
        if u.gold and summarize(counts)["grounded_f1"] < 1.0:
            bad += [(u.unit_id, i.field, i.quote) for i in u.gold]
    assert not bad, bad[:5]


def test_distractors_hold_no_field_slots() -> None:
    for line in [*P.DISTRACTORS[0], *P.DISTRACTORS[1], *P.FILLER[0], *P.FILLER[1]]:
        assert all(slot.startswith("_") for slot in re.findall(r"\{(\w+)\}", line)), line


def test_every_slot_is_a_known_field() -> None:
    for banks in P.FACTS.values():
        for line in [*banks[0], *banks[1]]:
            assert all(s.startswith("_") or s in FIELDS for s in re.findall(r"\{(\w+)\}", line)), line


def test_all_fields_and_empty_sources_occur() -> None:
    assert {i.field for u in TRAIN for i in u.gold} == set(PI_FIELDS)
    assert 0.03 < sum(not u.gold for u in TRAIN) / len(TRAIN) < 0.3


def test_no_leakage_into_reporting_split() -> None:
    assert not near_duplicates(TRAIN, TEST)
    assert not shared_names(TRAIN, TEST)
    assert not {u.template for u in TRAIN} & {u.template for u in TEST}


def test_near_duplicate_check_catches_a_copy() -> None:
    copy = Unit(**{**vars(TRAIN[0]), "unit_id": "copy"})
    assert near_duplicates(TRAIN, [copy])


def test_splits_do_not_share_cases() -> None:
    assert SPLITS["train"].pool != SPLITS["test-large"].pool == SPLITS["holdout-large"].pool


def test_ocr_relabel_moves_quotes_and_sets_aside_lost_values() -> None:
    unit = next(u for u in TRAIN if len(u.gold) >= 3 and any(i.field.endswith("_amount") for i in u.gold))
    gone = next(i for i in unit.gold if i.field.endswith("_amount"))
    damaged = "\n".join(line for line in unit.text.splitlines() if line != gone.quote)
    out = relabel(unit, damaged.replace(" ", "  "))
    assert gone.field in {i.field for i in out.unreadable}
    assert out.gold and out.scan
    assert summarize(score_unit(out, json.dumps([i.to_dict() for i in out.gold])))["grounded_f1"] == 1.0


def test_words_run_together_by_ocr_still_support_a_value() -> None:
    assert quote_supports("text", "neck pain treated by a chiropractor", "patient hadneckpain treatedby a chiropractor")
    assert quote_supports("name", "Thornbury Chiropractic", "Treating facility:ThornburyChiropractic")
