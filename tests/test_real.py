import json

from casetune.gen.real import contract_units, pages, receipt_unit
from casetune.metrics import score_unit, summarize
from casetune.prompt import system
from casetune.schema import TASKS, Unit


def perfect(unit: Unit) -> float:
    return summarize(score_unit(unit, json.dumps([i.to_dict() for i in unit.gold])))["grounded_f1"]


def test_contract_pages_carry_their_spans() -> None:
    text = "SUPPLY AGREEMENT\n" + "Filler sentence here. " * 120 + "This Agreement is governed by the laws of Ohio.\n"
    law = "This Agreement is governed by the laws of Ohio."
    entry = {
        "title": "x",
        "paragraphs": [
            {
                "context": text,
                "qas": [
                    {"id": "x__Document Name", "answers": [{"answer_start": 0, "text": "SUPPLY AGREEMENT"}]},
                    {"id": "x__Governing Law", "answers": [{"answer_start": text.index(law), "text": law}]},
                ],
            }
        ],
    }
    units = contract_units(entry, 1, "contracts-test")
    assert [i.field for u in units for i in u.gold] == ["document_name", "governing_law"]
    assert all(perfect(u) == 1.0 for u in units if u.gold)
    assert "".join(text[a:b] for a, b in pages(text)) == text


def test_receipt_rows_and_prices() -> None:
    def word(text: str, x: int, y: int) -> dict[str, object]:
        quad = {"x1": x, "y1": y, "x2": x + 40, "y2": y, "x3": x + 40, "y3": y + 20, "x4": x, "y4": y + 20}
        return {"text": text, "quad": quad, "is_key": 0}

    truth = {
        "valid_line": [
            {"category": "menu.nm", "words": [word("Iced", 0, 100), word("Tea", 50, 101)]},
            {"category": "menu.price", "words": [word("24.000", 300, 102)]},
            {"category": "total.total_price", "words": [word("24,000", 300, 200)]},
        ]
    }
    unit = receipt_unit(truth, 0, "receipts-test")
    assert unit is not None
    assert unit.text == "Iced Tea 24.000\n24,000"
    assert {i.field for i in unit.gold} == {"item_name", "item_price", "total_price"}
    assert perfect(unit) == 1.0


def test_each_task_has_its_own_prompt() -> None:
    for task, fields in TASKS.items():
        assert all(name in system(task) for name in fields)
    assert "policy_limit" not in system("receipts")
