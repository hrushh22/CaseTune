import importlib.util
import json
from pathlib import Path

from casetune.gen.build import build_split, write
from casetune.prompt import answer

spec = importlib.util.spec_from_file_location("demo", Path(__file__).parents[1] / "scripts" / "build_demo.py")
assert spec and spec.loader
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


def test_demo_data_is_a_fixed_sample_with_verdicts(tmp_path: Path) -> None:
    units = build_split("test-large", 4)
    write(units, tmp_path / "test-large.jsonl")
    (tmp_path / "gold").mkdir()
    rows = [json.dumps({"unit_id": u.unit_id, "completion": answer(u)}) for u in units]
    (tmp_path / "gold" / "test-large.jsonl").write_text("\n".join(rows))
    data = demo.build(tmp_path, {"Gold": tmp_path / "gold"})
    assert len(data["sources"]) == 40 and data == demo.build(tmp_path, {"Gold": tmp_path / "gold"})
    assert all(i["grounded"] for s in data["sources"] for i in s["systems"]["Gold"]["items"])
