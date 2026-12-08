import json

from casetune import reward
from casetune.gen.build import build_split
from casetune.train.data import END, examples
from casetune.train.rewards import COMPONENTS, reward_functions

UNITS = build_split("train", 3)


def test_examples_keep_whole_sources_only() -> None:
    def render(msgs: list[dict[str, str]]) -> str:
        return " ".join(m["content"] for m in msgs)

    rows = examples(UNITS, render, lambda s: len(s.split()), max_tokens=10_000)
    assert len(rows) == len(UNITS) and rows[0]["completion"].endswith(END)
    assert examples(UNITS, render, lambda s: len(s.split()), max_tokens=5) == []


def test_reward_functions_total_and_components() -> None:
    by_id = {u.unit_id: u for u in UNITS}
    funcs = reward_functions(by_id, reward.WEIGHTS)
    assert [f.__name__ for f in funcs] == ["total", *COMPONENTS]
    completions = [json.dumps([i.to_dict() for i in u.gold]) for u in UNITS]
    ids = [u.unit_id for u in UNITS]
    assert min(funcs[0](completions=completions, unit_id=ids, prompts=None)) == 1.0
    assert funcs[0](completions=["nonsense"], unit_id=ids[:1]) == [0.0]
