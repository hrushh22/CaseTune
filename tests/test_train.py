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


def test_an_answer_ends_at_its_closing_bracket() -> None:
    from casetune.train.predict import ends_answer

    item = '{"field":"diagnosis","value":"x","quote":"x","source_id":"d","page":1}'
    assert ends_answer(f"[{item}]") and ends_answer("[]") and ends_answer(f"  [{item}]\n")
    assert not ends_answer(f"[{item}")  # still open
    assert not ends_answer('[{"field":"diagnosis","quote":"see [1]')  # a bracket inside a string
    assert not ends_answer(f"[{item}] more")


def test_a_repeated_item_counts_as_a_loop() -> None:
    from casetune.train.predict import LOOP, stuck

    item = '{"field":"diagnosis","value":"x"'
    assert stuck("[" + "},{".join([item] * (LOOP + 2)))  # the first piece carries the "["
    assert not stuck("[" + "},{".join([item] * (LOOP + 1)))  # the last piece may still change
    assert not stuck("[" + "},{".join(f'{{"field":"f{i}"' for i in range(LOOP + 2)))


class Weights:
    def __init__(self, ok: bool) -> None:
        self.ok = ok

    def isfinite(self) -> "Weights":
        return self

    def all(self) -> bool:
        return self.ok


def test_one_nan_weight_breaks_the_model() -> None:
    from casetune.train.guard import finite

    assert finite([Weights(True), Weights(True)])
    assert not finite([Weights(True), Weights(False)])


class Control:
    should_training_stop = False
    should_save = False


class State:
    global_step = 7


def test_training_pauses_at_its_time_limit_with_a_checkpoint(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import sys
    import types

    from casetune.train.guard import time_limit

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(TrainerCallback=object))
    later, now = time_limit(4e9), time_limit(0)
    assert not later.on_step_end(None, State(), Control()).should_training_stop and not later.reached
    control = now.on_step_end(None, State(), Control())
    assert control.should_training_stop and control.should_save and now.reached
    assert not time_limit(None).on_step_end(None, State(), Control()).should_save
