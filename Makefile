.PHONY: setup lint types test gate check data

setup:
	git submodule update --init --depth 1
	uv sync --locked

lint:
	uv run ruff check .
	uv run ruff format --check .

types:
	uv run mypy

test:
	uv run pytest -q

gate:
	uv run python scripts/rescore.py
	uv run python scripts/readme_results.py --check

check: lint types test gate

data:
	uv run --group kaggle --group ocr --group data dvc repro
