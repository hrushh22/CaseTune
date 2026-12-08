.PHONY: setup lint types test check data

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

check: lint types test

data:
	uv run --group kaggle --group ocr --group data dvc repro
