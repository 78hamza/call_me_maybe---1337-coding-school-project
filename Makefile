FN_DEF = "src/data/input/functions_definition.json"
INPUT = "src/data/input/function_calling_tests.json"
OUTPUT = "src/data/output/function_calling_results.json"

.PHONY: install run debug clean lint lint-strict test

install:
	uv sync

run:
	@echo "Program running ..."
	uv run python -m src -functions_definition $(FN_DEF) -input $(INPUT) -output $(OUTPUT)

debug:
	uv run python -m pdb -m src --debug

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info"  -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc"       -delete 2>/dev/null || true
	@echo "clean done."

lint:
	uv run flake8 .
	uv run mypy . \
		--warn-return-any \
		--warn-unused-ignores \
		--ignore-missing-imports \
		--disallow-untyped-defs \
		--check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict

test:
	uv run pytest -v src/tests/