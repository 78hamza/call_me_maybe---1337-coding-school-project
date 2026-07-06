FN_DEF = "src/data/input/functions_definition.json"
INPUT = "src/data/input/function_calling_tests.json"
OUTPUT = "src/data/output/function_calling_results.json"

.PHONY: install run clean lint lint-strict test

install:
	uv sync
	uv pip install accelerate

run:
	@echo "Program running ..."
	uv run python -m src --functions_definition $(FN_DEF) --input $(INPUT) --output $(OUTPUT)
	@echo "Program done."

clean:
	@echo "Cleaning ..."
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name "*.egg-info"  -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc"       -delete 2>/dev/null || true
	@echo "Clean done."

debug:
	uv run python -m pdb -m src --functions_definition $(FN_DEF) --input $(INPUT) --output $(OUTPUT)

lint:
	@echo "lint running ..."
	@uv run flake8 src/
	@uv run mypy src/ \
		--warn-return-any \
		--warn-unused-ignores \
		--ignore-missing-imports \
		--disallow-untyped-defs \
		--check-untyped-defs
	@echo "lint done."

lint-strict:
	@echo "Strict lint running ..."
	@uv run flake8 src/
	@uv run mypy src/ --strict
	@echo "Strict lint done."

test:
	uv run pytest -v src/tests/
