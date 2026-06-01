"""
pipeline.py
===========
File I/O and the main processing loop.

This module knows nothing about LLMs, tokens, logits, or JSON grammars.
Its only responsibilities:

  1. Load functions_definition.json   -> list[FunctionDefinition]
  2. Load function_calling_tests.json -> list[str] (prompts)
  3. For each prompt call the generator -> FunctionCall
  4. Catch per-prompt failures gracefully (log + skip, never crash)
  5. Write function_calling_results.json

Error handling contract
-----------------------
- Missing or malformed input files -> raise with a clear message
  (the caller, __main__.py, catches these and exits with code 1)
- A single prompt failing -> log the error, append nothing, continue
  (the spec requires the program never crash unexpectedly)
"""

import json
import logging
import os
from typing import Any

from src.models import FunctionCall, FunctionDefinition

logger = logging.getLogger(__name__)


def load_function_definitions(path: str) -> list[FunctionDefinition]:
    """Parse functions_definition.json into typed objects.

    Args:
        path: Path to the JSON file.

    Returns:
        Non-empty list of :class:`FunctionDefinition`.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError:        If the JSON is invalid or no valid entries found.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Function definitions file not found: {path!r}\n"
            "Make sure the file exists in data/input/."
        )
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw_list: Any = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in function definitions file {path!r}: {exc}"
        ) from exc

    if not isinstance(raw_list, list):
        raise ValueError(
            f"Expected a JSON array in {path!r}, got {type(raw_list).__name__}."
        )

    definitions: list[FunctionDefinition] = []
    for i, raw in enumerate(raw_list):
        try:
            definitions.append(FunctionDefinition.from_raw(raw))
        except (KeyError, ValueError) as exc:
            logger.warning("Skipping malformed function at index %d: %s", i, exc)

    if not definitions:
        raise ValueError(f"No valid function definitions found in {path!r}.")

    logger.info("Loaded %d function definitions.", len(definitions))
    return definitions


def load_prompts(path: str) -> list[str]:
    """Parse function_calling_tests.json into a list of prompt strings.

    Args:
        path: Path to the JSON file.

    Returns:
        List of prompt strings (may be empty if no valid entries).

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError:        If the JSON is invalid.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Input prompts file not found: {path!r}\n"
            "Make sure the file exists in data/input/."
        )
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw_list: Any = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in prompts file {path!r}: {exc}") from exc

    if not isinstance(raw_list, list):
        raise ValueError(
            f"Expected a JSON array in {path!r}, got {type(raw_list).__name__}."
        )

    prompts: list[str] = []
    for i, item in enumerate(raw_list):
        if not isinstance(item, dict) or "prompt" not in item:
            logger.warning("Skipping malformed prompt entry at index %d.", i)
            continue
        prompts.append(str(item["prompt"]))

    logger.info("Loaded %d prompts.", len(prompts))
    return prompts


def save_results(results: list[FunctionCall], path: str) -> None:
    """Serialise the list of FunctionCall to JSON.

    Args:
        results: The list of results to serialise.
        path:    Output file path (parent dirs created if needed).

    Raises:
        OSError: If the file cannot be written.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    output: list[dict[str, Any]] = [fc.model_dump() for fc in results]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2, ensure_ascii=False)
    logger.info("Saved %d results to %r.", len(results), path)


def run_pipeline(
    llm: Any,
    vocab_path: str,
    functions_path: str,
    prompts_path: str,
    output_path: str,
) -> list[FunctionCall]:
    """Full pipeline: load -> generate -> save.

    Args:
        llm:            ``Small_LLM_Model`` instance from ``llm_sdk``.
        vocab_path:     Path to the vocabulary JSON file.
        functions_path: Path to functions_definition.json.
        prompts_path:   Path to function_calling_tests.json.
        output_path:    Path for the output JSON file.

    Returns:
        List of all generated :class:`FunctionCall` objects.

    Raises:
        FileNotFoundError: If either input file is missing.
        ValueError:        If either input file contains invalid JSON.
    """
    from src.vocabulary import Vocabulary
    from src.generator import FunctionCallGenerator

    functions = load_function_definitions(functions_path)
    prompts = load_prompts(prompts_path)
    vocab = Vocabulary(vocab_path)

    logger.info(
        "Pipeline ready -- functions: %d | prompts: %d | vocab: %d tokens",
        len(functions), len(prompts), len(vocab),
    )

    generator = FunctionCallGenerator(llm, vocab, functions)
    results: list[FunctionCall] = []

    for i, prompt in enumerate(prompts):
        logger.info("[%d/%d] %r", i + 1, len(prompts), prompt)
        try:
            fc = generator.generate(prompt)
            results.append(fc)
            logger.info(
                "  -> %s(%s)",
                fc.name,
                ", ".join(f"{k}={v!r}" for k, v in fc.parameters.items()),
            )
        except Exception as exc:
            logger.error("  x Failed for %r: %s", prompt, exc)

    save_results(results, output_path)
    return results