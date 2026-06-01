"""
__main__.py
===========
CLI entry point. Invoked with::

    uv run python -m src [options]

This module's only job:
  1. Parse CLI arguments with argparse.
  2. Set up logging.
  3. Load the LLM via llm_sdk.
  4. Hand everything to pipeline.run_pipeline().
  5. Return a POSIX exit code (0 = success, 1 = error).

It deliberately knows nothing about tokens, logits, or JSON grammars.
"""

import argparse
import logging
import sys


def _parse_args() -> argparse.Namespace:
    """Define and parse command-line arguments.

    Returns:
        Parsed :class:`argparse.Namespace`.
    """
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description=(
            "Translate natural-language prompts into typed function calls "
            "using constrained decoding on a small LLM."
        ),
    )
    parser.add_argument(
        "--functions_definition",
        default="data/input/functions_definition.json",
        help="Path to the function definitions JSON file.",
    )
    parser.add_argument(
        "--input",
        default="data/input/function_calling_tests.json",
        help="Path to the prompts JSON file.",
    )
    parser.add_argument(
        "--output",
        default="data/output/function_calling_results.json",
        help="Path for the output JSON file.",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-0.6B",
        help="HuggingFace model name to load via llm_sdk.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable verbose DEBUG-level logging.",
    )
    return parser.parse_args()


def _setup_logging(debug: bool) -> None:
    """Configure the root logger.

    Args:
        debug: If ``True`` use DEBUG level; otherwise INFO.
    """
    logging.basicConfig(
        format="%(asctime)s  %(levelname)-8s  %(name)s -- %(message)s",
        datefmt="%H:%M:%S",
        level=logging.DEBUG if debug else logging.INFO,
        stream=sys.stderr,
    )


def main() -> int:
    """Run the full pipeline and return a POSIX exit code.

    Returns:
        ``0`` on success, ``1`` on any unrecoverable error.
    """
    args = _parse_args()
    _setup_logging(args.debug)
    logger = logging.getLogger(__name__)

    logger.info("=== call-me-maybe ===")
    logger.info("  functions : %s", args.functions_definition)
    logger.info("  input     : %s", args.input)
    logger.info("  output    : %s", args.output)
    logger.info("  model     : %s", args.model)

    try:
        from llm_sdk import Small_LLM_Model  # type: ignore[import]
    except ImportError:
        logger.error(
            "llm_sdk not found. Copy the llm_sdk/ directory next to src/ "
            "and run 'uv sync'."
        )
        return 1

    try:
        logger.info("Loading model %r ...", args.model)
        llm = Small_LLM_Model(args.model)
        vocab_path: str = llm.get_path_to_vocabulary_json()
        logger.info("Model loaded. Vocabulary: %s", vocab_path)
    except Exception as exc:
        logger.error("Failed to load model: %s", exc)
        return 1

    try:
        from src.pipeline import run_pipeline
        results = run_pipeline(
            llm=llm,
            vocab_path=vocab_path,
            functions_path=args.functions_definition,
            prompts_path=args.input,
            output_path=args.output,
        )
        logger.info("Done -- %d results written to %s", len(results), args.output)
        return 0
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Input error: %s", exc)
        return 1
    except Exception as exc:
        logger.error("Unexpected error: %s", exc, exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())