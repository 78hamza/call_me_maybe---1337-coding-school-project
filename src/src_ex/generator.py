"""
generator.py
============
Runs the LLM and the constrained decoder to produce one FunctionCall
per natural-language prompt.

Two algorithms
--------------
Phase A -- Function selection (1 forward pass)
    Build a prompt listing all available functions. Constrain the logits
    to only function-name tokens. argmax -> the chosen FunctionDefinition.

Phase B -- Argument extraction (N forward passes)
    Build a prompt describing the function schema. Run the autoregressive
    loop until the state machine reaches DONE. The accumulated
    ``state.generated_text`` is valid JSON by construction.

SDK contract (verified against the real llm_sdk source)
-------------------------------------------------------
- ``encode(text)`` returns a torch.Tensor of shape (1, N). We convert it
  to a plain ``list[int]`` with ``[0].tolist()`` immediately.
- ``get_logits_from_input_ids(list[int])`` returns a plain ``list[float]``
  already sliced to the last position (the next-token distribution).
  No torch is needed in this module; the SDK does the tensor work.
"""

import json
import logging
import re
from typing import Any

import numpy as np

from src.constrained_decoder import ConstrainedDecoder, GenerationState
from src.models import FunctionCall, FunctionDefinition
from src.vocabulary import Vocabulary

logger = logging.getLogger(__name__)

# Compiled regex used ONLY as a fallback in _regex_fallback when
# json.loads fails. Never used during the constrained decoding loop.
_RE_NUMBER = re.compile(r"-?\d+\.?\d*")


def build_selection_prompt(
    user_prompt: str,
    functions: list[FunctionDefinition],
) -> str:
    """Build the prompt used to select which function matches the request.

    Args:
        user_prompt: The original natural-language user request.
        functions:   All available :class:`FunctionDefinition`.

    Returns:
        A formatted string ready for tokenisation.
    """
    fn_list = "\n".join(f"- {fn.name}: {fn.description}" for fn in functions)
    return (
        "You are a function selector. "
        "Given a user request, output only the name of the best matching "
        "function from this list:\n\n"
        f"{fn_list}\n\n"
        f'User request: "{user_prompt}"\n\n'
        "Function name: "
    )


def build_extraction_prompt(
    user_prompt: str,
    fn_def: FunctionDefinition,
) -> str:
    """Build the prompt used to extract typed arguments from a request.

    Args:
        user_prompt: The original natural-language user request.
        fn_def:      The selected :class:`FunctionDefinition`.

    Returns:
        A formatted string ready for tokenisation.
    """
    params_desc = ", ".join(f"{p.name} ({p.type})" for p in fn_def.parameters)
    return (
        "Extract the function call arguments from the user request.\n"
        f"Function: {fn_def.name}\n"
        f"Parameters: {params_desc}\n"
        f"Description: {fn_def.description}\n\n"
        f'User request: "{user_prompt}"\n\n'
        "Output JSON: "
    )


class FunctionCallGenerator:
    """Orchestrates function selection and constrained JSON generation.

    Args:
        llm:            ``Small_LLM_Model`` instance from ``llm_sdk``.
        vocab:          Loaded :class:`~src.vocabulary.Vocabulary`.
        functions:      All available :class:`FunctionDefinition`.
        max_new_tokens: Safety cap to prevent infinite loops.
    """

    def __init__(
        self,
        llm: Any,
        vocab: Vocabulary,
        functions: list[FunctionDefinition],
        max_new_tokens: int = 256,
    ) -> None:
        """Initialise the generator.

        Args:
            llm:            The SDK model instance.
            vocab:          Loaded vocabulary.
            functions:      All available functions.
            max_new_tokens: Maximum tokens before giving up.
        """
        self.llm = llm
        self.vocab = vocab
        self.functions = functions
        self.max_new_tokens = max_new_tokens

    def _encode(self, text: str) -> list[int]:
        """Encode *text* to a plain list of token IDs.

        The real SDK's ``encode`` returns a torch.Tensor of shape (1, N);
        we peel the batch dimension and convert to a plain Python list so
        the rest of this module never touches torch.

        Args:
            text: The text to tokenise.

        Returns:
            A plain ``list[int]`` of token IDs.
        """
        ids = self.llm.encode(text)
        # encode -> Tensor(1, N); [0] peels the batch, tolist() -> list[int]
        return list(ids[0].tolist())

    def _next_token_logits(self, input_ids: list[int]) -> np.ndarray:
        """Run one LLM forward pass and return the next-token logits.

        The real SDK already returns a plain ``list[float]`` sliced to the
        last position, so we only convert it to a numpy array for masking.

        Args:
            input_ids: The full token sequence so far.

        Returns:
            1-D float32 numpy array of shape ``(vocab_size,)``.
        """
        logits_list = self.llm.get_logits_from_input_ids(input_ids)
        return np.array(logits_list, dtype=np.float32)

    def select_function(self, user_prompt: str) -> FunctionDefinition:
        """Use one LLM forward pass to pick the best matching function.

        The logits are constrained to only function-name token IDs;
        argmax over those positions gives the model's choice.

        Args:
            user_prompt: The original user request.

        Returns:
            The chosen :class:`FunctionDefinition`.
        """
        prompt_text = build_selection_prompt(user_prompt, self.functions)
        input_ids = self._encode(prompt_text)

        fn_name_ids: dict[str, list[int]] = {}
        all_valid: list[int] = []
        for fn in self.functions:
            ids = self.vocab.get_ids_for_exact_string(fn.name)
            if not ids:
                ids = self.vocab.get_ids_with_prefix(fn.name[:4])
            fn_name_ids[fn.name] = ids
            all_valid.extend(ids)

        if not all_valid:
            logger.warning("No function-name tokens found; using first function.")
            return self.functions[0]

        logits = self._next_token_logits(input_ids)
        vocab_size = len(logits)
        valid_ids = [tid for tid in all_valid if tid < vocab_size]

        masked = np.full(vocab_size, -np.inf, dtype=np.float32)
        masked[valid_ids] = logits[valid_ids]

        chosen_id = int(np.argmax(masked))
        chosen_str = self.vocab.id_to_token.get(chosen_id, "").strip()

        for fn in self.functions:
            if fn.name == chosen_str or fn.name.startswith(chosen_str):
                logger.debug("Selected: %s (token_id=%d)", fn.name, chosen_id)
                return fn

        # Fallback: highest raw logit among each function's name tokens
        best_fn = self.functions[0]
        best_score = -np.inf
        for fn in self.functions:
            for tid in fn_name_ids.get(fn.name, []):
                if tid < vocab_size and logits[tid] > best_score:
                    best_score = logits[tid]
                    best_fn = fn
        logger.warning("Fallback selection: %s", best_fn.name)
        return best_fn

    def generate_json(
        self,
        user_prompt: str,
        fn_def: FunctionDefinition,
    ) -> str:
        """Generate the full JSON call string using constrained decoding.

        Args:
            user_prompt: The original user request.
            fn_def:      The selected function definition.

        Returns:
            A JSON string, e.g.
            ``{"name":"fn_add_numbers","parameters":{"a":40.0,"b":2.0}}``.
        """
        prompt_text = build_extraction_prompt(user_prompt, fn_def)
        input_ids = self._encode(prompt_text)

        decoder = ConstrainedDecoder(self.vocab, fn_def)
        state = GenerationState(fn_def)
        generated_ids: list[int] = []

        for step in range(self.max_new_tokens):
            logits = self._next_token_logits(input_ids + generated_ids)
            valid_ids = decoder.get_valid_token_ids(state)
            masked = decoder.mask_logits(logits, valid_ids)

            if np.all(np.isneginf(masked)):
                logger.warning("All tokens masked at step %d; stopping.", step)
                break

            next_id = int(np.argmax(masked))
            token_str = self.vocab.id_to_token.get(next_id, "")
            if not token_str:
                logger.warning("Empty token at step %d; stopping.", step)
                break

            generated_ids.append(next_id)
            state.advance(token_str)
            logger.debug("step %3d | %-25s | %r", step, state.phase, token_str)

            if state.is_done():
                break
        else:
            logger.warning("Reached max_new_tokens (%d).", self.max_new_tokens)

        return state.generated_text

    def generate(self, user_prompt: str) -> FunctionCall:
        """Full pipeline: select function -> generate JSON -> FunctionCall.

        Args:
            user_prompt: The original natural-language user request.

        Returns:
            A :class:`FunctionCall` with typed parameters.
        """
        fn_def = self.select_function(user_prompt)
        logger.info("Prompt %r -> %s", user_prompt, fn_def.name)
        json_str = self.generate_json(user_prompt, fn_def)
        parameters = self._parse_parameters(json_str, fn_def)
        return FunctionCall(
            prompt=user_prompt, name=fn_def.name, parameters=parameters
        )

    def _parse_parameters(
        self,
        json_str: str,
        fn_def: FunctionDefinition,
    ) -> dict[str, Any]:
        """Parse the generated JSON and coerce parameter types.

        Falls back to regex extraction if ``json.loads`` fails.

        Args:
            json_str: The raw generated JSON string.
            fn_def:   The function definition (used for type coercion).

        Returns:
            Dict of parameter name -> typed value.
        """
        try:
            parsed = json.loads(json_str)
            raw_params: dict[str, Any] = parsed.get("parameters", {})
        except json.JSONDecodeError as exc:
            logger.error("JSON parse error: %s | raw=%r", exc, json_str)
            raw_params = self._regex_fallback(json_str, fn_def)

        result: dict[str, Any] = {}
        for param in fn_def.parameters:
            if param.name not in raw_params:
                logger.warning("Missing param %r in output.", param.name)
                continue
            result[param.name] = self._coerce(raw_params[param.name], param.type)
        return result

    @staticmethod
    def _regex_fallback(
        text: str,
        fn_def: FunctionDefinition,
    ) -> dict[str, Any]:
        """Emergency extraction with regex when json.loads fails.

        The ONLY use of ``re`` in the project, and only as post-processing
        recovery -- never during the constrained decoding loop.

        Args:
            text:   The malformed JSON string.
            fn_def: Used to know which params to look for.

        Returns:
            Best-effort dict of parameter name -> raw value.
        """
        result: dict[str, Any] = {}
        for param in fn_def.parameters:
            name = re.escape(param.name)
            if param.type in ("number", "integer"):
                m = re.search(rf'"{name}"\s*:\s*({_RE_NUMBER.pattern})', text)
                if m:
                    result[param.name] = m.group(1)
            elif param.type == "boolean":
                m = re.search(
                    rf'"{name}"\s*:\s*(true|false)', text, re.IGNORECASE
                )
                if m:
                    result[param.name] = m.group(1)
            else:
                m = re.search(rf'"{name}"\s*:\s*"([^"]*)"', text)
                if m:
                    result[param.name] = m.group(1)
        return result

    @staticmethod
    def _coerce(value: Any, type_str: str) -> Any:
        """Coerce a raw JSON value to the declared parameter type.

        Args:
            value:    The value as parsed (int, str, bool, ...).
            type_str: The declared type string.

        Returns:
            The coerced value; on failure, *value* unchanged.
        """
        try:
            if type_str == "number":
                return float(value)
            if type_str == "integer":
                return int(float(value))
            if type_str == "string":
                return str(value)
            if type_str == "boolean":
                if isinstance(value, bool):
                    return value
                return str(value).lower() == "true"
        except (ValueError, TypeError):
            pass
        return value
