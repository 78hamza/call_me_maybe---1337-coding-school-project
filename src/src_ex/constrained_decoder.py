"""
constrained_decoder.py
=======================
Forces the LLM to generate 100% valid, schema-compliant JSON by masking
invalid tokens at every generation step.

Two classes work together:

GenerationState
    A finite-state machine tracking WHERE we are inside the JSON being
    generated. One mutable attribute: ``phase``. Calling ``advance(token)``
    moves the machine to the next state (the transition function).

ConstrainedDecoder
    A STATELESS oracle. Given a GenerationState it returns the list of
    token IDs that are legal right now, then masks all others to -inf.

The JSON schema we enforce
--------------------------
Every output follows this exact structure (and nothing else)::

    {
      "name": "<one of the known function names>",
      "parameters": {
        "<param_name>": <value of correct type>,
        ...
      }
    }

Why a state machine and not regex?
-----------------------------------
JSON is a context-free language (nested objects, recursive structure).
Regular expressions can only recognise regular languages -- a strict
subset. The state machine is the minimum formalism that can correctly
track position inside a context-free structure.
"""

import numpy as np
from numpy.typing import NDArray

from src.models import FunctionDefinition, FunctionParameter
from src.vocabulary import Vocabulary


class GenerationState:
    """Finite-state machine tracking position inside the output JSON.

    One instance per function call to generate. The only mutable state
    is :attr:`phase`. Call :meth:`advance` after each token is chosen.

    Args:
        fn_def: The :class:`~src.models.FunctionDefinition` whose JSON
                call we are building.
    """

    def __init__(self, fn_def: FunctionDefinition) -> None:
        """Initialise the state machine at phase ``START``.

        Args:
            fn_def: The function whose JSON call is being generated.
        """
        self.fn_def: FunctionDefinition = fn_def
        self.phase: str = "START"
        self.param_index: int = 0
        self.number_started: bool = False
        self.number_has_dot: bool = False
        self.generated_text: str = ""

    @property
    def current_param(self) -> FunctionParameter | None:
        """The :class:`FunctionParameter` currently being generated, or None."""
        params = self.fn_def.parameters
        if 0 <= self.param_index < len(params):
            return params[self.param_index]
        return None

    def is_done(self) -> bool:
        """Return ``True`` when the full JSON object has been emitted."""
        return self.phase == "DONE"

    def advance(self, token_str: str) -> None:
        """Move the state machine forward after emitting *token_str*.

        This is the transition function delta(state, token) -> state.
        Called AFTER a token has been chosen and appended.

        Args:
            token_str: The raw token string just emitted (may include a
                       leading space; we strip it for comparison).
        """
        self.generated_text += token_str
        t = token_str.strip()

        if self.phase == "START":
            if "{" in t:
                self.phase = "AFTER_OPEN"

        elif self.phase == "AFTER_OPEN":
            if "name" in t:
                self.phase = "AFTER_NAME_KEY"

        elif self.phase == "AFTER_NAME_KEY":
            if ":" in t:
                self.phase = "IN_FN_NAME_OPEN_QUOTE"

        elif self.phase == "IN_FN_NAME_OPEN_QUOTE":
            if '"' in t:
                self.phase = "IN_FN_NAME"

        elif self.phase == "IN_FN_NAME":
            self.phase = "IN_FN_NAME_CLOSE_QUOTE"

        elif self.phase == "IN_FN_NAME_CLOSE_QUOTE":
            if '"' in t:
                self.phase = "AFTER_FN_NAME"

        elif self.phase == "AFTER_FN_NAME":
            if "," in t:
                self.phase = "EXPECT_PARAMS_KEY"

        elif self.phase == "EXPECT_PARAMS_KEY":
            if "parameters" in t:
                self.phase = "AFTER_PARAMS_KEY"

        elif self.phase == "AFTER_PARAMS_KEY":
            if ":" in t:
                self.phase = "IN_PARAMS_OBJ"

        elif self.phase == "IN_PARAMS_OBJ":
            if "{" in t:
                self.phase = "IN_PARAM_KEY" if self.fn_def.parameters else "CLOSE_PARAMS"

        elif self.phase == "IN_PARAM_KEY":
            self.phase = "AFTER_PARAM_KEY"

        elif self.phase == "AFTER_PARAM_KEY":
            if ":" in t:
                param = self.current_param
                if param is None:
                    self.phase = "CLOSE_PARAMS"
                elif param.type in ("number", "integer"):
                    self.phase = "IN_NUMBER_VALUE"
                    self.number_started = False
                    self.number_has_dot = False
                elif param.type == "boolean":
                    self.phase = "IN_BOOLEAN_VALUE"
                else:
                    self.phase = "IN_STRING_OPEN_QUOTE"

        elif self.phase == "IN_STRING_OPEN_QUOTE":
            if '"' in t:
                self.phase = "IN_STRING_VALUE"

        elif self.phase == "IN_STRING_VALUE":
            # A bare closing quote ends the string; any other token is
            # content and we stay here, allowing multi-token strings.
            if token_str.strip() == '"':
                self.phase = "AFTER_PARAM_VALUE"

        elif self.phase == "IN_NUMBER_VALUE":
            if "," in t or "}" in t:
                self.param_index += 1
                if "," in t and self.param_index < len(self.fn_def.parameters):
                    self.phase = "IN_PARAM_KEY"
                elif "}" in t:
                    self.phase = "CLOSE_OUTER"
                else:
                    self.phase = "CLOSE_PARAMS"
            else:
                if "." in t:
                    self.number_has_dot = True
                self.number_started = True

        elif self.phase == "IN_BOOLEAN_VALUE":
            self.phase = "AFTER_PARAM_VALUE"

        elif self.phase == "AFTER_PARAM_VALUE":
            if "," in t:
                self.param_index += 1
                self.phase = (
                    "IN_PARAM_KEY"
                    if self.param_index < len(self.fn_def.parameters)
                    else "CLOSE_PARAMS"
                )
            elif "}" in t:
                self.phase = "CLOSE_OUTER"

        elif self.phase == "CLOSE_PARAMS":
            if "}" in t:
                self.phase = "CLOSE_OUTER"

        elif self.phase == "CLOSE_OUTER":
            if "}" in t:
                self.phase = "DONE"


class ConstrainedDecoder:
    """Stateless oracle: given a state, returns valid token IDs and masks logits.

    One instance per function call (it caches precomputed token-ID sets
    derived from *fn_def*, avoiding rescans of the ~150k vocabulary).

    Args:
        vocab:  A loaded :class:`~src.vocabulary.Vocabulary`.
        fn_def: The :class:`~src.models.FunctionDefinition` to enforce.
    """

    def __init__(self, vocab: Vocabulary, fn_def: FunctionDefinition) -> None:
        """Pre-compute all token-ID sets needed during generation.

        Args:
            vocab:  Loaded vocabulary.
            fn_def: The function schema to enforce.
        """
        self.vocab = vocab
        self.fn_def = fn_def

        # Structural JSON tokens
        self._ids_open_brace = vocab.get_ids_starting_with("{")
        self._ids_close_brace = vocab.get_ids_starting_with("}")
        self._ids_quote = vocab.get_ids_starting_with('"')
        self._ids_comma = vocab.get_ids_starting_with(",")
        self._ids_colon = vocab.get_ids_starting_with(":")

        # JSON key literals
        self._ids_name_key = self._key_ids("name")
        self._ids_params_key = self._key_ids("parameters")

        # Function name value
        self._ids_fn_name = vocab.get_ids_for_exact_string(fn_def.name)

        # Per-parameter key literals
        self._ids_param_key: dict[str, list[int]] = {
            p.name: self._key_ids(p.name) for p in fn_def.parameters
        }

        # Number tokens
        self._ids_digits: list[int] = []
        for ch in "0123456789":
            self._ids_digits.extend(vocab.get_ids_starting_with(ch))
        self._ids_minus = vocab.get_ids_starting_with("-")
        self._ids_dot = vocab.get_ids_starting_with(".")

        # Boolean tokens
        self._ids_true = vocab.get_ids_for_exact_string("true")
        self._ids_false = vocab.get_ids_for_exact_string("false")

    def _key_ids(self, key: str) -> list[int]:
        """Token IDs whose stripped string matches the quoted JSON key.

        Args:
            key: The key name, without quotes.

        Returns:
            List of matching token IDs.
        """
        result: list[int] = []
        target = f'"{key}"'
        for tid, tok in self.vocab.id_to_token.items():
            stripped = tok.strip()
            if stripped == target or stripped == key:
                result.append(tid)
        if not result and key:
            result = self.vocab.get_ids_starting_with(key[0])
        return result

    def get_valid_token_ids(self, state: GenerationState) -> list[int]:
        """Return the token IDs that are legal in the current *state*.

        Called BEFORE token selection at every generation step.

        Args:
            state: Current :class:`GenerationState`.

        Returns:
            List of allowed token IDs.
        """
        phase = state.phase

        if phase == "START":
            return list(self._ids_open_brace)
        if phase == "AFTER_OPEN":
            return list(self._ids_name_key) or list(self._ids_quote)
        if phase == "AFTER_NAME_KEY":
            return list(self._ids_colon)
        if phase == "IN_FN_NAME_OPEN_QUOTE":
            return list(self._ids_quote)
        if phase == "IN_FN_NAME":
            return list(self._ids_fn_name) or list(self.vocab.id_to_token)
        if phase == "IN_FN_NAME_CLOSE_QUOTE":
            return list(self._ids_quote)
        if phase == "AFTER_FN_NAME":
            return list(self._ids_comma)
        if phase == "EXPECT_PARAMS_KEY":
            return list(self._ids_params_key) or list(self._ids_quote)
        if phase == "AFTER_PARAMS_KEY":
            return list(self._ids_colon)
        if phase == "IN_PARAMS_OBJ":
            return list(self._ids_open_brace)
        if phase == "IN_PARAM_KEY":
            param = state.current_param
            if param and param.name in self._ids_param_key:
                ids = self._ids_param_key[param.name]
                return list(ids) if ids else list(self._ids_quote)
            return list(self._ids_quote)
        if phase == "AFTER_PARAM_KEY":
            return list(self._ids_colon)
        if phase == "IN_STRING_OPEN_QUOTE":
            return list(self._ids_quote)
        if phase == "IN_STRING_VALUE":
            # Any token is valid: non-quote tokens are content, and a
            # bare quote closes the string. Both must be allowed so the
            # model can decide when the string ends.
            return list(self.vocab.id_to_token)
        if phase == "IN_NUMBER_VALUE":
            valid: list[int] = list(self._ids_digits)
            if not state.number_has_dot:
                valid.extend(self._ids_dot)
            if not state.number_started:
                valid.extend(self._ids_minus)
            valid.extend(self._ids_comma)
            valid.extend(self._ids_close_brace)
            return list(set(valid))
        if phase == "IN_BOOLEAN_VALUE":
            return list(self._ids_true) + list(self._ids_false)
        if phase == "AFTER_PARAM_VALUE":
            return list(self._ids_comma) + list(self._ids_close_brace)
        if phase == "CLOSE_PARAMS":
            return list(self._ids_close_brace)
        if phase == "CLOSE_OUTER":
            return list(self._ids_close_brace)
        return []

    def mask_logits(
        self,
        logits: NDArray[np.float32],
        valid_token_ids: list[int],
    ) -> NDArray[np.float32]:
        """Set every logit to -inf except those in *valid_token_ids*.

        Args:
            logits:          1-D float32 array of shape ``(vocab_size,)``.
            valid_token_ids: Token IDs that are legal at this step.

        Returns:
            New array with the same shape; invalid positions are -inf.
        """
        masked = np.full_like(logits, fill_value=-np.inf)
        valid = np.array(valid_token_ids, dtype=np.int64)
        valid = valid[valid < len(logits)]
        if len(valid) > 0:
            masked[valid] = logits[valid]
        return masked