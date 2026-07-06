"""
constrained_decoder.py

Forces the LLM to generate 100% valid, schema-compliant JSON by masking
invalid tokens at every generatoin step.

Two classes work together:

GenerationState
    A finite-state machine tracking WHERE we are inside the JSON being
    generated. One mutable attribut: ``phase``. Calling ``advance(token)``
    moves the machine to the next state (the transition function).

ConstrainedDecoder
    A STATELESS oracle. Given a GenerationState it returns the list of
    token IDs that are legal right no, then masks all others to -inf.

The JSON schema we enforce
Every output folows this exact structure (and nother else)::
    {
        "name": "<one of known function names>",
        "parameters": {
            "<param_name>": <value of correct type>,
            ...
        }
    }
why a state machine and not regex?
JSON is a context-free language (nested objects, recursive structure).
Regular expressions can only recognize regular language (a strict subset).
The state machine is is the minimum formalism that can correctly
track position inside a context-free structure.
"""


import numpy as np
from numpy.typing import NDArray


from src.models import FunctionDefinition, FunctionParameter
from src.vocabulary import Vocabulary


class GenerationState:
    """A finit-state machine tracking position inside the output JSON.

    One instance per function cal to generate.
    The only mutable state is :att:`phase`. Call :meth:`advance` after each
    token is chosen.

    Args:
        fn_def: the :class:`~src.models.FunctionDefinition` whose JSON
                call we are building.
    """
    def __init__(self, fn_def: FunctionDefinition) -> None:
        self.fn_def: FunctionDefinition = fn_def
        self.phase: str = "START"
        self.number_started: bool = False
        self.number_has_dot: bool = False
        self.param_index: int = 0
        self.generated_text: str = ""
        self.string_has_content: bool = False
        self.fn_name_so_far: str = ""
        self.param_key_so_far: str = ""
        self.string_len = 0

    @property
    def current_param(self) -> FunctionParameter | None:
        """The :class:``FunctionParameter``
        currently being generated, or None."""
        params: list[FunctionParameter] = self.fn_def.parameters
        if 0 <= self.param_index < len(params):
            return params[self.param_index]
        return None

    def is_done(self) -> bool:
        return self.phase == "DONE"

    def advance(self, token_str: str) -> None:
        """Move the state machine forward after emitting "token_str".

        This is teh transition function delta(state, token)

        Args:
            token_str (str): The raw token string just emitted (may include a
                    leading space; we strip it for comparison).
        """
        self.generated_text += token_str
        t = token_str.strip()
        if self.phase == "START":
            if "{" in t:
                self.phase = "AFTER_OPEN"

        elif self.phase == "AFTER_OPEN":
            if '"' in t:
                self.phase = "IN_NAME_KEY"

        elif self.phase == "IN_NAME_KEY":
            if "name" in t:
                self.phase = "AFTER_NAME_KEY"

        elif self.phase == "AFTER_NAME_KEY":
            if '"' in t:
                self.phase = "CLOSE_QUOT"

        elif self.phase == "CLOSE_QUOT":
            if ':' in t:
                self.phase = "IN_FN_NAME_OPEN_QUOTE"

        elif self.phase == "IN_FN_NAME_OPEN_QUOTE":
            if '"' in t:
                self.phase = "IN_FN_NAME"

        elif self.phase == "IN_FN_NAME":
            if '"' in t:
                self.phase = "AFTER_FN_NAME"
            else:
                self.fn_name_so_far += t

        elif self.phase == "AFTER_FN_NAME":
            if ',' in t:
                self.phase = "EXPECT_PARAMS_KEY"

        elif self.phase == "EXPECT_PARAMS_KEY":
            if '"' in t:
                self.phase = "IN_PARAMETERS_KEY"

        elif self.phase == "IN_PARAMETERS_KEY":
            if "parameters" in t:
                self.phase = "AFTER_PARAMS_KEY"

        elif self.phase == "AFTER_PARAMS_KEY":
            if '"' in t:
                self.phase = "AFER_PARAM_KEY_CLOSE_QUOT"

        elif self.phase == "AFER_PARAM_KEY_CLOSE_QUOT":
            if ':' in t:
                self.phase = "IN_PARAMS_OBJ"

        elif self.phase == "IN_PARAMS_OBJ":
            if '{' in t:
                if not self.fn_def.parameters:
                    self.phase = "CLOSE_PARAMS"
                self.phase = "IN_PARAM_KEY"

        elif self.phase == "IN_PARAM_KEY":
            if '"' in t:
                self.phase = "IN_PARAM_KEY_NAME"
                self.param_key_so_far = ""

        elif self.phase == "IN_PARAM_KEY_NAME":
            if '"' in t:
                self.phase = "AFTER_PARAM_KEY"
            else:
                self.param_key_so_far += t

        # elif self.phase == "AFTER_PARAM_KEY_NAME":
        #     if '"' in t:
        #         self.phase = "AFTER_PARAM_KEY"

        elif self.phase == "AFTER_PARAM_KEY":
            if ':' in t:
                param = self.current_param
                if param is None:
                    self.phase = "CLOSE_PARAMS"
                elif param.type in ("integer", "number"):
                    self.phase = "IN_NUMBER_VALUE"
                    self.number_started = False
                    self.number_has_dot = False

                elif param.type == "string":
                    self.phase = "IN_STRING_OPEN_QUOTE"
                    self.string_has_content = False
                    self.string_len = 0

                elif param.type == "boolean":
                    self.phase = "IN_BOOLEAN_VALUE"

        elif self.phase == "IN_STRING_OPEN_QUOTE":
            if '"' in t:
                self.phase = "IN_STRING_VALUE"

        elif self.phase == "IN_STRING_VALUE":
            if '"' in t and self.string_has_content:
                self.phase = "AFTER_PARAM_VALUE"
            else:
                self.string_has_content = True
                self.string_len += 1

        elif self.phase == "IN_NUMBER_VALUE":
            if ',' in t or '}' in t:
                self.param_index += 1
                if ',' in t and self.param_index < len(self.fn_def.parameters):
                    self.phase = "IN_PARAM_KEY"

                elif '}' in t:
                    self.phase = "CLOSE_OUTER"

                else:
                    self.phase = "CLOSE_PARAMS"

            else:
                if '.' in t:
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
            if '}' in t:
                self.phase = "DONE"


class ConstrainedDecoder:
    """Stateless oracel: given a state, returns valid tken IDs and mask logits.

    One instance per funciton call (it caches precomputed token-ID set derived
    from *fn_def*, avoiding rescans of the 150k vocabulary)

    Args:
        vocab: A loaded :calss:`~src.vocabulary.Vocabulary`.
        fn_def: The :class`~src.models.FunctionDefinition`
    """
    def __init__(self, vocab: Vocabulary, fn_def: FunctionDefinition) -> None:
        """Precompute all token IDs needed during generation.

        Args:
            vocab: loaded vocabulary.
            fn_def: The function schema to enforce.
        """
        self.vocab: Vocabulary = vocab
        self.fn_def: FunctionDefinition = fn_def
        self.max_string_len = 12

        # Structural JSON tokens
        self._ids_open_brace = vocab.get_ids_for_exact_string("{")
        self._ids_close_brace = vocab.get_ids_for_exact_string('}')
        self._ids_quote = vocab.get_ids_for_exact_string('"')
        self._ids_comma = vocab.get_ids_for_exact_string(",")
        self._ids_colon = vocab.get_ids_for_exact_string(":")

        # JSON key literals
        self._ids_name_key = self._key_ids("name")
        self._ids_params_key = self._key_ids("parameters")

        # Function name value
        self._ids_fn_name = vocab.get_ids_starting_with(fn_def.name)

        # Per paramter key literals
        self._ids_param_key: dict[str, list[int]] = {
            p.name: self._key_ids(p.name) for p in self.fn_def.parameters
        }

        # Number tokens
        self._ids_digits: list[int] = []
        for char in "0123456789":
            self._ids_digits.extend(self.vocab.get_ids_starting_with(char))

        # dot and minus sign
        self._ids_dot = self.vocab.get_ids_starting_with(".")
        self._ids_minus = self.vocab.get_ids_starting_with("-")

        # bolean tokens
        self._ids_true = self.vocab.get_ids_starting_with("true")
        self._ids_false = self.vocab.get_ids_starting_with("false")

    def _key_ids(self, key: str) -> list[int]:
        """Token Ids whose stripped string matches the quoted JSON key.

        Args:
            key: the key name, without quotes.

        Returns:
            List of matching token IDs.
        """
        result: list[int] = []
        for tid, tok in self.vocab.id_to_token.items():
            stripped = tok.lstrip('Ġ').strip()
            if stripped == key:
                result.append(tid)
        if not result and key:
            return self.vocab.get_ids_starting_with(key[0])
        return result

    def get_valid_token_ids(self, state: GenerationState) -> list[int]:
        """Return the token IDs that are legal in the current state.

        Called before token selection at every generation step.

        Args:
            state: current :class:`GenerationState`

        Returns:
            list of allowed token IDs.
        """
        phase = state.phase
        if phase == "START":
            return list(self._ids_open_brace)

        if phase == "AFTER_OPEN":
            return list(self._ids_quote)

        if phase == "IN_NAME_KEY":
            return list(self._ids_name_key)

        if phase == "AFTER_NAME_KEY":
            return list(self._ids_quote)

        if phase == "CLOSE_QUOT":
            return list(self._ids_colon)

        if phase == "IN_FN_NAME_OPEN_QUOTE":
            return list(self._ids_quote)

        if phase == "IN_FN_NAME":
            target = self.fn_def.name
            remaining = target[len(state.fn_name_so_far):]
            if not remaining:
                return list(self._ids_quote)
            valid: list[int] = self.vocab.get_ids_with_prefix(remaining)
            return valid or list(self._ids_quote)

        if phase == "IN_FN_NAME_CLOSE_QUOTE":
            return list(self._ids_quote)

        if phase == "AFTER_FN_NAME":
            return list(self._ids_comma)

        if phase == "EXPECT_PARAMS_KEY":
            return list(self._ids_quote)

        if phase == "IN_PARAMETERS_KEY":
            return list(self._ids_params_key)

        # if phase == "AFTER_PARAMS_KEY":
        #     return list(self._ids_colon)

        if phase == "AFTER_PARAMS_KEY":
            return list(self._ids_quote)

        if phase == "AFER_PARAM_KEY_CLOSE_QUOT":
            return list(self._ids_colon)

        if phase == "IN_PARAMS_OBJ":
            return list(self._ids_open_brace)

        if phase == "IN_PARAM_KEY":
            return list(self._ids_quote)

        if phase == "IN_PARAM_KEY_NAME":
            param = state.current_param
            if not param:
                return list(self._ids_quote)
            target = param.name
            remaining = target[len(state.param_key_so_far):]
            if not remaining:
                return list(self._ids_quote)
            valid = self.vocab.get_ids_with_prefix(remaining)
            return valid or list(self._ids_quote)

        # if phase == "AFTER_PARAM_KEY_NAME":
        #     return list(self._ids_quote)

        if phase == "AFTER_PARAM_KEY":
            return list(self._ids_colon)

        if phase == "IN_STRING_OPEN_QUOTE":
            return (self._ids_quote)

        if phase == "IN_STRING_VALUE":
            if state.string_len >= self.max_string_len:
                print("CAP HIT")
                return list(self._ids_quote)
            return list(self.vocab.id_to_token)

        if phase == "IN_NUMBER_VALUE":
            valid_in_number: list[int] = list(self._ids_digits)
            if not state.number_has_dot:
                valid_in_number.extend(self._ids_dot)
            if not state.number_started:
                valid_in_number.extend(self._ids_minus)
            valid_in_number.extend(self._ids_comma)
            valid_in_number.extend(self._ids_close_brace)
            return list(set(valid_in_number))

        if phase == "IN_BOOLEAN_VALUE":
            return list(self._ids_true) + list(self._ids_false)

        if phase == "AFTER_PARAM_VALUE":
            if state.param_index + 1 < len(state.fn_def.parameters):
                return list(self._ids_comma)
            else:
                return list(self._ids_close_brace)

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
        masked = np.full_like(logits, fill_value=-np.inf)
        valid = np.array(valid_token_ids, dtype=np.int64)
        valid = valid[valid < len(masked)]
        if len(valid) > 0:
            masked[valid] = logits[valid]
        return masked
