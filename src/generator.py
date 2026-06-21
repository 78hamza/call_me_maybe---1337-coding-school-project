"""
generator.py

Runs the LLM and the constrained decoder to produce one FunctionCall
per natural-language pompt.

Two algorithms:
Phase A: Function selection (1 forward pass)
    Build a prompt listing all available function. Constrains the logits
    to only function-name tokens. argmax -> the chosen FunctionDefinition.

Phase B: Argument extraction (N forward pass)
    Build a prompt describing the function schema.
    Run the autoregressive loop until the state machine
    reaches DONE, the accumulated state.generated_text
    is valid JSON by construction

SDK contract:
- encode(text) returns a torch.Tensor of shape (1,N). we convert
it to list[int] with [0].tolist() immediatly.
- get_logits_from_input_ids(list[int]) returns a plain list[float]
already sliced to the last position (the next-token distribution)
"""

import json
# import re
import logging
from typing import Any

from get_functions_as_list import load_function
import numpy as np


from llm_sdk import Small_LLM_Model
from models import FunctionDefinition
from models import FunctionCall
from vocabulary import Vocabulary
from constrained_decoder import GenerationState, ConstrainedDecoder


logger = logging.getLogger(__name__)


def build_selection_prompt(
        user_prompt: str,
        functions: list[FunctionDefinition]
        ) -> str:
    """Build the prompt used to select which function matches teh request.

    Args:
        user_prompt: The original natural-language user request.
        funtions: All available :call:`FunctionDefinition`

    Returns:
        A formed strig ready for tokenisation
    """
    fn_list: str = "\n".join(f"- {fn.name}: {fn.description}"
                             for fn in functions)
    return (
        "You are a function selector ."
        "Given a user request, output only the name of the best matching "
        "function from this list:\n\n"
        f"{fn_list}\n\n"
        f"user request: {user_prompt}\n\n"
        "Function name: "
    )


def build_extraction_prompt(
        user_prompt: str,
        fn_def: FunctionDefinition,
        ) -> str:
    """Build the prompt used to extract typed arguments from a request.

    Args:
        user_prompt: The orginal natural-language from the user request.
        fn_def: the selected function :class:`FunctionDefinition`

    Returns;
        a formatted string ready for tokenisation
    """
    params_desc = ", ".join(f"{p.name} ({p.type})"
                            for p in fn_def.parameters)
    return (
        "Extract the function call arguments from the user request."
        f"Function: {fn_def.name}"
        f"Parameters: {params_desc}"
        f"Description: {fn_def.description}\n\n"
        f"User request: {user_prompt}\n\n"
        "Output JSON:"
    )


class FunctionCallGenerator:
    def __init__(
            self,
            llm: Small_LLM_Model,
            vocab: Vocabulary,
            functions: list[FunctionDefinition],
            max_new_tokens: int = 256
    ) -> None:
        self.llm: Small_LLM_Model = llm
        self.vocab: Vocabulary = vocab
        self.functions = functions
        self.max_new_tokens: int = max_new_tokens

    def _encode(self, text: str) -> list[int]:
        """Encode *text* to a plain list of token ids.

        The real SDK's `encode` takes a text (string) and return a torch.Tensor
        of shape (1, N), what we do is transform it into a plain list of ints.

        Args:
            text: The text to tokenise.

        Returns:
            A plain ``list`` of token IDs.
        """
        input_ids = self.llm.encode(text)
        return list(input_ids[0].tolist())

    def _next_token_logits(self, input_ids: list[int]) -> np.ndarray:
        """Run one LLM forward pass and return the next-token logits.

        The SDK is already returns a list[float] sliced to the last position
        what we do is simply wrap this result in numpy array.

        Args:
            input_ids: list[int] of token Ids.

        Returns:
            1-D float32 numpy array object of shape (vocab_size,)
        """
        logits = self.llm.get_logits_from_input_ids(input_ids)
        return np.array(logits, dtype=np.float32)

    def select_function(self, user_prompt: str) -> FunctionDefinition:
        """Use LLM forward pass to pick the best matching function.

        The logits are constrained to only function-name token IDs:
        argmax over those positions gives the model's choice.

        Args:
            user_prompt: The original user request.

        Returns:
            The chosen :class:`FunctionDefinition`
        """

        prompt_text = build_selection_prompt(user_prompt, self.functions)

        # JUST TO GET THE VOCAB_SIZE (wasted forward pass)
        input_ids = self._encode(prompt_text)
        logits = self._next_token_logits(input_ids)
        vocab_size = len(logits)

        accumulated: str = ""
        for _ in range(self.max_new_tokens):
            candidates = [fn for fn in self.functions
                          if fn.name.startswith(accumulated)]
            if len(candidates) == 1:
                logger.info("Selected %r for prompt %r",
                            candidates[0].name, user_prompt)
                return candidates[0]

            acc_ids = self._encode(accumulated) if accumulated else []

            valid_ids = []
            for fn in candidates:
                name_ids = self._encode(fn.name)
                if len(name_ids) > len(acc_ids):
                    valid_ids.append(name_ids[len(acc_ids)])

            valid_ids = [tid for tid in set(valid_ids)
                         if tid < vocab_size]

            input_ids = self._encode(prompt_text + accumulated)
            logits = self._next_token_logits(input_ids)
            masked = np.full(vocab_size, -np.inf, dtype=np.float32)
            masked[valid_ids] = logits[valid_ids]
            chosen_id = int(np.argmax(masked))
            chosen_str = self.vocab.id_to_token.get(chosen_id, "").lstrip('Ġ')
            accumulated += chosen_str

        # fall-back
        candidates = [fn for fn in self.functions
                      if fn.name.startswith(accumulated)]
        res = candidates[0] if candidates else self.functions[0]
        logger.info("Selected %r for prompt %r",
                    candidates[0].name, user_prompt)
        return res

    def generate_json(
            self,
            user_prompt: str,
            fn_def: FunctionDefinition
    ) -> str:
        """Generate the full JSON call string using contrained decoding.

        Args:
            user_prompt: str The original user request.
            fn_def: :class:`FunctionDefinition` the selected
            function definition

        Returns:
            A JSON string
        """

        prompt_text = build_extraction_prompt(user_prompt, fn_def)
        print(prompt_text, end='\n\n')
        input_ids = self._encode(prompt_text)

        decoder = ConstrainedDecoder(self.vocab, fn_def)
        state = GenerationState(fn_def)

        generated_ids: list[int] = []
        for _ in range(self.max_new_tokens):
            logits = self._next_token_logits(input_ids + generated_ids)
            valid = decoder.get_valid_token_ids(state)
            masked = decoder.mask_logits(logits, valid)

            if np.all(np.isneginf(masked)):
                logger.debug("loop breaked, masked is not!")
                break

            next_id = int(np.argmax(masked))
            token_str = self.vocab.id_to_token.get(next_id, "")

            if not token_str:
                break

            generated_ids.append(next_id)

            state.advance(token_str)

            if state.is_done():
                break

        text = state.generated_text.replace('Ġ', ' ').replace('Ċ', '\n')
        return text

    def generate(self, user_prompt: str) -> FunctionCall:
        """Full pipline, select function -> generate json
        -> FunctionCall

        Args:
            user_prompt: the original user request

        Returns:
            A :class:FunctionCall with typed parameters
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
            fn_def: FunctionDefinition
    ) -> dict[str, Any]:
        try:
            parsed = json.loads(json_str)
            raw_params: dict[str, Any] = parsed.get('parameters', {})
        except Exception as e:
            logger.error("JSON parse error: %s | raw=%r", e, json_str)

        res: dict[str, Any] = {}
        for param in fn_def.parameters:
            if param.name not in raw_params:
                logger.warning("Missing param %r in output.", param.name)
                continue
            res[param.name] = self._coerce(raw_params[param.name], param.type)
        return res

    @staticmethod
    def _regex_fallback(
        text: str,
        fn_def: FunctionDefinition
    ) -> dict[str, Any]:
        """emergency extraction with regex when json.loads fails

        The only use of re module in the project, and only as post processing
        recovery.

        Args:
            text: the malformed JSON string.
            fn_def: used to know which params to look for.

        Returns:
            Best effort dict of parameter name -> raw value.
        """
        pass

    @staticmethod
    def _coerce(value: Any, type_str: str) -> Any:
        """Coerce a raw JSON value to the declared parameter type.

        Args:
            value: the value as parsed
            type_str: the declared type
        """
        try:
            if type_str == "string":
                return str(value)
            if type_str == "integer":
                return int(value)
            if type_str == "number":
                return float(value)
            if type_str == "boolean":
                if isinstance(value, bool):
                    return value
                return str(value).lower() == "true"
        except (ValueError, TypeError):
            pass
        return value


if __name__ == "__main__":
    # logging.basicConfig(level=logging.DEBUG)

    # here we testing the selection function

    llm = Small_LLM_Model()
    vocab_path = llm.get_path_to_vocab_file()
    vocab = Vocabulary(vocab_path)
    file_func = 'functions_definition.json'
    functions = load_function(file_func)
    func_gene = FunctionCallGenerator(llm, vocab, functions)
    user_prompt = "What is the sum of 2 and 3?"
    res = func_gene.generate(user_prompt)
    print(res.parameters, res.name, res.parameters)