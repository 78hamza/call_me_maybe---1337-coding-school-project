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
import re
import logging
from typing import Any

from get_functions_as_list import load_function
import numpy as np


from llm_sdk import Small_LLM_Model
from models import FunctionDefinition
from vocabulary import Vocabulary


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
        """Use one LLM forward pass to pick the best matching function.

        The logits are constrained to only function-name token IDs:
        argmax over those positions gives the model's choice.

        Args:
            user_prompt: The original user request.

        Returns:
            The chosen :class:`FunctionDefinition`
        """

        prompt_text: str = build_selection_prompt(user_prompt, self.functions)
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
            logger.warning(
                "No function-name tokens found; using first function"
                )
            return self.functions[0]

        logits = self._next_token_logits(input_ids)
        vocab_size = len(logits)
        valid_ids = [tid for tid in all_valid if tid < vocab_size]

        masked = np.full(vocab_size, -np.inf, dtype=np.float32)
        masked[valid_ids] = logits[valid_ids]

        chosen_id = int(np.argmax(masked))
        chosen_str = self.vocab.id_to_token.get(chosen_id, "").strip('Ġ')


        # debug log
        for fn in self.functions:
            if fn.name == chosen_str or fn.name.startswith(chosen_str):
                print(chosen_str)
                logger.debug("Selected: %s (token_id=%d)", chosen_str, chosen_id)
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

    def select_function_loop(self, user_prompt: str) -> FunctionDefinition:
        prompt_text = build_selection_prompt(user_prompt, self.functions)
        # all_valid: list[int] = []

        # for fn in self.functions:
        #     ids = self.vocab.get_ids_for_exact_string(fn.name)
        #     if not ids:
        #         ids = self.vocab.get_ids_with_prefix(fn.name[:4])
        #     all_valid.extend(ids)

        input_ids = self._encode(prompt_text)
        logits = self._next_token_logits(input_ids)
        vocab_size = len(logits)

        accumulated: str = ""
        for _ in range(self.max_new_tokens):
            candidates = [fn for fn in self.functions
                          if fn.name.startswith(accumulated)]
            if len(candidates) == 1:
                return candidates[0]

            acc_ids = self._encode(accumulated) if accumulated else []

            valid_ids = []
            for fn in self.functions:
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
            chosen_str = self.vocab.id_to_token.get(chosen_id, "").strip('Ġ')
            accumulated += chosen_str




if __name__ == "__main__":
    # logging.basicConfig(level=logging.DEBUG)
    llm = Small_LLM_Model()
    vocab_path = llm.get_path_to_vocab_file()
    vocab = Vocabulary(vocab_path)
    file_func = '/home/hamzabouzian/dev/1337/42_projects/call_me_maybe/src/data/input/functions_definition.json'
    functions = load_function(file_func)
    func_gene = FunctionCallGenerator(llm, vocab, functions)
    user_prompt = "Reverse the string 'hello'"
    fn_def: FunctionDefinition = func_gene.select_function_loop(user_prompt)
    print(fn_def.name, fn_def.description)