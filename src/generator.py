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
from typing import Any


from models import FunctionDefinition


def build_selection_prompt(
        user_prompt: str,
        functions: FunctionDefinition
        ) -> str:
    """Build the prompt used to select which function matches teh request.

    Args:
        user_prompt: The original natural-language user request.
        funtions: All available :call:`FunctionDefinition`

    Returns:
        A formed strig ready for tokenisation
    """
    fn_list: str = "\n".join("- {fn.name}: {fn.description}"
                             for fn in functions)
    return (
        "You are a function selector ."
        "Given a user request, output only the name of the best matching "
        "function from this list:\n\n"
        f"{fn_list}\n\n"
        f"user request: {user_prompt}"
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
    pass