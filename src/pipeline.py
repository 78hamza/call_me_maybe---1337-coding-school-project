"""
pipline.py

File I/O and the main processing loop.

This module knows nothing about LLMs, tokens, logtis, or JSON grammars.
Its only responsabilities:

    1. Loads function_definiitons.json -> list[FunctionDefinition]
    2. loads prompts => list[str]
    3. for each prompt call generator -> FunctionCall
    4. catch per-prompt failure gracefully (log + skip, never crach)
    5. write function_calling_results.json
"""

import os
from vocabulary import Vocabulary
from models import FunctionCall, FunctionDefinition
from llm_sdk import Small_LLM_Model
from generator import FunctionCallGenerator
import logging
from typing import Any


import json


logger = logging.getLogger(__name__)


def load_function_definition(file_path: str) -> list[FunctionDefinition]:
    """Loads function definition from the `functinons_definition.json`

    Args:
        file_path: the absolute path in the function definition path

    Returns:
        list of :class:`FunctionDefinition`
    """
    res: list[FunctionDefinition] = []

    if not file_path:
        raise ValueError("The file path field is invalid !")

    with open(file_path, 'r') as f:
        data: list[dict[str, str]] = json.load(f)

    for raw in data:
        res.append(FunctionDefinition.from_raw(raw))

    if not res:
        logger.warning(
            "the %r is empty! please check the file is contains prompts",
            res
            )

    return res


def get_vocab_path(llm: Small_LLM_Model) -> str:
    """Get the vocab path for the vocabulary loads.

    Args:
        llm (Small_LLM_Model): the LLM model inside the llm_sdk

    Returns:
        The vocab path.
    """
    return llm.get_path_to_vocab_file()


def load_prompt(file_path: str) -> list[str]:
    """Access to the `function_calling_test.json` to fetch prompts.

    Args:
        file_path (str): the abasolute path into the
        `function_calling_test.json` file.

    Returns:
        list[str]: a list of prompts ready to be processed in the generator.
    """
    res: list[str] = []

    if not file_path:
        raise ValueError("The file path field is invalid !")

    # read the file first
    with open(file_path, 'r') as f:
        data: list[dict[str, str]] = json.load(f)

    for raw in data:
        res.append(raw.get('prompt', ""))

    if not res:
        logger.warning(
            "the %r is empty! please check the file is contains prompts",
            res
            )

    return res


def function_calling_generation(
    llm: Small_LLM_Model,
    vocab_path: str,
    fn_def_file_path: str,
    prompt_file_path: str
        ) -> list[FunctionCall]:
    """Loop through each prompt and generate a :class:`FunctionCall`

    Args:
        llm (Small_LLM_Model): The LLM model inside llm_sdk
        vocab_path (str): The absolut path to the vocab file.

    Returns:
        list[FunctionCall]: a list of :class:`FunctionCall` objects
    """
    res: list[FunctionCall] = []

    vocab = Vocabulary(vocab_path)
    functions = load_function_definition(fn_def_file_path)
    generator = FunctionCallGenerator(
        llm,
        vocab,
        functions,
    )

    prompts = load_prompt(prompt_file_path)
    for p in prompts:
        fn_calling = generator.generate(p)
        res.append(fn_calling)
        logger.info("Prompt %s generated", p)

    return res


def find_file(filename, search_root="."):
    for dirpath, dirnames, filenames in os.walk(search_root):
        if filename in filenames:
            return os.path.join(dirpath, filename)
    return None


def write_output_result(func_calling: list[FunctionCall], output_path: str) -> None:
    """Wrtie the final `function_calling_results.json`

    Args:
        func_calling (list[FunctionCall]): list of FunctionCall objects
        output_path: the path of the output file
    """
    res: list[dict[str, str]] = []

    for i in func_calling:
        raw: dict[str, str] = {}
        raw["prompt"] = i.prompt
        raw["name"] = i.name
        raw["parameters"] = i.parameters

        res.append(raw)

    # let's dump the dict objet into the ouput file
    with open(output_path, 'w') as f:
        json.dump(res, f, indent=4)



def experi():
    path = find_file("functions_definition.json")
    calling_path = find_file("function_calling_tests.json")
    llm = Small_LLM_Model()
    vocab_path = get_vocab_path(llm)
    output_file = "output_result.json"
    # res = load_function_definition(path)

    # for fn in res:
    #     print(fn.name, fn.description, fn.parameters, fn.returns)


    res = function_calling_generation(llm, vocab_path, path, calling_path)

    # for i in res:
    #     print(i.prompt, ' | ', i.name, ' | ', i.parameters, ' | ')

    write_output_result(res, output_file)


experi()
