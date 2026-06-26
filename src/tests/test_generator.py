from src.generator import FunctionCallGenerator
from src.pipeline import load_prompt, load_function_definition
from src.models import FunctionDefinition
from llm_sdk import Small_LLM_Model
from src.vocabulary import Vocabulary
import json


def test_select_functions():
    llm = Small_LLM_Model()
    vocab_path = llm.get_path_to_vocab_file()
    vocab = Vocabulary(vocab_path)
    fn_def = load_function_definition("src/data/input/functions_definition.json")
    func_caller = FunctionCallGenerator(llm, vocab, fn_def)
    expected_fn: list[dict[str, str]] = {}
    with open('src/tests/func_calling_expected_funcs.json', 'r') as f:
        expected_fn = json.load(f)

    for i in expected_fn:
        selected_fun = func_caller.select_function(i.get('prompt'))
        assert selected_fun.name == i.get('expected_function')


def test_funcCall_generation():
    pass

