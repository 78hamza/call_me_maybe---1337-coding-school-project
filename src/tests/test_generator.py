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
    prompts = load_prompt("src/tests/func_calling_expected_funcs.json")

    # ready_to_dump: list[dict[str, str]] = []
    # for i in prompts:
    #     json_object: dict[str, str] = {}
    #     json_object['prompt'] = i
    #     json_object['expected_function'] = None
    #     ready_to_dump.append(json_object)

    # with open("src/tests/func_calling_expected_funcs.json", 'w') as f:
    #     json.dump(ready_to_dump, f, indent=4)

    fn_def = load_function_definition("src/data/input/functions_definition.json")

    func_caller = FunctionCallGenerator(llm, vocab, fn_def)

    # prompts = load_prompt("src/data/input/function_calling_tests.json")

    func_caller = FunctionCallGenerator(llm, vocab, fn_def)
    # res_fun = []

    expected_fn: list[dict[str, str]] = {}

    with open('src/tests/func_calling_expected_funcs.json', 'r') as f:
        expected_fn = json.load(f)

    for i in expected_fn:
        selected_fun = func_caller.select_function(i.get('prompt'))
        assert selected_fun.name is i.get('func_calling_expected_funcs.json')


def test_funcCall_generation():
    pass


test_select_functions()
