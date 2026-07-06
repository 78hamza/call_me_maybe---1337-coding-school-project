import sys
import logging
from collections import deque


from llm_sdk.llm_sdk import Small_LLM_Model
from src.pipeline import (function_calling_generation,
                          write_output_result,
                          get_vocab_path)
from src.models import FunctionCall


logger = logging.getLogger(__name__)


def read_args(required_flags: set[str]) -> list[str]:
    """Reads the argument from the input, and checking them with
    the required arguments.

    Args:
        required_args (list[str]): A list if required arguments

    Returns:
        list[str]: A list of readed arguments

    ___________________________________________
    If an argument is missed, we exit with 1 status plus a clear message
    """
    res: list[str] = []
    seen: list[str] = []

    for i in range(1, len(sys.argv)):
        arg = sys.argv[i]
        if arg in required_flags:
            seen.append(arg)
        res.append(arg)

    return res


def parse_args(args_list: list[str],
               allowed_flags: set[str]) -> dict[str, str]:
    """Parse arguments that already wratpped in a list.

    Args:
        args_list (list[str]): list of arguments

    Returns:
        dict[str, str]: A dict representing each flag with its value
    """
    res: dict[str, str] = {}

    # i will use a queue in this version
    queue = deque(args_list)
    for _ in range(len(queue) // 2):
        k = queue.popleft()
        v = queue.popleft()
        res[k] = v

    flags = [f for f in res.keys()]

    for f in flags:
        if f not in allowed_flags:
            raise ValueError(
                f'Invalid flag "{f}"'
            )

    return res


def run_pipline(args_mapped: dict[str, str]) -> None:
    """Runs the pipline module

    Args:
        args_mapped: A dict of arguments mapped flag -> its value
    """
    llm = Small_LLM_Model()

    def_fn_def_path = 'src/data/input/functions_definition.json'
    fn_def_path: str = args_mapped.get('--functions_definition',
                                       def_fn_def_path)

    def_input_path = 'src/data/input/function_calling_tests.json'
    input_file: str = args_mapped.get('--input', def_input_path)

    def_output_path = 'src/data/output/function_calling_results.json'
    output: str = args_mapped.get('--output', def_output_path)

    vocab_path: str = get_vocab_path(llm)
    res: list[FunctionCall] = function_calling_generation(
        llm,
        vocab_path,
        fn_def_path,
        input_file,
    )

    write_output_result(res, output)
    logger.info("The file %r is ready in %r",
                args_mapped.get('--output'), output)


if __name__ == "__main__":
    format_log = "%(asctime)s - %(filename)s - %(levelname)s - %(message)s"
    logging.basicConfig(filename='call_Me_Maybe_Logs.log',
                        level=logging.INFO,
                        format=format_log)

    console = logging.StreamHandler()
    console.setLevel(logging.ERROR)
    logging.getLogger().addHandler(console)
    allowed_flags = {
        "--functions_definition",
        "--input",
        "--output"
    }
    try:
        args_list: list[str] = read_args(allowed_flags)
        args: dict[str, str] = parse_args(args_list, allowed_flags)
        run_pipline(args)
        sys.exit(0)
    except Exception as e:
        logger.error("ERROR: %s", e)
        sys.exit(1)
