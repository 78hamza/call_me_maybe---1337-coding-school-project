import sys
import logging
from collections import deque


from llm_sdk import Small_LLM_Model
from pipeline import (load_function_definition, find_file,
                      function_calling_generation,
                      write_output_result,
                      get_vocab_path)
from models import FunctionDefinition, FunctionCall


logger = logging.getLogger(__name__)


def check_flag(flag: str) -> bool:
    return flag.startswith('-')


def read_args(required_flags: list[str]) -> list[str]:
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

    for flag in required_flags:
        if flag not in seen:
            raise ValueError(f"Missing flag {flag}")
    return res


def parse_args(args_list: list[str]) -> dict[str, str]:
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

    return res


def run_pipline(args_mapped: dict[str, str]) -> None:
    """Runs the pipline module

    Args:
        args_mapped: A dict of arguments mapped flag -> its value
    """
    llm = Small_LLM_Model()

    fn_def_path: str | None = find_file(
        args_mapped.get('-functions_definition'),
        search_root="src/data"
        )
    input_file: str | None = find_file(
        args_mapped.get('-input'),
        search_root="src/data"
    )
    output: str | None = args_mapped.get('-output')
    vocab_path: str = get_vocab_path(llm)
    res: list[FunctionCall] = function_calling_generation(
        llm,
        vocab_path,
        fn_def_path,
        input_file,
    )

    write_output_result(res, output)
    logger.info("The file %r is ready in %r",
                args_mapped.get('-output'), output)


if __name__ == "__main__":
    logging.basicConfig(filename='call_Me_Maybe_Logs.log',
                        level=logging.INFO,
                        format="%(asctime)s - %(filename)s - %(levelname)s - %(message)s")
    required_args = [
        "-functions_definition",
        "-input",
        "-output"
    ]
    try:
        args_list: list[str] = read_args(required_args)
        args: dict[str, str] = parse_args(args_list)
        run_pipline(args)
        sys.exit(0)
    except Exception as e:
        logger.error("ERROR: %s", e)
        sys.exit(1)
