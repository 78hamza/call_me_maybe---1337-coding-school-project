from llm_sdk import Small_LLM_Model
from pipeline import *
import sys
import logging
from collections import deque


logger = logging.getLogger(__name__)


def check_flag(flag: str) -> bool:
    return flag.startswith('-')


def read_args(required_args: list[str]) -> list[str]:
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

    for i in range(1, len(sys.argv)):
        arg = sys.argv[i]
        if arg not in required_args:
            logger.error("Argument %r is missing", arg)
        res.append(arg)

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



if __name__ == "__main__":
    pass