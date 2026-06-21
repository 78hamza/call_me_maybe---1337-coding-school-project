from vocabulary import Vocabulary
from models import FunctionCall, FunctionDefinition
from llm_sdk import Small_LLM_Model
from generator import FunctionCallGenerator
import logging


import json


logger = logging.getLogger(__name__)


class Pipline:
    def __init__(
        self,
        llm: Small_LLM_Model,
        vocab: Vocabulary,
        fn_def_path: str,
        prompts_path: str,
        output_path: str
    ) -> None:
        self.llm: Small_LLM_Model = llm
        self.vocab: Vocabulary = vocab
        self.generator =
        self.fn_def_path: str = fn_def_path
        self.prompts_path: str = prompts_path
        self.output_path: str = output_path
        self.prompts: list[str] = []

    def load_prompts(self) -> None:
        try:
            with open(self.prompts_path, 'r') as f:
                prompts_data = json.load(f)

                for k in prompts_data:
                    self.prompts.append(prompts_data.get(k, ""))
        except Exception as e:
            logger.error("Prompts loading error: %s", e)

    def generate(self) -> list[FunctionCall]:
        res: list[FunctionCall] = []
        for p in self.prompts:
            res.append(self.)



