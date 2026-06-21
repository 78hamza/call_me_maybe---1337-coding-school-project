from llm_sdk import Small_LLM_Model
import json


def get_vocab(llm: Small_LLM_Model, file_path):
    file = llm.get_path_to_vocab_file()

    with open(file, 'r') as f:
        data = json.load(f)

    with open(file_path, 'w') as f:
        json.dump(data, f)

llm = Small_LLM_Model()
file_path = "vocab.json" 

get_vocab(llm, file_path)