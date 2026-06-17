import json
from models import FunctionDefinition


def load_function(file: str):
    with open(file, 'r') as f:
        data = json.load(f)

    res: list[FunctionDefinition] = []
    for i in data:
        res.append(FunctionDefinition.from_raw(i))
    
    return res


if __name__ == "__main__":
    file = '/Users/hbouzian/cursus_coding/call_me_maybe/src/data/input/functions_definition.json'
    print(load_function(file))
