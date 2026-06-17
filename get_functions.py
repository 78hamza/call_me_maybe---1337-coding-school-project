import json
from src.models import FunctionDefinition


def load_function(file: str):
    with open(file, 'r') as f:
        data = json.load(f)
    print(data)


if __name__ == "__main__":
    file = 'src/data/input/functions_definition.json'
    print(load_function(file))
    