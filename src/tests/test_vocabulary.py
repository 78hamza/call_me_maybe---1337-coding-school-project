"""
test_vocablary.py
---

Here we gonna test :class:Vocabulary

we have at least to do 4 tests with a small vocab,
we have to use pytest fixtures in this test_vocabulary module.
"""


import pytest
import json
import tempfile


from src.vocabulary import Vocabulary


# @pytest.fixture()
def small_vocab() -> Vocabulary:
    vocab_file = tempfile.NamedTemporaryFile(delete=False)
    vocab_data: dict[str, int] = {
        "{": 90,  "Ġ{": 314,  "}": 629,  "\"": 1,  ",": 11,  ":": 25,
        "Ġ{\"": 5212,  "\":": 788,
        "Ġname": 829,  "name": 606,
        "Ġfn": 5168,  "_add": 2891,  "_number": 5500,
    }
    vocab_path: str = vocab_file.name
    print(vocab_path)

    with open(vocab_path, 'w+') as f:
        json.dump(vocab_data, f)

    vocab = Vocabulary(vocab_path)
    return vocab


small_vocab()