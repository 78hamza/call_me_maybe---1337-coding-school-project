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


@pytest.fixture()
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


def test_get_ids_starting_with(small_vocab: Vocabulary) -> None:
    assert sorted(small_vocab.get_ids_starting_with('{')) == [90, 314, 5212]
    assert small_vocab.get_ids_starting_with('?') == []
    assert sorted(small_vocab.get_ids_starting_with('n')) == [606, 829]


def test_ids_for_exact_string(small_vocab: Vocabulary) -> None:
    assert sorted(small_vocab.get_ids_for_exact_string('{')) == [90, 314]
    assert sorted(small_vocab.get_ids_for_exact_string('name')) == [606, 829]


def test_get_ids_with_prefix(small_vocab: Vocabulary) -> None:
    result = small_vocab.get_ids_with_prefix('_add')
    assert 2891 in result


def test_decode_ids(small_vocab: Vocabulary) -> None:
    assert small_vocab.decode_ids([90]) == "{"
