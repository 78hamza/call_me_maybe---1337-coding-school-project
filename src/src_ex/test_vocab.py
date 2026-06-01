"""Tests for src/vocabulary.py."""

import json
import tempfile

import pytest

from src.vocabulary import Vocabulary


@pytest.fixture()
def vocab_file() -> str:
    data = {
        "90": "{", "92": "}", "314": " {", "1": '"', "11": ",", "25": ":",
        "99230": "fn_add_numbers", "17": "2", "18": "3", "1272": "40",
        "12": "-", "13": ".", "65": "a",
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as fh:
        json.dump(data, fh)
        return fh.name


class TestVocabulary:
    def test_loads_all(self, vocab_file: str) -> None:
        assert len(Vocabulary(vocab_file)) == 13

    def test_id_to_token(self, vocab_file: str) -> None:
        v = Vocabulary(vocab_file)
        assert v.id_to_token[90] == "{"
        assert v.id_to_token[314] == " {"

    def test_prefix_index_strips_space(self, vocab_file: str) -> None:
        v = Vocabulary(vocab_file)
        ids = v.get_ids_starting_with("{")
        assert 90 in ids and 314 in ids

    def test_exact_string(self, vocab_file: str) -> None:
        v = Vocabulary(vocab_file)
        assert 99230 in v.get_ids_for_exact_string("fn_add_numbers")

    def test_decode(self, vocab_file: str) -> None:
        v = Vocabulary(vocab_file)
        assert v.decode_ids([90, 1, 65, 1]) == '{"a"'

    def test_missing_char(self, vocab_file: str) -> None:
        assert Vocabulary(vocab_file).get_ids_starting_with("Z") == []