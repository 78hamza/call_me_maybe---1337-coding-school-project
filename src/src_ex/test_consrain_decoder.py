"""Tests for src/constrained_decoder.py."""

import json
import tempfile

import numpy as np
import pytest

from src.constrained_decoder import ConstrainedDecoder, GenerationState
from src.models import FunctionDefinition
from src.vocabulary import Vocabulary


@pytest.fixture()
def vocab() -> Vocabulary:
    data = {
        "90": "{", "92": "}", "314": " {", "1": '"', "11": ",", "25": ":",
        "609": '"name"', "5137": '"parameters"', "264": '"a"', "293": '"b"',
        "99230": "fn_add_numbers", "17": "2", "18": "3", "1272": "40",
        "12": "-", "13": ".", "20": "4", "837": "true", "905": "false",
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as fh:
        json.dump(data, fh)
        path = fh.name
    return Vocabulary(path)


@pytest.fixture()
def fn_add() -> FunctionDefinition:
    return FunctionDefinition.from_raw({
        "name": "fn_add_numbers",
        "description": "Add two numbers.",
        "parameters": {"a": {"type": "number"}, "b": {"type": "number"}},
        "returns": {"type": "number"},
    })


class TestGenerationState:
    def test_initial(self, fn_add: FunctionDefinition) -> None:
        s = GenerationState(fn_add)
        assert s.phase == "START" and not s.is_done()

    def test_full_walk_reaches_done(self, fn_add: FunctionDefinition) -> None:
        s = GenerationState(fn_add)
        for tok in ["{", '"name"', ":", '"', "fn_add_numbers", '"', ",",
                    '"parameters"', ":", "{", '"a"', ":", "40", ",",
                    '"b"', ":", "3", "}", "}"]:
            s.advance(tok)
        assert s.is_done()


class TestConstrainedDecoder:
    def test_start_allows_brace(self, vocab: Vocabulary, fn_add: FunctionDefinition) -> None:
        dec = ConstrainedDecoder(vocab, fn_add)
        ids = dec.get_valid_token_ids(GenerationState(fn_add))
        assert 90 in ids or 314 in ids

    def test_mask_sets_neginf(self, vocab: Vocabulary, fn_add: FunctionDefinition) -> None:
        dec = ConstrainedDecoder(vocab, fn_add)
        logits = np.zeros(200_000, dtype=np.float32)
        valid = dec.get_valid_token_ids(GenerationState(fn_add))
        masked = dec.mask_logits(logits, valid)
        assert masked[999] == -np.inf
        for tid in valid:
            if tid < 200_000:
                assert masked[tid] == 0.0

    def test_number_phase_allows_digits(self, vocab: Vocabulary, fn_add: FunctionDefinition) -> None:
        dec = ConstrainedDecoder(vocab, fn_add)
        s = GenerationState(fn_add)
        for tok in ["{", '"name"', ":", '"', "fn_add_numbers", '"', ",",
                    '"parameters"', ":", "{", '"a"', ":"]:
            s.advance(tok)
        assert s.phase == "IN_NUMBER_VALUE"
        ids = dec.get_valid_token_ids(s)
        assert any(d in ids for d in vocab.get_ids_starting_with("4"))