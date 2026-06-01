"""Tests for src/models.py."""

import pytest
from pydantic import ValidationError

from src.models import FunctionCall, FunctionDefinition, FunctionParameter


class TestFunctionParameter:
    def test_valid_types(self) -> None:
        for t in ("number", "string", "boolean", "integer"):
            assert FunctionParameter(name="x", type=t).type == t

    def test_invalid_type_raises(self) -> None:
        with pytest.raises(ValidationError):
            FunctionParameter(name="x", type="array")


class TestFunctionDefinition:
    def _raw(self) -> dict:  # type: ignore[type-arg]
        return {
            "name": "fn_add_numbers",
            "description": "Add two numbers.",
            "parameters": {"a": {"type": "number"}, "b": {"type": "number"}},
            "returns": {"type": "number"},
        }

    def test_from_raw_basic(self) -> None:
        fn = FunctionDefinition.from_raw(self._raw())
        assert fn.name == "fn_add_numbers"
        assert [p.name for p in fn.parameters] == ["a", "b"]

    def test_missing_description_defaults(self) -> None:
        raw = self._raw()
        del raw["description"]
        assert FunctionDefinition.from_raw(raw).description == ""

    def test_missing_name_raises(self) -> None:
        raw = self._raw()
        del raw["name"]
        with pytest.raises(KeyError):
            FunctionDefinition.from_raw(raw)

    def test_no_parameters(self) -> None:
        raw = self._raw()
        raw["parameters"] = {}
        assert FunctionDefinition.from_raw(raw).parameters == []


class TestFunctionCall:
    def test_model_dump_keys(self) -> None:
        fc = FunctionCall(prompt="p", name="fn", parameters={"a": 2.0})
        assert set(fc.model_dump().keys()) == {"prompt", "name", "parameters"}