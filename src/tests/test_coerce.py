"""
test_coerce.py

Test the :class::_coerce static method function
The function takes:
    value: Any
    type_str: str
Returns value

The function takes this value and casting it regarding to the type_str
parameter.

The test will cover casting the value with different types,
also we checks if the types are invalid the value must stay unchanged.
"""


from src.generator import FunctionCallGenerator


import pytest
from typing import Any


TESTS: tuple[tuple[Any, Any, Any], ...] = (
    (23, "string", "23"),
    (12, "number", 12.0),
    (-7, "string", "-7"),
    (0, "string", "0"),
    (3.14, "string", "3.14"),
    ("45", "number", 45.0),
    ("-9", "number", -9.0),
    (100, "number", 100.0),
    (True, "string", "True"),
    (0, "number", 0.0),
    ("true", "boolean", True),
    ("false", "boolean", False),
    ("True", "boolean", True),
    ("False", "boolean", False),
)


@pytest.mark.parametrize(
    ('value', 'type_str', 'casted_value'),
    TESTS
)
def test_coerce(value: Any, type_str: str, casted_value: Any) -> None:
    assert FunctionCallGenerator._coerce(value, type_str) == casted_value
