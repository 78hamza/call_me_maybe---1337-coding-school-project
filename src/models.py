"""
file: models.py

Pydantic data contracts for the entire project.

Three classe:
    - FunctionParameters: one type argument of a function
    - FunctionDefinition: a complete callable spec
    - FunctionCall : one output row (written to function_calling_results.json)
"""


from typing import Any
from pydantic import BaseModel, field_validator


class FunctionParameter(BaseModel):
    """One argument of a callable function

    Attributes:
        name: The argument identifier, e.g. "a", "b", "s", "name"
        type: The Json type string. One of "number", "string",
        "Integer", "boolean"
    """

    name: str
    type: str

    @field_validator("type")
    @classmethod
    def type_must_be_valid(cls, v: str) -> str:
        """Reject any type string not in the allowed set

        Args:
            v (str): _description_

        Returns:
            The validated value unchanged.
        Raises:
            ValueError: if v is not a recognised Json type.
        """
        allowed = {"number", "string", "boolean", "integer"}
        if v not in allowed:
            raise ValueError(
                f"Parameter type {v!r} is not allowe. ",
                f"Expected one of {sorted(allowed)}."
            )
        return v


class FunctionDefinition(BaseModel):
    pass


class FunctionCall(BaseModel):
    pass
