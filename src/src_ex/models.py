"""
models.py
=========
Pydantic data contracts for the entire project.

Three classes, three purposes:
  - FunctionParameter  : one typed argument of a function
  - FunctionDefinition : a complete callable spec (from functions_definition.json)
  - FunctionCall       : one output row (written to function_calling_results.json)

This module knows nothing about LLMs, tokens, files, or generation.
It is pure data shape + validation. Every other module depends on it.
"""

from typing import Any

from pydantic import BaseModel, field_validator


class FunctionParameter(BaseModel):
    """One argument of a callable function.

    Attributes:
        name: The argument identifier, e.g. "a", "b", "s", "name".
        type: The JSON type string. One of "number", "string",
              "boolean", "integer".
    """

    name: str
    type: str

    @field_validator("type")
    @classmethod
    def type_must_be_valid(cls, v: str) -> str:
        """Reject any type string not in the allowed set.

        Args:
            v: The raw value of the ``type`` field.

        Returns:
            The validated value unchanged.

        Raises:
            ValueError: If *v* is not a recognised JSON type.
        """
        allowed = {"number", "string", "boolean", "integer"}
        if v not in allowed:
            raise ValueError(
                f"Parameter type {v!r} is not valid. "
                f"Expected one of {sorted(allowed)}."
            )
        return v


class FunctionDefinition(BaseModel):
    """Complete specification of one callable function.

    Loaded from ``functions_definition.json`` via :meth:`from_raw`.

    Attributes:
        name:        The function identifier, e.g. ``"fn_add_numbers"``.
        description: Natural-language description used in prompts.
        parameters:  Ordered list of :class:`FunctionParameter` objects.
        returns:     Dict describing the return type, e.g. ``{"type": "number"}``.
    """

    name: str
    description: str
    parameters: list[FunctionParameter]
    returns: dict[str, str]

    @classmethod
    def from_raw(cls, raw: dict[str, Any]) -> "FunctionDefinition":
        """Build a :class:`FunctionDefinition` from one JSON dict entry.

        The JSON stores parameters as a nested dict::

            {"a": {"type": "number"}, "b": {"type": "number"}}

        This method flattens it into an ordered list so the rest of the
        code can iterate with ``param.name`` and ``param.type``.

        Args:
            raw: A single dict parsed from ``functions_definition.json``.

        Returns:
            A fully-validated :class:`FunctionDefinition`.

        Raises:
            KeyError:   If the ``"name"`` key is missing.
            ValueError: If a parameter type is invalid.
        """
        raw_params: dict[str, dict[str, str]] = raw.get("parameters", {})
        parameters = [
            FunctionParameter(name=param_name, type=param_info["type"])
            for param_name, param_info in raw_params.items()
        ]
        return cls(
            name=raw["name"],
            description=raw.get("description", ""),
            parameters=parameters,
            returns=raw.get("returns", {"type": "string"}),
        )


class FunctionCall(BaseModel):
    """One row of the output file ``function_calling_results.json``.

    Attributes:
        prompt:     The original natural-language request.
        name:       The chosen function name.
        parameters: Argument name -> typed value mapping. Values are already
                    coerced to the declared type (float for number, str for
                    string, bool for boolean).
    """

    prompt: str
    name: str
    parameters: dict[str, Any]