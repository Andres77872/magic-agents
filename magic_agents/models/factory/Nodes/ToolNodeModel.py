import re
from typing import Any

from pydantic import field_validator

from magic_agents.models.factory.Nodes.BaseNodeModel import BaseNodeModel


_FUNCTION_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class ToolNodeModel(BaseNodeModel):
    """Schema-only tool node model.

    The ``tool`` payload is a raw OpenAI-compatible function tool object. This
    model validates the minimum backend contract but preserves the object shape
    unchanged for provider ``tools=`` passthrough. Only ``function.name`` is
    required, as in the OpenAI function tool: ``description`` and
    ``parameters`` are optional, and every other key (``strict``) is passed
    through as given.
    """

    tool: dict[str, Any]

    @field_validator("tool")
    @classmethod
    def validate_tool_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        if value.get("type") != "function":
            raise ValueError('tool.type must be "function"')

        function = value.get("function")
        if not isinstance(function, dict):
            raise ValueError("tool.function must be an object")

        name = function.get("name")
        if not isinstance(name, str) or not _FUNCTION_NAME_PATTERN.fullmatch(name):
            raise ValueError("tool.function.name must match ^[a-zA-Z0-9_-]{1,64}$")

        if "description" in function and not isinstance(function["description"], str):
            raise ValueError("tool.function.description must be a string when given")

        if "parameters" in function:
            parameters = function["parameters"]
            if not isinstance(parameters, dict) or parameters.get("type") != "object":
                raise ValueError('tool.function.parameters must be an object JSON Schema with type "object" when given')

        if "strict" in function and not isinstance(function["strict"], bool):
            raise ValueError("tool.function.strict must be a boolean when given")

        return value
