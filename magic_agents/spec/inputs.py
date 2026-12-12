"""Named graph inputs: a ``user_input`` node with ``data.input`` declares one.

The caller passes values as ``build(spec, ..., inputs={name: value})``. A value
must have the shape of the port type the input declares:

| Port | Value |
| --- | --- |
| ``TEXT``, ``CONTEXT`` | a string |
| ``JSON`` | any JSON value |
| ``SCHEMA`` | a JSON object (a JSON Schema) |
| ``MESSAGES`` | a list of chat messages (objects with a ``role``) or a ModelChat |
| ``TOOL`` | a list of function tool definitions (``{"type": "function", "function": {...}}``), the same schema-only tools a ``node_tool`` emits |
| ``IMAGE``, ``FILE`` | a list |
| ``ANY``, ``AUDIO``, ``SKILL`` and custom types | anything |

Values are data: ``{{env.NAME}}`` in a value or a ``default`` is not resolved.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Optional

from pydantic import ValidationError

from magic_agents.registry import PortType


def _json_value(value: Any) -> Optional[str]:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        return f'is not a JSON value ({exc})'
    return None


def _text(value: Any) -> Optional[str]:
    return None if isinstance(value, str) else f'must be a string, got {type(value).__name__}'


def _schema(value: Any) -> Optional[str]:
    if not isinstance(value, dict):
        return f'must be a JSON Schema object, got {type(value).__name__}'
    return _json_value(value)


def _messages(value: Any) -> Optional[str]:
    if type(value).__name__ == 'ModelChat':
        return None
    if not isinstance(value, list):
        return f'must be a list of chat messages, got {type(value).__name__}'
    for index, message in enumerate(value):
        if not isinstance(message, dict) or not isinstance(message.get('role'), str):
            return f'item {index} must be a message object with a role'
    return None


def _tools(value: Any) -> Optional[str]:
    from magic_agents.models.factory.Nodes.ToolNodeModel import ToolNodeModel
    if not isinstance(value, list):
        return f'must be a list of tool definitions, got {type(value).__name__}'
    for index, tool in enumerate(value):
        if not isinstance(tool, dict):
            return f'item {index} must be a tool definition object'
        try:
            ToolNodeModel(tool=tool)
        except ValidationError as exc:
            reasons = '; '.join(item['msg'] for item in exc.errors(include_input=False, include_url=False))
            return f'item {index} is not a valid tool definition: {reasons}'
    return None


def _list(value: Any) -> Optional[str]:
    return None if isinstance(value, list) else f'must be a list, got {type(value).__name__}'


_CHECKS: dict[str, Callable[[Any], Optional[str]]] = {
    PortType.TEXT: _text,
    PortType.CONTEXT: _text,
    PortType.JSON: _json_value,
    PortType.SCHEMA: _schema,
    PortType.MESSAGES: _messages,
    PortType.TOOL: _tools,
    PortType.IMAGE: _list,
    PortType.FILE: _list,
}


def value_shape_error(port: str, value: Any) -> Optional[str]:
    """Why ``value`` cannot be a value of port type ``port``, or None when it can."""
    check = _CHECKS.get(port)
    return check(value) if check is not None else None
