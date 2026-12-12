"""Model roles: a ``client`` node with ``data: {"ref": "<role>"}`` and the binding
the caller passes for it as ``build(spec, ..., clients={"<role>": binding})``.

A binding carries everything a model profile decides, so a caller never edits
the graph to choose a model:

- the client: ``engine``, ``model``, ``api_info`` (credentials, ``base_url``
  and provider options, ``{{env.*}}`` placeholders allowed), ``endpoint``
  (``openai`` only) and ``extra_data`` (more client constructor options);
- every ``llm`` node the client feeds (its ``client`` input): ``max_tokens``,
  ``temperature``, ``top_p``, ``reasoning_effort``, ``timeout`` (seconds per
  provider request) and ``request_options`` (more provider request options);
- the conversation budget of those ``llm`` nodes: ``max_messages``,
  ``max_input_tokens`` and ``truncation_strategy``, applied to each ``chat``
  node that feeds them (and to the llm's own window when it has no chat).

A field the binding sets wins over the graph's value, ``null`` included (it
removes the graph's value); a field the binding leaves out keeps the graph's.
"""
from __future__ import annotations

import copy
from typing import Any, Literal, Mapping, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from magic_agents.models.factory.Nodes.LlmNodeModel import normalize_reasoning_effort

GENERATION_FIELDS = ('max_tokens', 'temperature', 'top_p', 'reasoning_effort')
CHAT_BUDGET_FIELDS = ('max_messages', 'max_input_tokens', 'truncation_strategy')
# Keys of an llm node's extra_data that would override a generation setting
# (extra_data wins over the node's own fields), removed when the binding sets it.
_EXTRA_DATA_KEYS = {
    'max_tokens': ('max_tokens', 'max_output_tokens', 'max_completion_tokens'),
    'temperature': ('temperature',),
    'top_p': ('top_p',),
    'reasoning_effort': ('reasoning_effort', 'reasoning'),
}


class ClientBinding(BaseModel):
    """What a model role resolves to for one build."""

    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)

    engine: str = Field(min_length=1)
    model: str = Field(min_length=1)
    api_info: Optional[Union[dict[str, Any], str]] = Field(default=None, repr=False)
    endpoint: Optional[Literal['chat_completions', 'responses']] = None
    extra_data: Optional[dict[str, Any]] = Field(default=None, repr=False)

    max_tokens: Optional[int] = Field(default=None, ge=1)
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    reasoning_effort: Optional[str] = None
    timeout: Optional[float] = Field(default=None, gt=0)
    request_options: Optional[dict[str, Any]] = Field(default=None, repr=False)

    max_messages: Optional[int] = Field(default=None, ge=1)
    max_input_tokens: Optional[int] = Field(default=None, ge=1)
    truncation_strategy: Optional[Literal['tail', 'token_budget']] = None

    _normalize_reasoning_effort = field_validator('reasoning_effort', mode='before')(normalize_reasoning_effort)

    def client_data(self) -> dict:
        """The ``data`` of the concrete ``client`` node the role becomes."""
        data: dict[str, Any] = {'engine': self.engine, 'model': self.model}
        for key in ('api_info', 'endpoint', 'extra_data'):
            if getattr(self, key) is not None:
                data[key] = copy.deepcopy(getattr(self, key))
        return data

    def chat_budget(self) -> dict:
        """The conversation budget fields this binding sets (``None`` included)."""
        return {key: getattr(self, key) for key in CHAT_BUDGET_FIELDS if key in self.model_fields_set}

    def apply_to_llm(self, data: dict) -> None:
        """Apply the generation settings and budget to an ``llm`` node's data, in place."""
        extra = dict(data.get('extra_data') or {})
        for key in GENERATION_FIELDS:
            if key not in self.model_fields_set:
                continue
            _set_or_remove(data, key, getattr(self, key))
            for extra_key in _EXTRA_DATA_KEYS[key]:
                extra.pop(extra_key, None)
        if 'timeout' in self.model_fields_set:
            extra.pop('timeout', None)
            if self.timeout is not None:
                extra['timeout'] = self.timeout
        if self.request_options:
            extra.update(copy.deepcopy(self.request_options))
        if extra:
            data['extra_data'] = extra
        else:
            data.pop('extra_data', None)
        self.apply_to_chat(data)

    def apply_to_chat(self, data: dict) -> None:
        """Apply the conversation budget to a ``chat`` node's data (or an llm's own window), in place."""
        for key, value in self.chat_budget().items():
            _set_or_remove(data, key, value)


def _set_or_remove(data: dict, key: str, value: Any) -> None:
    if value is None:
        data.pop(key, None)
    else:
        data[key] = value


def parse_binding(value: Any) -> ClientBinding:
    """A ClientBinding from a binding or a dict; ValueError names the bad fields, never their values."""
    if isinstance(value, ClientBinding):
        return value
    if not isinstance(value, Mapping):
        raise ValueError('a binding must be an object with engine and model')
    try:
        return ClientBinding.model_validate(dict(value))
    except ValidationError as exc:
        raise ValueError(validation_summary(exc)) from None


def validation_summary(exc: ValidationError) -> str:
    """Pydantic errors as text without the offending values (they may be credentials)."""
    parts = []
    for item in exc.errors(include_input=False, include_url=False):
        location = '.'.join(str(part) for part in item.get('loc', ())) or 'value'
        parts.append(f"{location}: {item.get('msg')}")
    return '; '.join(parts)
