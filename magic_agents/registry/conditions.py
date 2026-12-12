"""Declarative conditions over a node's ``data``, used to pick a node mode.

A condition is plain JSON so the editor can evaluate the same rule:

- ``{"field": f, "equals": v}``  -- ``data[f]`` equals ``v`` (JSON equality: ``1`` is not ``true``);
  ``"default"`` gives the value of a missing field
- ``{"field": f, "in": [v, ...]}``
- ``{"field": f, "truthy": true}`` -- Python truthiness of ``data[f]`` (missing is false)
- ``{"field": f, "nonblank": true}`` -- a string with non-whitespace characters
- ``{"all": [c, ...]}``, ``{"any": [c, ...]}``, ``{"not": c}``
"""
from __future__ import annotations

import json
from typing import Any, Mapping

_MISSING = object()
_FIELD_TESTS = ('equals', 'in', 'truthy', 'nonblank')


def _json_equal(value: Any, expected: Any) -> bool:
    if isinstance(expected, bool) or expected is None:
        return value is expected
    if isinstance(expected, (int, float)):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and value == expected
    return type(value) is type(expected) and value == expected


class Condition:
    """An immutable, validated condition. Build one with the helpers below."""

    __slots__ = ('_spec', '_key')

    def __init__(self, spec: Mapping[str, Any]):
        self._spec = json.loads(json.dumps(spec))  # private JSON copy
        _validate(self._spec)
        self._key = json.dumps(self._spec, sort_keys=True)

    def matches(self, data: Any) -> bool:
        return _evaluate(self._spec, data if isinstance(data, Mapping) else {})

    def to_json(self) -> dict:
        return json.loads(self._key)

    def __eq__(self, other):
        return isinstance(other, Condition) and other._key == self._key

    def __hash__(self):
        return hash(self._key)

    def __repr__(self):
        return f'Condition({self._key})'


def _validate(spec: Any) -> None:
    if not isinstance(spec, dict) or not spec:
        raise ValueError(f'Invalid condition: {spec!r}')
    if 'field' in spec:
        tests = [key for key in _FIELD_TESTS if key in spec]
        unknown = set(spec) - {'field', 'default', *_FIELD_TESTS}
        if not isinstance(spec['field'], str) or len(tests) != 1 or unknown:
            raise ValueError(f'Invalid condition: {spec!r}')
        if 'in' in spec and not isinstance(spec['in'], list):
            raise ValueError(f'Invalid condition: {spec!r}')
        return
    if len(spec) != 1:
        raise ValueError(f'Invalid condition: {spec!r}')
    (key, value), = spec.items()
    if key in ('all', 'any') and isinstance(value, list) and value:
        for item in value:
            _validate(item)
    elif key == 'not':
        _validate(value)
    else:
        raise ValueError(f'Invalid condition: {spec!r}')


def _evaluate(spec: dict, data: Mapping) -> bool:
    if 'field' in spec:
        value = data.get(spec['field'], spec.get('default', _MISSING))
        if 'equals' in spec:
            return value is not _MISSING and _json_equal(value, spec['equals'])
        if 'in' in spec:
            return value is not _MISSING and any(_json_equal(value, item) for item in spec['in'])
        if 'truthy' in spec:
            return (value is not _MISSING and bool(value)) is bool(spec['truthy'])
        return (isinstance(value, str) and bool(value.strip())) is bool(spec['nonblank'])
    if 'all' in spec:
        return all(_evaluate(item, data) for item in spec['all'])
    if 'any' in spec:
        return any(_evaluate(item, data) for item in spec['any'])
    return not _evaluate(spec['not'], data)


def field_equals(field: str, value: Any, *, default: Any = _MISSING) -> Condition:
    spec = {'field': field, 'equals': value}
    if default is not _MISSING:
        spec['default'] = default
    return Condition(spec)


def field_in(field: str, values) -> Condition:
    return Condition({'field': field, 'in': list(values)})


def field_truthy(field: str) -> Condition:
    return Condition({'field': field, 'truthy': True})


def field_nonblank(field: str) -> Condition:
    return Condition({'field': field, 'nonblank': True})


def all_of(*conditions: Condition) -> Condition:
    return Condition({'all': [condition.to_json() for condition in conditions]})


def any_of(*conditions: Condition) -> Condition:
    return Condition({'any': [condition.to_json() for condition in conditions]})


def not_(condition: Condition) -> Condition:
    return Condition({'not': condition.to_json()})
