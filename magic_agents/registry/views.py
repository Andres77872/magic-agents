"""Read-only tables computed from the node registry.

Modules that used to keep their own per-type tables (``handle_registry``,
``lifecycle_hook_validation``) expose these views under the same names. A view
recomputes after a node type is registered or removed.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence, Set
from typing import Any, Callable

from magic_agents.registry.definition import registry


class _Derived:
    __slots__ = ('_compute', '_cache')

    def __init__(self, compute: Callable[[], Any]):
        self._compute = compute
        self._cache: tuple = (None, None)

    def _value(self):
        revision = registry.revision
        if self._cache[0] != revision:
            self._cache = (revision, self._compute())
        return self._cache[1]

    def __repr__(self):
        return f'{type(self).__name__}({self._value()!r})'


class DerivedMapping(_Derived, Mapping):
    def __getitem__(self, key):
        return self._value()[key]

    def __iter__(self):
        return iter(self._value())

    def __len__(self):
        return len(self._value())


class DerivedSet(_Derived, Set):
    def __contains__(self, item):
        return item in self._value()

    def __iter__(self):
        return iter(self._value())

    def __len__(self):
        return len(self._value())


class DerivedSequence(_Derived, Sequence):
    def __getitem__(self, index):
        return self._value()[index]

    def __len__(self):
        return len(self._value())

    def __eq__(self, other):
        return list(self._value()) == list(other) if isinstance(other, Sequence) else NotImplemented
