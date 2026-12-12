"""The key-value store behind the ``store`` node, supplied by the host.

A graph saves and reads values by key with ``store`` nodes; the host decides
where they live by passing a backend to ``build(..., store=backend)``. Every
operation names a ``scope``: the run's conversation id (``run_agent(id_chat=...)``),
so the tool calls of one run and the later runs of the same conversation share
values, and another conversation never sees them. The graph author never
chooses the scope.

Values cross the protocol as JSON text (the node encodes and decodes them),
so a backend only stores strings. ``MemoryKeyValueStore`` keeps them in the
process, for tests and local use.
"""
from __future__ import annotations

import time
from typing import Callable, Optional, Protocol, runtime_checkable


@runtime_checkable
class KeyValueStore(Protocol):
    """What ``build(..., store=...)`` takes.

    A backend may declare ``max_value_bytes`` (int): the largest value, in
    UTF-8 bytes of its JSON text, it can keep. The node refuses a larger one
    with ``STORE_VALUE_TOO_LARGE`` instead of handing it over.
    """

    async def get(self, scope: str, key: str) -> Optional[str]:
        """The JSON text saved under ``key``, or None when there is none (never saved, deleted or expired)."""

    async def put(self, scope: str, key: str, value: str, ttl: Optional[float]) -> None:
        """Save ``value`` under ``key``, replacing what was there; ``ttl`` seconds to live, None: no expiry."""

    async def delete(self, scope: str, key: str) -> bool:
        """Remove ``key``; whether there was a value to remove."""

    async def keys(self, scope: str, prefix: str) -> list[str]:
        """The live keys of ``scope`` that start with ``prefix`` (any order)."""


class MemoryKeyValueStore:
    """A ``KeyValueStore`` in this process's memory (tests and local use).

    ``max_value_bytes`` stands for the backend's own limit (None: no limit);
    ``clock`` gives seconds, for expiry.
    """

    def __init__(self, *, max_value_bytes: Optional[int] = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.max_value_bytes = max_value_bytes
        self._clock = clock
        self._items: dict[tuple[str, str], tuple[str, Optional[float]]] = {}

    def _live(self, item: tuple[str, str]) -> Optional[str]:
        entry = self._items.get(item)
        if entry is None:
            return None
        value, expires = entry
        if expires is not None and self._clock() >= expires:
            del self._items[item]
            return None
        return value

    async def get(self, scope: str, key: str) -> Optional[str]:
        return self._live((scope, key))

    async def put(self, scope: str, key: str, value: str, ttl: Optional[float]) -> None:
        self._items[(scope, key)] = (value, None if ttl is None else self._clock() + ttl)

    async def delete(self, scope: str, key: str) -> bool:
        found = self._live((scope, key)) is not None
        self._items.pop((scope, key), None)
        return found

    async def keys(self, scope: str, prefix: str) -> list[str]:
        return [key for (owner, key) in list(self._items)
                if owner == scope and key.startswith(prefix) and self._live((owner, key)) is not None]
