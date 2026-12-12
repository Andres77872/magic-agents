"""The error build() raises when a graph JSON version 2 spec is invalid."""
from __future__ import annotations

from typing import Any, Iterable, Mapping


class GraphValidationError(ValueError):
    """A graph failed validation. ``errors`` lists every problem found, not just the first.

    Each error is a dict with ``code`` (one per rule, see ``magic_agents.spec``),
    ``message`` (names the node, edge, port and port types involved) and
    ``path`` (the ids of the ``inner`` nodes leading to the flow it is in;
    empty for the top-level graph), plus the fields the rule fills
    (``node_id``, ``edge_id``, ``port``, ``source_port_type``, ...).
    """

    def __init__(self, errors: Iterable[Mapping[str, Any]]):
        self.errors = [dict(error) for error in errors]
        count = len(self.errors)
        lines = '\n'.join(f"- [{error['code']}] {error['message']}" for error in self.errors)
        super().__init__(f"Graph is invalid ({count} error{'s' if count != 1 else ''}):\n{lines}")

    @property
    def codes(self) -> list[str]:
        return [error['code'] for error in self.errors]
