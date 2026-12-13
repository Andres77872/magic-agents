"""Loop bodies: the nodes that run once per item of a loop.

The body of a loop is every node reachable from its ``item`` output without
crossing an edge into its own feedback (``loop``) input. Bodies nest: a loop
inside another loop's body has its body inside that body too. Graph
validation (``LOOP_BODY_OVERLAP``), coordination validation and the executor
use these functions, so all three agree on what runs per item.
"""
from __future__ import annotations

from collections import deque
from typing import Iterable, Mapping, Optional


class LoopTopologyError(ValueError):
    """Two loop bodies overlap without one loop being inside the other's body."""

    code = 'LOOP_BODY_OVERLAP'

    def __init__(self, first: str, second: str):
        self.loop_ids = (first, second)
        super().__init__(
            f"The bodies of loop nodes '{first}' and '{second}' overlap, and neither loop is inside the "
            f"other's body: a node runs once per item of a loop only when its loops nest.")


def loop_wires(nodes: Mapping[str, Mapping], edges: Iterable[Mapping]) -> Iterable[tuple[str, str, str, str]]:
    """Definition wires, including the scheduler's implicit source-to-observer links.

    Preserve the caller's port dialect. Only the synthetic target handle is
    immaterial to reachability, since it always belongs to a Hook.
    """
    for edge in edges:
        if not isinstance(edge, Mapping):
            continue
        source, output = edge.get('source'), edge.get('sourceHandle')
        target, port = edge.get('target'), edge.get('targetHandle')
        if not all(isinstance(value, str) for value in (source, output, target, port)):
            continue
        yield source, output, target, port
        hooks = edge.get('hooks')
        if isinstance(hooks, Mapping) and hooks.get('enabled', True):
            observer = hooks.get('hook_node_id')
            if isinstance(observer, str) and nodes.get(observer, {}).get('type') == 'hook':
                yield source, output, observer, 'context'


def loop_bodies(loops: Mapping[str, tuple[str, str]],
                edges: Iterable[tuple[str, str, str, str]]) -> dict[str, frozenset[str]]:
    """The body of each loop.

    Args:
        loops: ``{loop id: (item output handle, feedback input handle)}``.
        edges: ``(source, source handle, target, target handle)`` per edge.
    """
    outgoing: dict[str, list[tuple[str, str, str]]] = {}
    for source, source_handle, target, target_handle in edges:
        outgoing.setdefault(source, []).append((source_handle, target, target_handle))
    bodies = {}
    for loop_id, (item_handle, feedback_handle) in loops.items():
        body: set[str] = set()
        pending = deque(target for handle, target, _ in outgoing.get(loop_id, ()) if handle == item_handle)
        while pending:
            node_id = pending.popleft()
            if node_id == loop_id or node_id in body:
                continue
            body.add(node_id)
            for _, target, target_handle in outgoing.get(node_id, ()):
                if target == loop_id and target_handle == feedback_handle:
                    continue
                pending.append(target)
        bodies[loop_id] = frozenset(body)
    return bodies


def loop_owners(bodies: Mapping[str, frozenset[str]]) -> dict[str, str]:
    """``{node id: innermost loop whose body holds it}``.

    Raises LoopTopologyError when two bodies share a node but the loops do not
    nest (each loop in the other's body, or neither in the other's).
    """
    ordered = sorted(bodies, key=lambda loop_id: (len(bodies[loop_id]), loop_id))
    for index, first in enumerate(ordered):
        for second in ordered[index + 1:]:
            inner, outer = first, second  # the smaller body can only be the inner one
            if not (bodies[inner] & bodies[outer]) and inner not in bodies[outer] and outer not in bodies[inner]:
                continue
            if inner in bodies[outer] and outer not in bodies[inner] and bodies[inner] <= bodies[outer]:
                continue
            raise LoopTopologyError(*sorted((first, second)))
    owners: dict[str, str] = {}
    for loop_id in reversed(ordered):  # outermost first; inner loops overwrite
        for node_id in bodies[loop_id]:
            owners[node_id] = loop_id
    return owners


def nodes_in_bodies(bodies: Mapping[str, frozenset[str]], node_ids: Iterable[str]) -> Optional[tuple[str, str]]:
    """The first ``(node id, loop id)`` whose node sits in a loop body, or None."""
    for node_id in node_ids:
        for loop_id in sorted(bodies):
            if node_id in bodies[loop_id]:
                return node_id, loop_id
    return None
