"""Branches: which edges can never both deliver in one run.

A *router* emits on one of its outputs and never on the others in the same
run: a ``conditional`` (one route), or a node whose policy routes its errors
(its outputs on success, its ``error`` output on failure). Each router output
is a *branch*: ``(router id, branch)``.

A node runs only when at least one of the edges that decide whether it runs
(its trigger edges, below) delivers. So a node runs only when every branch
common to all its trigger edges was taken: those branches *guard* it. An
edge is guarded by its source's guards plus, when the source is a router,
the branch its source port is.

Two edges are *mutually exclusive* when one is guarded by a branch of a
router and the other by another branch of the same router: at most one of
them delivers in a run (per item, in a loop body). This is the rule that lets
several edges converge on an input that takes one value (graph validation,
``CARDINALITY``).

Trigger edges are the node's incoming edges except: edges into a context
input (unless only those remain), a loop's feedback edges (into its ``loop``
input, from its body), and, for a node in a loop body, edges from outside the
iteration (a pre-loop client never makes a body node run).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Hashable, Iterable, Mapping, Optional

Branch = tuple[str, str]  # (router id, branch name)


@dataclass(frozen=True)
class Wire:
    """One edge, by the ports it connects (version 2 names or internal handles, consistently)."""

    key: Hashable
    source: str
    source_port: str
    target: str
    target_port: str


def edge_guards(wires: Iterable[Wire], *, branch: Callable[[str, str], Optional[Branch]],
                context: Callable[[str, str], bool] = lambda node, port: False,
                loops: Optional[Mapping[str, tuple[str, str]]] = None) -> dict[Hashable, frozenset[Branch]]:
    """``{wire key: the branches that must be taken for it to deliver}``.

    Args:
        wires: The graph's edges.
        branch: ``(node id, output port)`` -> the branch that output is, for a router; else None.
        context: Whether ``(node id, input port)`` is a context input.
        loops: ``{loop id: (item output port, feedback input port)}``.
    """
    wires = list(wires)
    loops = dict(loops or {})
    bodies: dict[str, frozenset] = {}
    owners: dict[str, str] = {}
    if loops:
        from magic_agents.util.loop_topology import LoopTopologyError, loop_bodies, loop_owners
        bodies = loop_bodies(loops, [(w.source, w.source_port, w.target, w.target_port) for w in wires])
        try:
            owners = loop_owners(bodies)
        except LoopTopologyError:
            owners = {}  # reported by validation (LOOP_BODY_OVERLAP)

    incoming: dict[str, list[Wire]] = defaultdict(list)
    for wire in wires:
        feedback = (wire.target in loops and wire.target_port == loops[wire.target][1]
                    and wire.source in bodies.get(wire.target, ()))
        if not feedback:
            incoming[wire.target].append(wire)
    triggers: dict[str, list[Wire]] = {}
    for node_id, node_wires in incoming.items():
        owner = owners.get(node_id)
        if owner is not None:
            node_wires = [w for w in node_wires if w.source in bodies[owner] or w.source == owner] or node_wires
        triggers[node_id] = [w for w in node_wires if not context(node_id, w.target_port)] or node_wires

    # Greatest fixed point (a must-analysis): every node starts guarded by
    # everything (None) and loses the branches some trigger edge lacks.
    nodes = {w.source for w in wires} | {w.target for w in wires}
    guard: dict[str, Optional[frozenset]] = {node_id: (None if triggers.get(node_id) else frozenset())
                                             for node_id in nodes}

    def of_wire(wire: Wire) -> Optional[frozenset]:
        source = guard[wire.source]
        if source is None:
            return None
        own = branch(wire.source, wire.source_port)
        return source | {own} if own is not None else source

    changed = True
    while changed:
        changed = False
        for node_id, node_wires in triggers.items():
            common: Optional[frozenset] = None
            for wire in node_wires:
                value = of_wire(wire)
                if value is not None:
                    common = value if common is None else common & value
            if common is not None and common != guard[node_id]:
                guard[node_id] = common
                changed = True
    return {wire.key: of_wire(wire) or frozenset() for wire in wires}


def built_edge_guards(nodes: Mapping[str, object], edges: Iterable[object]) -> dict[Hashable, frozenset[Branch]]:
    """``edge_guards`` of a built graph (node instances, edges with internal handles), keyed by edge id."""
    from magic_agents.registry.definition import ERROR_PORT

    def branch(node_id: str, handle: str) -> Optional[Branch]:
        node = nodes.get(node_id)
        if getattr(node, 'node_type', None) == 'conditional':
            return node_id, handle
        if getattr(getattr(node, 'policy', None), 'routes_errors', False):
            return node_id, 'error' if handle == ERROR_PORT.handle else 'outputs'
        return None

    def context(node_id: str, handle: str) -> bool:
        return handle in (getattr(nodes.get(node_id), 'CONTEXT_INPUTS', None) or ())

    loops = {node_id: (node.OUTPUT_HANDLE_ITEM, node.INPUT_HANDLE_LOOP) for node_id, node in nodes.items()
             if getattr(node, 'node_type', None) == 'loop' and hasattr(node, 'OUTPUT_HANDLE_ITEM')}
    wires = [Wire(edge.id, edge.source, edge.sourceHandle, edge.target, edge.targetHandle) for edge in edges
             if edge.source in nodes and edge.target in nodes]
    return edge_guards(wires, branch=branch, context=context, loops=loops)


def mutually_exclusive(first: frozenset[Branch], second: frozenset[Branch]) -> bool:
    """Whether two edges with these guards lie on different branches of one router."""
    taken: dict[str, set] = defaultdict(set)
    for router, name in first:
        taken[router].add(name)
    return any(router in taken and name not in taken[router] for router, name in second)


def non_exclusive_pairs(keys: Iterable[Hashable], guards: Mapping[Hashable, frozenset[Branch]]) -> list[tuple]:
    """The pairs of these edges that could both deliver in one run."""
    keys = list(keys)
    return [(a, b) for index, a in enumerate(keys) for b in keys[index + 1:]
            if not mutually_exclusive(guards.get(a, frozenset()), guards.get(b, frozenset()))]


__all__ = ['Branch', 'Wire', 'built_edge_guards', 'edge_guards', 'mutually_exclusive', 'non_exclusive_pairs']
