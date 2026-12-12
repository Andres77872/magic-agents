"""Which edges carry a tool into an llm node's tool slots.

Shared by build() (it numbers the slots) and the version 1 migrator (it maps
such edges to the ``tools`` input), so both read an edge the same way.
"""
from __future__ import annotations

from typing import Mapping, Optional

from magic_agents.registry import Port, PortFamily, PortType, get_definition, registry
from magic_agents.registry.views import DerivedSet

# Node types that can provide tools to LLM nodes: those with a TOOL output in
# any of their modes (registry).
TOOL_CAPABLE_TYPES = DerivedSet(lambda: frozenset(
    definition.type for definition in registry.definitions()
    if any(port.port == PortType.TOOL for port in definition.all_outputs())
))


def tool_slot_family(node: Mapping) -> Optional[PortFamily]:
    """The numbered TOOL input family of a node type (llm), or None."""
    definition = get_definition(node.get('type'))
    return next((
        family for family in (definition.input_families if definition else ())
        if family.port == PortType.TOOL and family.generated_prefix
    ), None)


def tool_edge_output(source: Mapping, target: Mapping) -> Optional[Port]:
    """The output a tool edge from ``source`` into ``target`` carries, or None
    when the edge does not carry a tool into tool slots.

    The source must be a tool provider in tool mode and the target a node with
    tool slots. A python_exec node with ``code`` and without ``tool_mode: true``
    (or with ``tool_mode: false``) is a graph step, not a tool; this rule is
    stricter than the node's own mode rule.
    """
    if tool_slot_family(target) is None:
        return None
    source_type = source.get('type')
    if source_type not in TOOL_CAPABLE_TYPES:
        return None
    data = source.get('data') or {}
    if not isinstance(data, Mapping):
        return None
    if source_type == 'python_exec':
        if data.get('tool_mode') is False or (data.get('code') and data.get('tool_mode') is not True):
            return None
    return get_definition(source_type).tool_output(data)
