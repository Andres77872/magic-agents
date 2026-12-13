"""The internal slot family used to number an LLM's tools during lowering."""
from __future__ import annotations

from typing import Mapping, Optional

from magic_agents.registry import PortFamily, PortType, get_definition


def tool_slot_family(node: Mapping) -> Optional[PortFamily]:
    """The numbered TOOL input family of a node type (llm), or None."""
    definition = get_definition(node.get('type'))
    return next((
        family for family in (definition.input_families if definition else ())
        if family.port == PortType.TOOL and family.generated_prefix
    ), None)
