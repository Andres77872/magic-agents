"""Node registry: one self-describing definition per node type.

A definition holds the node's title and category, its config model, its
runtime class and its typed input and output ports. build() constructs nodes
through it, graph validation reads its ports, and ``catalog()`` exports it for
the editor and for agents that design graphs.

Print the catalog with ``python -m magic_agents.registry``.
See docs/wiki/NODE_REGISTRY.md to add a node type.
"""
from magic_agents.registry.conditions import (
    Condition,
    all_of,
    any_of,
    field_equals,
    field_in,
    field_nonblank,
    field_truthy,
    not_,
)
from magic_agents.registry.definition import (
    CATEGORIES,
    BuildContext,
    NodeDefinition,
    NodeMode,
    NodeRegistry,
    PortView,
    get_definition,
    node_types,
    register_node,
    registry,
    unregister_node,
)
from magic_agents.registry.ports import (
    COERCIONS,
    PORT_TYPES,
    Compatibility,
    Port,
    PortFamily,
    PortType,
    port_compatibility,
)
from magic_agents.registry.catalog import CATALOG_VERSION, catalog, catalog_json
from magic_agents.registry.port_check import (
    PORT_TYPE_MISMATCH,
    edge_port_types,
    port_type_diagnostics,
    resolve_port,
)

__all__ = [
    'CATALOG_VERSION', 'CATEGORIES', 'COERCIONS', 'PORT_TYPES', 'PORT_TYPE_MISMATCH',
    'BuildContext', 'Compatibility', 'Condition', 'NodeDefinition', 'NodeMode', 'NodeRegistry',
    'Port', 'PortFamily', 'PortType', 'PortView',
    'all_of', 'any_of', 'catalog', 'catalog_json', 'edge_port_types', 'field_equals', 'field_in',
    'field_nonblank', 'field_truthy', 'get_definition', 'node_types', 'not_', 'port_compatibility',
    'port_type_diagnostics', 'register_node', 'registry', 'resolve_port', 'unregister_node',
]
