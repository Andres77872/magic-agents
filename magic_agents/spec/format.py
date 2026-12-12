"""Shape of graph JSON version 2: the keys each level may hold."""
from __future__ import annotations

from typing import Any, Mapping

SCHEMA_VERSION = 2

# Graph-level keys. ``ui`` (editor state) and ``metadata`` (the owner's own
# notes) are opaque: the runtime never reads them. ``hooks`` is a Python
# FlowHooks object passed by a caller; JSON cannot express it.
TOP_LEVEL_KEYS = frozenset({
    'schema_version', 'nodes', 'edges',
    'type', 'timeout', 'persistence_enabled', 'debug', 'debug_config', 'coordination', 'hooks',
    'metadata', 'ui',
})
# Graph-level settings build() passes to the built graph.
RUNTIME_TOP_LEVEL_KEYS = ('type', 'timeout', 'persistence_enabled', 'debug', 'debug_config', 'coordination', 'hooks')
NODE_KEYS = frozenset({'id', 'type', 'data', 'ui'})
EDGE_KEYS = frozenset({'id', 'source', 'target', 'sourceHandle', 'targetHandle', 'hooks', 'ui'})

# Port types a named graph input may not declare: a model client comes from a
# ``client`` node (by role), not from a value.
NON_INPUT_PORT_TYPES = frozenset({'MODEL'})


def is_v2(spec: Any) -> bool:
    """Whether ``spec`` declares graph JSON version 2 (any ``schema_version`` is
    a versioned spec; validation rejects versions other than 2)."""
    return isinstance(spec, Mapping) and 'schema_version' in spec


def node_data(node: Mapping) -> dict:
    data = node.get('data')
    return data if isinstance(data, dict) else {}


def inner_flow(node: Mapping) -> Any:
    """The embedded child graph of a version 2 ``inner`` node, or None."""
    if node.get('type') != 'inner':
        return None
    return node_data(node).get('flow')
