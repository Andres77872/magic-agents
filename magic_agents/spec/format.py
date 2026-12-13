"""Shape of graph JSON version 2: the keys each level may hold."""
from __future__ import annotations

from typing import Any, Mapping

from magic_agents.spec.errors import GraphValidationError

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
    """Only the integer schema version is valid, including for embedded graphs."""
    return isinstance(spec, Mapping) and type(spec.get('schema_version')) is int and spec['schema_version'] == SCHEMA_VERSION


def version_message(spec: Mapping, path: tuple) -> str:
    what = 'The inner flow' if path else 'The graph'
    version = spec.get('schema_version')
    # Do not echo untrusted values or entire objects in an error.
    received = f", got {version}" if type(version) is int else ""
    return f"{what} must declare schema_version {SCHEMA_VERSION}{received}."


def require_graph_format(spec: Any, path: tuple = ()) -> None:
    """Check a graph document without requiring a finished, runnable draft.

    Interface discovery and draft storage may see unconnected ports. They still
    require a flat v2 document at every level. Full validation lives in validate.py.
    """
    def refuse(code: str, message: str) -> None:
        raise GraphValidationError([{'code': code, 'path': list(path), 'message': message}])

    if not isinstance(spec, Mapping):
        refuse('GRAPH_INVALID', 'The graph must be a JSON object.')
    if not is_v2(spec):
        refuse('SCHEMA_VERSION', version_message(spec, path))
    if 'contract_config' in spec:
        refuse('UNKNOWN_GRAPH_FIELD', 'Graph validation is always strict. Remove contract_config.')
    if isinstance(spec.get('debug_config'), Mapping) and 'use_legacy_format' in spec['debug_config']:
        refuse('GRAPH_INVALID', 'Remove debug_config.use_legacy_format. The run supplies its event format.')
    if 'content' in spec:
        refuse('UNKNOWN_GRAPH_FIELD', "Unknown graph field 'content'; put nodes and edges at the top level.")
    if not isinstance(spec.get('nodes'), list) or not isinstance(spec.get('edges'), list):
        refuse('GRAPH_INVALID', "The graph needs 'nodes' and 'edges' lists.")
    for node in spec['nodes']:
        if not isinstance(node, Mapping):
            continue
        data = node_data(node)
        if node.get('type') == 'hook' and 'target_node_id' in data:
            refuse('UNKNOWN_DATA_FIELD', "Hook targets must use 'target_node_ids' with a list of node IDs.")
        if node.get('type') != 'inner':
            continue
        if any(key in data for key in ('magic_flow', 'graph', 'subgraph')):
            refuse('UNKNOWN_DATA_FIELD', "An embedded graph must use 'flow'.")
        if data.get('flow') is not None:
            require_graph_format(data['flow'], (*path, str(node.get('id'))))


def node_data(node: Mapping) -> dict:
    data = node.get('data')
    return data if isinstance(data, dict) else {}


def inner_flow(node: Mapping) -> Any:
    """The embedded child graph of a version 2 ``inner`` node, or None."""
    if node.get('type') != 'inner':
        return None
    return node_data(node).get('flow')
