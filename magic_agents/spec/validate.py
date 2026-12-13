"""Validation of a graph JSON version 2 spec. build() runs it and blocks on any error.

Every error names its node, edge and port (and both port types for a type
mismatch), and all errors are reported together. Rules and codes:

| Code | Rule |
| --- | --- |
| ``SCHEMA_VERSION`` | The graph (and each ``inner`` flow) declares ``schema_version: 2``. |
| ``GRAPH_INVALID`` | ``nodes`` and ``edges`` are lists; a graph-level field has the wrong shape. |
| ``UNKNOWN_GRAPH_FIELD`` | A graph-level key other than the version 2 ones. |
| ``NODE_INVALID`` / ``EDGE_INVALID`` | A node or edge is not an object, or a node has no string id. |
| ``UNKNOWN_NODE_FIELD`` / ``UNKNOWN_EDGE_FIELD`` | A key other than ``id``, ``type``, ``data``, ``ui`` (nodes) or ``id``, ``source``, ``target``, ``sourceHandle``, ``targetHandle``, ``hooks``, ``ui`` (edges). |
| ``DUPLICATE_NODE_ID`` / ``DUPLICATE_EDGE_ID`` | Two nodes (edges) share an id. |
| ``UNKNOWN_NODE_TYPE`` | The type is not in the node registry. |
| ``UNKNOWN_DATA_FIELD`` | ``data`` has a field the type's version 2 config does not have (editor state and ``handles`` included). |
| ``INVALID_DATA`` | ``data`` fails the type's config model. |
| ``EDGE_UNKNOWN_NODE`` | An edge starts or ends at a node that does not exist. |
| ``SELF_LOOP`` | An edge starts and ends at the same node. |
| ``UNKNOWN_PORT`` | An edge names an output (input) port the node, in its current mode, does not have. |
| ``PORT_TYPE_MISMATCH`` | The target port's type does not accept the source port's type (``port_compatibility``). |
| ``REQUIRED_INPUT`` | A required input port has no edge; an llm using structured output (``structured_output`` in data, or an edge from its ``structured`` output) has no schema in data and no ``schema`` edge; a loop in until mode has no ``max_iterations`` in data and no ``max_iterations`` edge. |
| ``CARDINALITY`` | An input that takes one value (a port of cardinality ``one``, a member of a port family, the ``input`` of a named ``end``) has two edges that can both deliver in one run: edges into it must be mutually exclusive (``magic_agents.util.branches``). |
| ``OUTPUT_DUPLICATE`` | Two ``end`` nodes of one graph name the same output. |
| ``INPUT_DUPLICATE`` | Two ``user_input`` nodes declare the same named input. |
| ``INPUT_MISSING`` / ``INPUT_UNKNOWN`` / ``INPUT_SHAPE`` | build(inputs=...): a required input was not passed, a passed name is not declared, or a value (or default) does not fit the declared port type. |
| ``CLIENT_ROLE_UNBOUND`` / ``CLIENT_BINDING_INVALID`` | build(clients=...): a ``ref`` role has no binding, or its binding is invalid. |
| ``CHAT_BUDGET_CONFLICT`` | One ``chat`` node feeds llm nodes whose roles set different conversation budgets. |
| ``INNER_FLOW_MISSING`` | An ``inner`` node has neither ``flow`` nor ``ref`` (one of them, not both, is required). |
| ``INNER_PORT_CONFLICT`` / ``INNER_PORT_NAME`` | A named input or output of an ``inner`` node's subgraph is named like one of the node's generic ports, or its name is not lower snake_case, so it cannot be a port. |
| ``REF_UNRESOLVED`` / ``REF_NOT_FOUND`` / ``REF_RESOLVE_FAILED`` / ``REF_INVALID`` / ``REF_CYCLE`` | An ``inner`` node's ``ref`` could not be loaded (see ``magic_agents.spec.refs``). |
| ``POLICY_UNSUPPORTED`` | ``data.policy`` on a node that cannot take one: a ``loop``, ``client``, ``hook`` or ``skills`` node, or a config that provides a tool (``NodeDefinition.policy_refusal``). |
| ``POLICY_FALLBACK_PORT`` | ``policy.on_error.fallback`` names an output the node does not have, or a stream output. |
| ``MCP_SERVER_COUNT`` | An ``mcp`` node lists more than one server in ``servers``: a node connects to one server. |
| ``LOOP_BODY_OVERLAP`` | Two loops' bodies (the nodes reachable from a loop's ``item`` without crossing its ``loop`` input) share nodes, and neither loop is inside the other's body (``magic_agents.util.loop_topology``). |
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Mapping, Optional, Union

from pydantic import ValidationError

from magic_agents.models.factory.EdgeNodeModel import EdgeHookConfig
from magic_agents.registry import Port, PortFamily, get_definition, node_types, port_compatibility
from magic_agents.registry.definition import ERROR_PORT, routes_errors
from magic_agents.spec.bindings import parse_binding, validation_summary
from magic_agents.spec.errors import GraphValidationError
from magic_agents.spec.format import (
    EDGE_KEYS,
    NODE_KEYS,
    NON_INPUT_PORT_TYPES,
    is_v2,
    version_message,
    TOP_LEVEL_KEYS,
    inner_flow,
)
from magic_agents.spec.inputs import value_shape_error
from magic_agents.spec.refs import Expansion, ResolvedFlow, expand_refs, ref_label
from magic_agents.spec.subgraph import SubgraphShape, subgraph_of
from magic_agents.util.branches import Wire, edge_guards, non_exclusive_pairs

UNSET: Any = object()

# Editor keys mistakenly placed in data; their hint points to ``ui``.
_EDITOR_FIELDS = frozenset({
    'customName', 'isCollapsed', 'debugInfo', 'metadata', 'dragging', 'selected', 'positionAbsolute',
    'measured', 'resizing', 'width', 'height', 'inputs', 'toolInputs', 'collapsed', 'parametersDraft',
    'validationErrors', 'propsDrafts', 'position',
})


class _Context:
    def __init__(self, inputs: Any, clients: Any):
        self.errors: list[dict] = []
        self.inputs = inputs
        self.clients = clients
        self.roles: dict[str, list[str]] = defaultdict(list)  # role -> client node paths
        self.chat_uses: list[tuple[tuple, str, dict]] = []  # (path, chat id, {role: [llm ids]})
        self.outgoing: set[tuple] = set()  # (path, source id, output port name) with an edge
        self.saved: dict[tuple, str] = {}  # path of an inner flow loaded by ref -> its label
        self.declarations: dict[tuple, Any] = {}  # (path, node id, input name) -> its Port or PortFamily

    def add(self, code: str, message: str, path: tuple = (), **fields) -> None:
        where = ''
        if path:
            saved = self.saved.get(tuple(path))
            where = f"In inner flow '{' > '.join(path)}'{f' (saved graph {saved!r})' if saved else ''}: "
        self.errors.append({'code': code, 'message': where + message, 'path': list(path), **fields})


def validate_spec(spec: Any, *, inputs: Any = UNSET, clients: Any = UNSET, graphs: Any = None) -> list[dict]:
    """Every validation error of a version 2 graph (empty when valid).

    Without ``inputs`` the named-input checks are skipped, and without
    ``clients`` the role-binding checks; build() always runs both. ``graphs``
    loads the saved graphs ``inner`` nodes reference (``data.ref``), as
    build(..., graphs=...) does; without it a ``ref`` is ``REF_UNRESOLVED``.
    """
    return validate_with_refs(spec, inputs=inputs, clients=clients, graphs=graphs)[0]


def validate_with_refs(spec: Any, *, inputs: Any = UNSET, clients: Any = UNSET,
                       graphs: Any = None) -> tuple[list[dict], Expansion]:
    """The validation errors and the spec with its references loaded (build() uses both)."""
    expansion = expand_refs(spec, graphs)
    context = _Context(inputs, clients)
    _graph(expansion.spec, (), context)
    if clients is not UNSET:
        _check_roles(context)
    return expansion.errors + context.errors, expansion


def require_valid_spec(spec: Any, *, inputs: Any = UNSET, clients: Any = UNSET, graphs: Any = None) -> None:
    errors = validate_spec(spec, inputs=inputs, clients=clients, graphs=graphs)
    if errors:
        raise GraphValidationError(errors)


# ── helpers ──────────────────────────────────────────────────────────────

def _port_type(declaration: Union[Port, PortFamily], data: Mapping) -> str:
    return declaration.type_for(data) if isinstance(declaration, Port) else declaration.port


def _available(definition, data: Mapping, direction: str) -> str:
    view = definition.v2_ports(data)
    ports, families = ((view.inputs, view.input_families) if direction == 'input'
                       else (view.outputs, view.output_families))
    text = ', '.join(port.name for port in ports) or 'none'
    for family in families:
        if family.derived_from is not None:
            continue  # its members are listed as ports
        declared = family.declared_names(data)
        if declared is not None:
            text += f"; {family.name}: {', '.join(declared)}"
        else:
            text += f"; any other name is one of its {family.name}"
    mode = f" in mode '{view.mode}'" if view.mode else ''
    return f"its {direction} ports{mode} are: {text}"


def _required(data: Mapping) -> bool:
    if 'required' in data and isinstance(data['required'], bool):
        return data['required']
    return 'default' not in data


def _field_hint(definition, key: str) -> str:
    if key == 'handles':
        return '; version 2 ports have one name each, so edges use them directly'
    if key in _EDITOR_FIELDS:
        return "; editor state belongs in the node's 'ui'"
    if key == 'target_node_id' and definition.type == 'hook':
        return "; use 'target_node_ids' with a list of node IDs"
    if key == 'client_binding':
        return "; use 'ref'"
    allowed = sorted(definition.v2_fields())
    return f"; its fields are: {', '.join(allowed) if allowed else 'none'}"


# ── one graph (recursive into inner flows) ───────────────────────────────

def _graph(spec: Any, path: tuple, ctx: _Context) -> None:
    if not isinstance(spec, Mapping):
        ctx.add('GRAPH_INVALID', 'The graph must be a JSON object.', path)
        return
    if not is_v2(spec):
        ctx.add('SCHEMA_VERSION', version_message(spec, path), path)
        return
    for key in spec:
        if key not in TOP_LEVEL_KEYS:
            hint = ("strict validation is the only mode" if key == 'contract_config'
                    else "put nodes and edges at the top level" if key == 'content'
                    else "editor state goes in 'ui', the owner's notes in 'metadata'")
            ctx.add('UNKNOWN_GRAPH_FIELD', f"Unknown graph field '{key}'; {hint}.", path, field=key)
    if isinstance(spec.get('debug_config'), Mapping) and 'use_legacy_format' in spec['debug_config']:
        ctx.add('GRAPH_INVALID', 'Remove debug_config.use_legacy_format. The run supplies its event format.',
                path, field='debug_config.use_legacy_format')
    if isinstance(spec.get('hooks'), (Mapping, list, str, int, float)):
        ctx.add('GRAPH_INVALID', "Graph-level 'hooks' is a FlowHooks object passed from Python; "
                                 "in JSON use hook nodes.", path, field='hooks')
    for key in ('ui', 'metadata'):
        if key in spec and not isinstance(spec[key], dict):
            ctx.add('GRAPH_INVALID', f"Graph field '{key}' must be an object.", path, field=key)
    nodes, edges = spec.get('nodes'), spec.get('edges')
    if not isinstance(nodes, list) or not isinstance(edges, list):
        ctx.add('GRAPH_INVALID', "The graph needs 'nodes' and 'edges' lists.", path)
        return

    by_id = _nodes(nodes, path, ctx)
    incoming, wires = _edges(edges, by_id, path, ctx)

    for node_id, node in by_id.items():
        definition = get_definition(node.get('type'))
        if definition is None or not isinstance(node.get('data', {}), dict):
            continue
        data = node.get('data') or {}
        if _unloaded_ref(node):
            continue  # its ports come from a saved graph that was not loaded (reported)
        view = definition.v2_ports(data)
        for port in view.inputs:
            if port.required and not incoming.get((node_id, port.name)):
                ctx.add('REQUIRED_INPUT', f"{node['type']} node '{node_id}' needs its input port '{port.name}' "
                                          f"({port.type_for(data)}) connected.", path, node_id=node_id, port=port.name)
        if node.get('type') == 'llm':
            _llm_schema(node_id, data, incoming, path, ctx)
        if node.get('type') == 'loop':
            _until_bound(node_id, data, incoming, path, ctx)
    _single_values(by_id, wires, path, ctx)

    _outputs(by_id, path, ctx)
    _loops(by_id, edges, path, ctx)
    _named_inputs(by_id, path, ctx)
    if ctx.clients is not UNSET:
        _chat_roles(by_id, edges, path, ctx)


def _llm_schema(node_id: str, data: Mapping, incoming: dict, path: tuple, ctx: _Context) -> None:
    """Structured output needs a schema: in ``structured_output.schema`` or on the ``schema`` input."""
    if incoming.get((node_id, 'schema')):
        return
    config = data.get('structured_output')
    if isinstance(config, Mapping) and config.get('schema') is not None:
        return
    if isinstance(config, Mapping):
        why = 'structured_output has no schema'
    elif (path, node_id, 'structured') in ctx.outgoing:
        why = "its output 'structured' is connected and there is no schema in data"
    else:
        return
    ctx.add('REQUIRED_INPUT', f"llm node '{node_id}' needs its input port 'schema' (SCHEMA) connected: {why}.",
            path, node_id=node_id, port='schema')


def _until_bound(node_id: str, data: Mapping, incoming: dict, path: tuple, ctx: _Context) -> None:
    """An until loop says how many times it may run: ``max_iterations`` in data or on its input."""
    if not (isinstance(data.get('until'), str) and data['until'].strip()):
        return
    if data.get('max_iterations') is not None or incoming.get((node_id, 'max_iterations')):
        return
    ctx.add('REQUIRED_INPUT', f"loop node '{node_id}' needs its input port 'max_iterations' (JSON) connected or "
                              f"data.max_iterations: an until loop must say how many times it may run.",
            path, node_id=node_id, port='max_iterations')


def _nodes(nodes: list, path: tuple, ctx: _Context) -> dict:
    by_id: dict[str, dict] = {}
    duplicates: Counter = Counter()
    for index, node in enumerate(nodes):
        if not isinstance(node, Mapping):
            ctx.add('NODE_INVALID', f'Node #{index} must be an object.', path)
            continue
        node_id, node_type = node.get('id'), node.get('type')
        if not isinstance(node_id, str) or not node_id:
            ctx.add('NODE_INVALID', f'Node #{index} needs a non-empty string id.', path)
            continue
        if node_id in by_id:
            duplicates[node_id] += 1
            continue
        by_id[node_id] = node
        for key in node:
            if key not in NODE_KEYS:
                ctx.add('UNKNOWN_NODE_FIELD', f"Node '{node_id}' ({node_type}) has unknown field '{key}'; a node has "
                                              f"id, type, data and ui (editor state goes in 'ui').",
                        path, node_id=node_id, field=key)
        if 'ui' in node and not isinstance(node['ui'], dict):
            ctx.add('NODE_INVALID', f"Node '{node_id}' field 'ui' must be an object.", path, node_id=node_id)
        definition = get_definition(node_type)
        if definition is None:
            ctx.add('UNKNOWN_NODE_TYPE', f"Node '{node_id}' has unknown type {node_type!r}; known types: "
                                         f"{', '.join(node_types())}.", path, node_id=node_id, node_type=node_type)
            continue
        data = node.get('data', {})
        if data is None:
            data = {}
        if not isinstance(data, dict):
            ctx.add('NODE_INVALID', f"Node '{node_id}' ({node_type}) field 'data' must be an object.", path,
                    node_id=node_id)
            continue
        _data(definition, node_id, data, path, ctx)
        if node_type == 'inner':
            _inner(node_id, data, path, ctx)
        flow = inner_flow(node)
        if isinstance(flow, Mapping):
            if isinstance(flow, ResolvedFlow):
                ctx.saved[(*path, node_id)] = ref_label(flow.ref, flow.revision)
            _graph(flow, (*path, node_id), ctx)
    for node_id, extra in duplicates.items():
        ctx.add('DUPLICATE_NODE_ID', f"Node id '{node_id}' is used by {extra + 1} nodes.", path, node_id=node_id)
    return by_id


def _data(definition, node_id: str, data: dict, path: tuple, ctx: _Context) -> None:
    node_type = definition.type
    allowed = definition.v2_fields()
    unknown = [key for key in data if key not in allowed]
    for key in unknown:
        ctx.add('UNKNOWN_DATA_FIELD', f"Node '{node_id}' ({node_type}) has unknown data field '{key}'"
                                      f"{_field_hint(definition, key)}.", path, node_id=node_id, field=key)
    if unknown or definition.config_model is None:
        return
    try:
        definition.config_model.model_validate(data)
    except ValidationError as exc:
        ctx.add('INVALID_DATA', f"Node '{node_id}' ({node_type}) has invalid data: {validation_summary(exc)}.",
                path, node_id=node_id)
        return
    except (ValueError, TypeError) as exc:
        ctx.add('INVALID_DATA', f"Node '{node_id}' ({node_type}) has invalid data: {exc}.", path, node_id=node_id)
        return
    if data.get('policy') is not None:
        _policy(definition, node_id, data, path, ctx)
    if node_type == 'fetch':
        bodies = {field for field in ('binary', 'files', 'json_data', 'data') if data.get(field) is not None}
        if 'binary' in bodies and len(bodies) > 1:
            ctx.add('INVALID_DATA', 'A binary Fetch body cannot also use files, data or json_data.',
                    path, node_id=node_id, field='binary')
        elif {'files', 'json_data'} <= bodies:
            ctx.add('INVALID_DATA', 'A multipart Fetch body cannot also use json_data.',
                    path, node_id=node_id, field='files')
    if node_type == 'user_input' and data.get('input') is not None:
        port = data.get('port')
        if port in NON_INPUT_PORT_TYPES:
            if 'default' in data:
                ctx.add('INVALID_DATA', f"Named input '{data['input']}' (node '{node_id}') is a {port}; it takes "
                                        f"a client node's output from a parent graph and cannot have a default.",
                        path, node_id=node_id)
        elif 'default' in data:
            reason = value_shape_error(port, data['default'])
            if reason:
                ctx.add('INPUT_SHAPE', f"The default of input '{data['input']}' ({port}, node '{node_id}') {reason}.",
                        path, node_id=node_id, input=data['input'])
    if node_type == 'client' and data.get('ref') is not None:
        ctx.roles[data['ref']].append('/'.join((*path, node_id)))
    if node_type == 'mcp' and isinstance(data.get('servers'), list) and len(data['servers']) != 1:
        ctx.add('MCP_SERVER_COUNT', f"Node '{node_id}' (mcp) lists {len(data['servers'])} servers; an mcp node "
                                    f"connects to exactly one server: use one mcp node per server.",
                path, node_id=node_id)


def _policy(definition, node_id: str, data: dict, path: tuple, ctx: _Context) -> None:
    """``data.policy`` (its shape is the config model's): the node can take one, and a fallback names outputs."""
    node_type = definition.type
    refusal = definition.policy_refusal(data)
    if refusal is not None:
        ctx.add('POLICY_UNSUPPORTED', f"Node '{node_id}' ({node_type}) cannot take a policy: {refusal}.",
                path, node_id=node_id)
        return
    on_error = data['policy'].get('on_error') if isinstance(data['policy'], Mapping) else None
    fallback = on_error.get('fallback') if isinstance(on_error, Mapping) else None
    for name in fallback or ():
        port = definition.v2_port(name, 'output', data)
        if not isinstance(port, Port) or port.stream:
            reason = 'is a stream' if isinstance(port, Port) else 'does not exist'
            ctx.add('POLICY_FALLBACK_PORT', f"The policy fallback of node '{node_id}' ({node_type}) names output "
                                            f"'{name}', which {reason}; {_available(definition, data, 'output')}.",
                    path, node_id=node_id, port=name)


def _unloaded_ref(node: Mapping) -> bool:
    """An inner node with a ``ref`` whose saved graph was not loaded."""
    data = node.get('data') if isinstance(node.get('data'), Mapping) else {}
    return node.get('type') == 'inner' and data.get('ref') is not None and not isinstance(data.get('flow'), Mapping)


def _inner(node_id: str, data: Mapping, path: tuple, ctx: _Context) -> None:
    """An inner node runs one subgraph (flow or ref), and its named inputs and outputs must be ports."""
    flow, ref = data.get('flow'), data.get('ref')
    if ref is not None and flow is not None and not isinstance(flow, ResolvedFlow):
        ctx.add('INVALID_DATA', f"Inner node '{node_id}' has both 'flow' and 'ref'; it runs one subgraph: an "
                                f"embedded one ('flow') or a saved one ('ref').", path, node_id=node_id)
        return
    if ref is None and flow is None:
        ctx.add('INNER_FLOW_MISSING', f"Inner node '{node_id}' has no subgraph; set 'flow' (an embedded graph) or "
                                      f"'ref' (the id of a saved graph).", path, node_id=node_id)
        return
    subgraph = subgraph_of(data)
    if subgraph is None:
        return
    for code, kind, name in SubgraphShape(subgraph).problems(bool(data.get('tool_mode'))):
        what = f"named {kind} {name!r} of its subgraph"
        if code == 'INNER_PORT_NAME':
            reason = 'is not lower snake_case, so it cannot be a port name; rename it in the subgraph'
        else:
            reason = (f"is named like the node's generic {kind} port '{name}'; rename it in the subgraph")
        ctx.add(code, f"Inner node '{node_id}': the {what} {reason}.", path, node_id=node_id, port=name,
                direction=kind)


def _single_value(node: Mapping, declaration: Union[Port, PortFamily]) -> bool:
    """Whether an input takes one value: a port that does not collect (cardinality ``one``), a
    member of a port family (a parser variable...), or the ``input`` of an ``end`` naming an output."""
    if isinstance(declaration, PortFamily):
        return True
    if declaration.cardinality != 'many':
        return True
    data = node.get('data') if isinstance(node.get('data'), Mapping) else {}
    return node.get('type') == 'end' and isinstance(data.get('output'), str)


def _single_values(by_id: dict, wires: list, path: tuple, ctx: _Context) -> None:
    """CARDINALITY: the edges into a one-value input must be mutually exclusive branches.

    Only edges whose two ends are valid count (the others are reported already).
    """
    into: dict[tuple, list] = defaultdict(list)
    for wire in wires:
        into[(wire.target, wire.target_port)].append(wire.key)
    crowded = [((node_id, port), labels) for (node_id, port), labels in into.items() if len(labels) > 1
               and _single_value(by_id[node_id], ctx.declarations[(path, node_id, port)])]
    if not crowded:
        return
    guards = edge_guards(wires, branch=lambda node_id, port: _branch(by_id.get(node_id), port),
                         context=lambda node_id, port: _context_input(by_id.get(node_id), port),
                         loops={node_id: ('item', 'loop') for node_id, node in by_id.items()
                                if node.get('type') == 'loop'})
    for (node_id, port), labels in crowded:
        pairs = non_exclusive_pairs(labels, guards)
        if not pairs:
            continue
        node = by_id[node_id]
        first, second = pairs[0]
        count = f"{len(labels)} edges connect to it ({', '.join(labels)})"
        why = (f"{first} and {second} can both deliver in one run; several edges into a one-value input must come "
               f"from different routes of one conditional (or from a node's outputs and its error output).")
        if node.get('type') == 'end' and port == 'input':
            output = (node.get('data') or {}).get('output')
            message = f"End node '{node_id}' delivers the named output '{output}', which takes one value, but {count} and {why}"
        else:
            message = f"Input port '{port}' of {node['type']} node '{node_id}' takes one value, but {count} and {why}"
        ctx.add('CARDINALITY', message, path, node_id=node_id, port=port, edge_ids=list(labels))


def _branch(node: Optional[Mapping], port: str) -> Optional[tuple]:
    """The branch an output is when its node is a router (magic_agents.util.branches)."""
    if node is None:
        return None
    if node.get('type') == 'conditional':
        return node['id'], port
    data = node.get('data') if isinstance(node.get('data'), Mapping) else {}
    if routes_errors(data):
        return node['id'], 'error' if port == ERROR_PORT.name else 'outputs'
    return None


def _context_input(node: Optional[Mapping], port: str) -> bool:
    definition = get_definition(node.get('type')) if node is not None else None
    if definition is None or not isinstance(node.get('data') or {}, Mapping) or _unloaded_ref(node):
        return False
    declaration = definition.v2_port(port, 'input', node.get('data') or {})
    return isinstance(declaration, Port) and declaration.context


def _edges(edges: list, by_id: dict, path: tuple, ctx: _Context) -> tuple[dict, list]:
    """Check every edge; return ``{(target id, input name): [edge labels]}`` (a port's name, or a family
    member's) and the valid edges as wires (magic_agents.util.branches)."""
    incoming: dict[tuple, list] = defaultdict(list)
    wires: list[Wire] = []
    ids: Counter = Counter()
    for index, edge in enumerate(edges):
        if not isinstance(edge, Mapping):
            ctx.add('EDGE_INVALID', f'Edge #{index} must be an object.', path)
            continue
        edge_id = edge.get('id')
        label = edge_id if isinstance(edge_id, str) and edge_id else f'#{index}'
        if 'id' in edge:
            if not isinstance(edge_id, str) or not edge_id:
                ctx.add('EDGE_INVALID', f"Edge #{index} id must be a non-empty string.", path)
            else:
                ids[edge_id] += 1
        for key in edge:
            if key not in EDGE_KEYS:
                ctx.add('UNKNOWN_EDGE_FIELD', f"Edge '{label}' has unknown field '{key}'; an edge has id, source, "
                                              f"target, sourceHandle, targetHandle, hooks and ui.",
                        path, edge_id=label, field=key)
        if 'ui' in edge and not isinstance(edge['ui'], dict):
            ctx.add('EDGE_INVALID', f"Edge '{label}' field 'ui' must be an object.", path, edge_id=label)
        if edge.get('hooks') is not None:
            try:
                EdgeHookConfig.model_validate(edge['hooks'])
            except ValidationError as exc:
                ctx.add('EDGE_INVALID', f"Edge '{label}' has invalid hooks: {validation_summary(exc)}.",
                        path, edge_id=label, field='hooks')
        ends = {}
        for direction, node_key, handle_key in (('output', 'source', 'sourceHandle'),
                                                ('input', 'target', 'targetHandle')):
            ends[direction] = _edge_end(edge, label, direction, node_key, handle_key, by_id, path, ctx)
        source, target = ends['output'], ends['input']
        if isinstance(edge.get('source'), str) and edge.get('source') == edge.get('target') \
                and edge['source'] in by_id:
            ctx.add('SELF_LOOP', f"Edge '{label}' starts and ends at node '{edge['source']}'; a node cannot feed itself.",
                    path, edge_id=label, node_id=edge['source'])
            continue
        if source and target:
            (source_node, source_port, source_type), (target_node, target_port, target_type) = source, target
            if not port_compatibility(source_type, target_type):
                ctx.add('PORT_TYPE_MISMATCH',
                        f"Edge '{label}' connects {source_node['type']} '{source_node['id']}' output "
                        f"'{edge['sourceHandle']}' ({source_type}) to {target_node['type']} '{target_node['id']}' "
                        f"input '{edge['targetHandle']}' ({target_type}); a {target_type} input does not accept "
                        f"{source_type}.",
                        path, edge_id=label, source=source_node['id'], target=target_node['id'],
                        sourceHandle=edge['sourceHandle'], targetHandle=edge['targetHandle'],
                        source_port_type=source_type, target_port_type=target_type)
        if target:
            name = target[1].name if isinstance(target[1], Port) else edge['targetHandle']
            incoming[(target[0]['id'], name)].append(label)
            ctx.declarations[(path, target[0]['id'], name)] = target[1]
        if source and isinstance(source[1], Port):
            ctx.outgoing.add((path, source[0]['id'], source[1].name))
        if source and target:
            source_name = source[1].name if isinstance(source[1], Port) else edge['sourceHandle']
            wires.append(Wire(label, source[0]['id'], source_name, target[0]['id'], name))
    for edge_id, count in ids.items():
        if count > 1:
            ctx.add('DUPLICATE_EDGE_ID', f"Edge id '{edge_id}' is used by {count} edges.", path, edge_id=edge_id)
    return incoming, wires


def _edge_end(edge, label, direction, node_key, handle_key, by_id, path, ctx) -> Optional[tuple]:
    node_id = edge.get(node_key)
    node = by_id.get(node_id) if isinstance(node_id, str) else None
    verb = 'starts at' if direction == 'output' else 'ends at'
    if node is None:
        ctx.add('EDGE_UNKNOWN_NODE', f"Edge '{label}' {verb} node {node_id!r}, which does not exist.",
                path, edge_id=label, **{node_key: node_id})
        return None
    definition = get_definition(node.get('type'))
    data = node.get('data') or {}
    if definition is None or not isinstance(data, dict) or _unloaded_ref(node):
        return None
    handle = edge.get(handle_key)
    if not isinstance(handle, str) or not handle:
        ctx.add('UNKNOWN_PORT', f"Edge '{label}' does not name the {direction} port of {node['type']} node "
                                f"'{node_id}' ({handle_key}); {_available(definition, data, direction)}.",
                path, edge_id=label, node_id=node_id, direction=direction)
        return None
    declaration = definition.v2_port(handle, direction, data)
    if declaration is None:
        ctx.add('UNKNOWN_PORT', f"Edge '{label}' {verb} {direction} port '{handle}' of {node['type']} node "
                                f"'{node_id}', which it does not have; {_available(definition, data, direction)}.",
                path, edge_id=label, node_id=node_id, port=handle, direction=direction)
        return None
    return node, declaration, _port_type(declaration, data)


def _outputs(by_id: dict, path: tuple, ctx: _Context) -> None:
    names: dict[str, list] = defaultdict(list)
    for node_id, node in by_id.items():
        data = node.get('data') or {}
        if node.get('type') == 'end' and isinstance(data, dict) and isinstance(data.get('output'), str):
            names[data['output']].append(node_id)
    for name, node_ids in names.items():
        if len(node_ids) > 1:
            ctx.add('OUTPUT_DUPLICATE', f"Output '{name}' is named by {len(node_ids)} end nodes: "
                                        f"{', '.join(node_ids)}.", path, output=name, node_ids=node_ids)


def _loops(by_id: dict, edges: list, path: tuple, ctx: _Context) -> None:
    """Loop bodies nest or stay apart (LOOP_BODY_OVERLAP)."""
    from magic_agents.util.loop_topology import LoopTopologyError, loop_bodies, loop_owners, loop_wires
    loops = {node_id: ('item', 'loop') for node_id, node in by_id.items() if node.get('type') == 'loop'}
    if len(loops) < 2:
        return
    try:
        loop_owners(loop_bodies(loops, loop_wires(by_id, edges)))
    except LoopTopologyError as error:
        ctx.add(error.code, str(error), path, node_ids=list(error.loop_ids))


def _named_inputs(by_id: dict, path: tuple, ctx: _Context) -> None:
    chat = [key for key, node in by_id.items() if node.get('type') == 'user_input'
            and isinstance(node.get('data') or {}, dict) and (node.get('data') or {}).get('input') is None]
    if len(chat) > 1:
        ctx.add('INPUT_DUPLICATE', 'Only one user_input can receive the chat message. Give the others an input name.',
                path, node_ids=chat)
    declared: dict[str, tuple] = {}
    for node_id, node in by_id.items():
        data = node.get('data') or {}
        if node.get('type') != 'user_input' or not isinstance(data, dict) or not isinstance(data.get('input'), str):
            continue
        name = data['input']
        if name in declared:
            ctx.add('INPUT_DUPLICATE', f"Input '{name}' is declared by user_input nodes '{declared[name][0]}' and "
                                       f"'{node_id}'.", path, input=name, node_id=node_id)
            continue
        declared[name] = (node_id, data)
    if path or ctx.inputs is UNSET:
        return  # an inner flow's named inputs are ports of its inner node (checked there)
    provided = ctx.inputs
    if provided is None:
        provided = {}
    if not isinstance(provided, Mapping):
        ctx.add('INPUT_UNKNOWN', 'inputs must be a mapping of input name to value.', path)
        return
    for name, (node_id, data) in declared.items():
        port = data.get('port')
        if port in NON_INPUT_PORT_TYPES:
            if name in provided or _required(data):
                ctx.add('INPUT_SHAPE' if name in provided else 'INPUT_MISSING',
                        f"Input '{name}' ({port}, node '{node_id}') takes a client node's output; it is a port of "
                        f"the graph used as a custom node (an inner node in a parent graph) and build(inputs=...) "
                        f"cannot pass it.", path, input=name, node_id=node_id, port=port)
            continue
        if name in provided:
            reason = value_shape_error(port, provided[name])
            if reason:
                ctx.add('INPUT_SHAPE', f"Input '{name}' ({port}, node '{node_id}') {reason}.",
                        path, input=name, node_id=node_id, port=port)
        elif _required(data):
            ctx.add('INPUT_MISSING', f"Required input '{name}' ({port}, node '{node_id}') was not passed; pass it "
                                     f"as build(..., inputs={{'{name}': ...}}).",
                    path, input=name, node_id=node_id, port=port)
    for name in provided:
        if name not in declared:
            known = ', '.join(sorted(declared)) or 'none'
            ctx.add('INPUT_UNKNOWN', f"Input '{name}' is not declared by the graph; its inputs are: {known}.",
                    path, input=name)


def _chat_roles(by_id: dict, edges: list, path: tuple, ctx: _Context) -> None:
    """Record which roles each chat node's llm consumers are bound to."""
    def end(edge, node_key, handle_key, direction):
        node = by_id.get(edge.get(node_key)) if isinstance(edge.get(node_key), str) else None
        if node is None:
            return None, None
        definition = get_definition(node.get('type'))
        data = node.get('data') or {}
        if definition is None or not isinstance(data, dict):
            return node, None
        return node, definition.v2_port(edge.get(handle_key), direction, data)

    llm_roles: dict[str, str] = {}
    chats: dict[str, list] = defaultdict(list)
    for edge in edges:
        if not isinstance(edge, Mapping):
            continue
        source, source_port = end(edge, 'source', 'sourceHandle', 'output')
        target, target_port = end(edge, 'target', 'targetHandle', 'input')
        if source is None or target is None or target.get('type') != 'llm' or not isinstance(target_port, Port):
            continue
        if target_port.name == 'client' and source.get('type') == 'client':
            ref = (source.get('data') or {}).get('ref')
            if isinstance(ref, str):
                llm_roles[target['id']] = ref
        elif target_port.name == 'chat' and source.get('type') == 'chat':
            chats[source['id']].append(target['id'])
    for chat_id, llm_ids in chats.items():
        roles: dict[str, list] = defaultdict(list)
        for llm_id in llm_ids:
            if llm_id in llm_roles:
                roles[llm_roles[llm_id]].append(llm_id)
        if len(roles) > 1:
            ctx.chat_uses.append((path, chat_id, dict(roles)))


def _check_roles(ctx: _Context) -> None:
    clients = ctx.clients if ctx.clients is not None else {}
    if not isinstance(clients, Mapping):
        ctx.add('CLIENT_BINDING_INVALID', 'clients must be a mapping of role to binding.')
        return
    bindings = {}
    for role, nodes in ctx.roles.items():
        if role not in clients:
            ctx.add('CLIENT_ROLE_UNBOUND', f"Model role '{role}' (client node{'s' if len(nodes) > 1 else ''} "
                                           f"{', '.join(repr(n) for n in nodes)}) has no binding; pass it as "
                                           f"build(..., clients={{'{role}': {{'engine': ..., 'model': ...}}}}).",
                    role=role, node_ids=nodes)
            continue
        try:
            bindings[role] = parse_binding(clients[role])
        except ValueError as exc:
            ctx.add('CLIENT_BINDING_INVALID', f"The binding of model role '{role}' is invalid: {exc}.", role=role)
    for path, chat_id, roles in ctx.chat_uses:
        budgets = {role: bindings[role].chat_budget() for role in roles if role in bindings}
        if len({repr(sorted(budget.items())) for budget in budgets.values()}) > 1:
            detail = '; '.join(f"role '{role}' ({', '.join(roles[role])}): {budgets[role] or 'no budget'}"
                               for role in sorted(budgets))
            ctx.add('CHAT_BUDGET_CONFLICT', f"Chat node '{chat_id}' feeds llm nodes whose roles set different "
                                            f"conversation budgets ({detail}); give each llm its own chat node.",
                    path, node_id=chat_id)


__all__ = ['UNSET', 'require_valid_spec', 'validate_spec', 'validate_with_refs']
