"""Lowering: a validated version 2 spec to the graph build() constructs.

Version 2 port names become the node classes' internal handles (each port's
``handle``), the llm ``tools`` input becomes numbered tool slots in edge order,
named inputs get their values, ``client`` roles become concrete clients and
their bindings reach the llm and chat nodes they feed. ``ui`` and
``metadata`` are left behind. Inner flows are lowered the same way (into the
``magic_flow`` field the inner node reads).

An edge end the spec cannot resolve (a missing node or port, which only a
version 1 graph passed through build()'s bridge may have) is kept as written,
so the graph builds as version 1 built it.
"""
from __future__ import annotations

import copy
from collections import defaultdict
from typing import Any, Mapping, Optional

from magic_agents.registry import Port, PortType, get_definition
from magic_agents.spec.bindings import ClientBinding, parse_binding
from magic_agents.spec.format import RUNTIME_TOP_LEVEL_KEYS, node_data
from magic_agents.spec.refs import ResolvedFlow
from magic_agents.spec.subgraph import subgraph_of, tool_definition
from magic_agents.spec.tools import tool_slot_family
from magic_agents.util.env_resolver import mark_env_references

# Name build() gives the n-th tool slot of an llm node (its tools family's generated prefix).
TOOL_SLOT_PREFIX = 'handle-tool-definition-'


def lower_spec(spec: Mapping, *, inputs: Optional[Mapping] = None,
               clients: Optional[Mapping] = None, keep_v1_handles: bool = False) -> dict:
    """The graph build() constructs from a validated version 2 spec.

    ``keep_v1_handles`` is for build()'s version 1 bridge only: a node's
    version 1 handle renames (which the migration moved to ``ui.handles``) stay
    its internal handle names, so a version 1 graph runs exactly as before.
    """
    bindings: dict[str, ClientBinding] = {}
    for role, value in (clients or {}).items():
        try:
            bindings[role] = parse_binding(value)
        except ValueError:
            continue  # validation already reported it if the graph uses the role
    lowered, _ = _lower(spec, dict(inputs or {}), bindings, top=True, keep_v1_handles=keep_v1_handles)
    return lowered


def _renames(node: Mapping, keep_v1_handles: bool) -> Optional[Mapping]:
    ui = node.get('ui')
    if keep_v1_handles and isinstance(ui, Mapping) and isinstance(ui.get('handles'), Mapping):
        return ui['handles']
    return None


def _inner_settings(node: Mapping, edges: list) -> dict:
    """What build() decides for an inner node: which child streams reach the run, and
    (tool mode) the tool definition derived from its subgraph."""
    data = node_data(node)
    node_id = node['id']
    wired_outputs = {edge.get('sourceHandle') for edge in edges
                     if isinstance(edge, Mapping) and edge.get('source') == node_id}
    forward = bool(data.get('forward_streams'))
    settings: dict[str, Any] = {'forward_content': forward or 'stream' in wired_outputs,
                                'forward_reasoning': forward or 'reasoning_stream' in wired_outputs}
    flow = subgraph_of(data)
    if data.get('tool_mode') and flow is not None:
        wired_inputs = {edge.get('targetHandle') for edge in edges
                        if isinstance(edge, Mapping) and edge.get('target') == node_id}
        settings.update(tool_definition(data, flow, wired_inputs))
    return settings


def _json_typed(port, node: Mapping) -> bool:
    """Whether an output port carries JSON (JSON or SCHEMA), for this node's config."""
    port_type = port.type_for(node_data(node)) if isinstance(port, Port) else getattr(port, 'port', None)
    return port_type in (PortType.JSON, PortType.SCHEMA)


def _lower_fallback(node: Mapping, data: dict, renames: Optional[Mapping]) -> None:
    """``policy.on_error.fallback`` names output ports; the node keys its outputs by handle."""
    policy = data.get('policy')
    on_error = policy.get('on_error') if isinstance(policy, Mapping) else None
    fallback = on_error.get('fallback') if isinstance(on_error, Mapping) else None
    definition = get_definition(node.get('type'))
    if not isinstance(fallback, Mapping) or definition is None:
        return
    lowered = {}
    for name, value in fallback.items():
        port = definition.v2_port(name, 'output', node_data(node))
        lowered[port.resolve(renames) if isinstance(port, Port) else name] = value
    on_error['fallback'] = lowered


def _lower(spec: Mapping, inputs: dict, bindings: dict, *, top: bool,
           keep_v1_handles: bool) -> tuple[dict, float]:
    lowered: dict[str, Any] = {key: spec[key] for key in RUNTIME_TOP_LEVEL_KEYS if key in spec}
    lowered = {key: (value if key == 'hooks' else copy.deepcopy(value)) for key, value in lowered.items()}
    by_id = {node['id']: node for node in spec['nodes']}
    nodes, client_roles, child_seconds = [], {}, 0.0
    lowered_data: dict[str, dict] = {}
    for node in spec['nodes']:
        node_type = node['type']
        data = copy.deepcopy(node_data(node))
        flow = data.get('flow')
        if node_type == 'inner':
            data.update(_inner_settings(node, spec['edges']))
        if node_type == 'inner' and isinstance(flow, Mapping):
            if isinstance(flow.get('nodes'), list) and isinstance(flow.get('edges'), list):
                # A saved graph that was version 1 runs as version 1 did (the bridge).
                v1 = keep_v1_handles or (isinstance(flow, ResolvedFlow) and flow.migrated)
                data['magic_flow'], seconds = _lower(data.pop('flow'), {}, bindings, top=False, keep_v1_handles=v1)
                child_seconds += seconds
            else:
                data['magic_flow'] = data.pop('flow')  # version 1 bridge: the inner node reports it
        elif node_type == 'user_input' and data.get('input') is not None:
            name = data['input']
            # A passed value is data; the default is graph-authored, so an
            # {{env.NAME}} in it is an env reference (resolved only in a
            # connection setting it reaches unchanged, see EnvReference).
            data['value'] = (copy.deepcopy(inputs[name]) if top and name in inputs
                             else mark_env_references(data.get('default')))
        elif node_type == 'client' and data.get('ref') is not None:
            binding = bindings[data['ref']]
            client_roles[node['id']] = binding
            data = binding.client_data()
        renames = _renames(node, keep_v1_handles)
        _lower_fallback(node, data, renames)
        if renames is not None:
            data['handles'] = copy.deepcopy(dict(renames))
        lowered_data[node['id']] = data
        nodes.append({'id': node['id'], 'type': node_type, 'data': data})

    edges = []
    slots: dict[str, int] = defaultdict(int)
    llm_bindings: dict[str, ClientBinding] = {}
    chat_consumers: dict[str, list] = defaultdict(list)
    for edge in spec['edges']:
        new = {key: copy.deepcopy(edge[key]) for key in ('id', 'source', 'target', 'sourceHandle', 'targetHandle',
                                                          'hooks') if key in edge}
        source, target = by_id.get(edge.get('source')), by_id.get(edge.get('target'))
        if source is None or target is None or get_definition(source.get('type')) is None \
                or get_definition(target.get('type')) is None:
            edges.append(new)
            continue
        source_port = get_definition(source['type']).v2_port(edge.get('sourceHandle'), 'output', node_data(source))
        target_port = get_definition(target['type']).v2_port(edge.get('targetHandle'), 'input', node_data(target))
        target_renames = _renames(target, keep_v1_handles)
        if isinstance(source_port, Port):
            new['sourceHandle'] = source_port.resolve(_renames(source, keep_v1_handles))
        family = tool_slot_family(target)
        if isinstance(target_port, Port) and family is not None and target_port.handle == family.shares:
            prefix = family.resolve_prefix(target_renames)
            suffix = (family.generated_prefix or TOOL_SLOT_PREFIX)[len(family.prefix or ''):]
            new['targetHandle'] = f'{prefix}{suffix}{slots[target["id"]]}'
            slots[target['id']] += 1
        elif isinstance(target_port, Port):
            new['targetHandle'] = target_port.resolve(target_renames)
        if target['type'] == 'parser' and source_port is not None and _json_typed(source_port, source):
            # A template variable fed by a JSON-typed output has its text parsed as JSON.
            parse = lowered_data[target['id']].setdefault('parse_json', [])
            if new.get('targetHandle') not in parse:
                parse.append(new.get('targetHandle'))
        if target['type'] == 'llm' and isinstance(target_port, Port):
            if target_port.name == 'client' and source['id'] in client_roles:
                llm_bindings[target['id']] = client_roles[source['id']]
            elif target_port.name == 'chat' and source['type'] == 'chat':
                chat_consumers[source['id']].append(target['id'])
        edges.append(new)

    for llm_id, binding in llm_bindings.items():
        binding.apply_to_llm(lowered_data[llm_id])
    for chat_id, llm_ids in chat_consumers.items():
        bound = [llm_bindings[llm_id] for llm_id in llm_ids if llm_id in llm_bindings]
        if bound:
            # Validation rejected a chat whose consumers' roles set different budgets.
            bound[0].apply_to_chat(lowered_data[chat_id])

    # Without an authored timeout, a node may wait as long as the bound model
    # calls of this graph and its inner flows take together (each binding's
    # ``timeout`` is its provider request time; AgentFlowModel needs >= 1 s).
    seconds = sum(binding.timeout for binding in llm_bindings.values() if binding.timeout) + child_seconds
    if 'timeout' not in spec and seconds:
        lowered['timeout'] = max(seconds, 1.0)
    lowered['nodes'] = nodes
    lowered['edges'] = edges
    return lowered, seconds
