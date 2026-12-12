"""``migrate_v1_to_v2``: graph JSON version 1 to version 2, as a pure function.

It changes the shape of a graph, never what it does. Rules, in order:

1. A ``{"content": {...}}`` wrapper is flattened (outer keys win, as build() did).
2. ``schema_version: 2`` is added; ``contract_config`` is dropped (strict is
   the only mode) and so is a JSON ``hooks`` object (build() ignored it).
3. Other graph-level keys the runtime never read (``version``, a graph
   ``name``...) move into ``metadata``; ``metadata`` stays. Editor draft
   markers (``unresolved_*``) stay where they are, so validation still rejects them.
4. ``note`` and ``section`` nodes (editor annotations) and their edges move to
   the graph's ``ui``.
5. Every node key other than ``id``, ``type`` and ``data`` (``position``,
   ``width``, ``selected``...) moves to the node's ``ui``; so do the editor
   fields kept in ``data`` (``customName``, ``isCollapsed``, ``debugInfo``,
   ``metadata``, ``position``..., parser and conditional ``inputs``, llm
   ``toolInputs``, node_tool ``collapsed``/``parametersDraft``/
   ``validationErrors``, skills ``propsDrafts``) and all of an ``end`` or
   ``void`` node's data (version 1 never read it).
6. Field aliases collapse into the version 2 name with the precedence the
   config models applied (see each definition's ``field_aliases``).
7. Fields with no effect are dropped: hook ``hook_type``, user_input
   ``template`` and ``images`` (build() overwrote it), chat ``message`` (same),
   inner ``parent_state_mapping`` (run_agent never passed the state it mapped),
   ``extra_data`` outside client and llm nodes, an edge hook's ``hook_type``;
   chat ``memory.max_input_tokens`` becomes ``max_input_tokens`` when that is unset.
8. ``memory_entries`` lose ``id``, ``source_id`` and ``created_at`` (the
   runtime generates them); unfinished codex entries (no trigger or no
   content) move to ``ui.codex_drafts``.
9. A symbolic client ``{"client_binding": "<role>"}`` becomes ``{"ref": "<role>"}``;
   concrete settings next to it are dropped (the binding replaces them).
10. Edge ``sourceHandle``/``targetHandle`` become version 2 port names, read
    through ``data.handles`` renames and the node's mode; ``data.handles``
    then moves to ``ui.handles``. Tool edges into an llm (numbered
    ``handle-tool-<n>`` slots, or no targetHandle) target ``tools`` and their
    source is the provider's ``tool`` output; they are reordered among
    themselves so build() numbers the slots in the order version 1 sorted them.
    Any handle into a ``void`` node becomes its ``input`` (version 1 accepted any).
    Names the graph chooses (parser variables, conditional context and
    routes, python_exec handler keys) and names no port has stay as they are.
11. Other edge keys (``_comment``, ``sourcePort``, editor styling) move to the edge's ``ui``.
12. Each ``inner`` flow is migrated the same way (into ``data.flow``), and an
    ``inner`` node outside tool mode gets ``forward_streams: true``: version 1
    forwarded every sub-flow's content and reasoning events to the run, which
    version 2 does only when the node's stream outputs are wired or it says so.
13. Version 1 gave the run's history (``build(..., history_messages=...)``) to
    every llm and, inside inner flows, to every node; version 2 gives it where
    it is wired. The chat input's ``history`` output is connected to the
    ``chat`` input of every llm that has no edge into it, and to the
    ``history`` input of every ``inner`` node whose flow has an llm or a chat
    node (edge ids ``history-<node id>``). A graph without a chat input gets no
    such edge.
14. Version 1 parsed the text of every parser variable as JSON (a text that is
    not JSON stayed the text); version 2 does it for a variable fed by a
    JSON-typed output or listed in ``parse_json``. Each parser gets
    ``parse_json`` listing the variables its edges feed that its template reads
    as JSON: used in any way other than written out as they are (``{{ v }}``),
    for example ``{{ v.name }}``, ``{% for x in v %}``, ``{% if v %}``,
    ``{{ v | tojson }}``; every variable when the template does not parse. A
    variable only written out is text: version 1 wrote JSON-looking text there
    as a Python repr (``{'a': 1}``), the migrated graph writes the text.
15. Version 1 started the agent loop's system prompt with a tool manifest and
    offered magic-llm's ``todowrite``/``todoread`` tools; version 2 does each
    only when the llm declares it. Every llm gets ``tool_manifest: true`` and
    ``agent_config.builtin_todo_tools: true``. An llm without ``agent_config``
    gets one, and the agent-loop keys of its ``extra_data``
    (``max_iterations``, ``wall_clock_timeout``, ``per_tool_timeout``,
    ``max_parallel_tools``, ``max_output_chars``) move into it. Version 1 read
    ``max_iterations`` there; it sent the other four to the provider as
    request options, which version 2 does not.

Edges stay edges even when version 1 never ran them (no ``targetHandle``, a
self-loop, a missing node or port): version 1 still validated them, and
version 2 validation reports them.

A graph that already declares ``schema_version`` is returned unchanged (as a copy).
"""
from __future__ import annotations

import copy
from typing import Any, Mapping, Optional

from magic_agents.registry import Port, get_definition
from magic_agents.spec.format import RUNTIME_TOP_LEVEL_KEYS, SCHEMA_VERSION, is_v2
from magic_agents.spec.tools import tool_edge_output, tool_slot_family

UI_NODE_TYPES = frozenset({'note', 'section'})
DRAFT_MARKERS = ('unresolved_messaging', 'unresolved_hook_target', 'unresolved_hook_child_calls')
EDITOR_DATA_FIELDS = frozenset({
    'customName', 'isCollapsed', 'debugInfo', 'metadata', 'dragging', 'selected', 'positionAbsolute',
    'measured', 'resizing', 'width', 'height',
})
EDITOR_DATA_FIELDS_BY_TYPE = {
    'parser': frozenset({'inputs'}),
    'conditional': frozenset({'inputs'}),
    'llm': frozenset({'toolInputs'}),
    'node_tool': frozenset({'collapsed', 'parametersDraft', 'validationErrors'}),
    'skills': frozenset({'propsDrafts'}),
}
# Alias groups whose config model takes the first value that is not None.
_FIRST_SET = {
    'parser': {'text': ('text', 'content', 'template')},
    'text': {'text': ('text', 'content')},
    'user_input': {'text': ('text', 'content', 'message')},
    'inner': {'flow': ('magic_flow', 'flow', 'graph', 'subgraph')},
    'client': {'engine': ('engine', 'provider'), 'api_info': ('api_info', 'config', 'credentials'),
               'model': ('model', 'model_name')},
    'fetch': {'url': ('url', 'endpoint'), 'params': ('params', 'query'), 'data': ('data', 'body'),
              'json_data': ('json_data', 'json_body')},
    'llm': {'max_tokens': ('max_tokens', 'max_output_tokens')},
}
# Fields that never had an effect.
_NO_EFFECT = {
    'hook': ('hook_type',),
    'user_input': ('template', 'images'),
    'chat': ('message',),
    # The parent flow_state it mapped into the child's extras was never passed
    # by run_agent (only Hook code wrote it); a subgraph takes values through
    # its named inputs.
    'inner': ('parent_state_mapping',),
}
_CONCRETE_CLIENT_FIELDS = ('engine', 'provider', 'model', 'model_name', 'api_info', 'config', 'credentials',
                           'endpoint', 'extra_data')


def migrate_v1_to_v2(spec: Any) -> Any:
    """A version 2 copy of a version 1 graph. Pure: ``spec`` is not modified."""
    if is_v2(spec) or not isinstance(spec, Mapping):
        return copy.deepcopy(spec)
    return _graph(spec)


# ── graph ────────────────────────────────────────────────────────────────

def _graph(spec: Mapping) -> dict:
    source = copy.deepcopy(dict(spec))
    if isinstance(source.get('content'), dict):
        from magic_agents.util.coordination_validation import normalize_definition
        source = normalize_definition(source)
        source.pop('content', None)
    out: dict[str, Any] = {'schema_version': SCHEMA_VERSION}
    metadata: dict[str, Any] = {}
    ui: dict[str, Any] = {}
    for key, value in source.items():
        if key in ('nodes', 'edges', 'contract_config', 'schema_version'):
            continue
        if key == 'hooks':
            if not isinstance(value, dict):
                out[key] = value  # a FlowHooks object passed from Python
            continue
        if key in RUNTIME_TOP_LEVEL_KEYS or key in DRAFT_MARKERS:
            out[key] = value
        elif key == 'metadata' and isinstance(value, dict):
            metadata.update(value)
        elif key == 'ui' and isinstance(value, dict):
            ui.update(value)
        else:
            metadata[key if key not in metadata else f'v1_{key}'] = value

    nodes = source.get('nodes')
    edges = source.get('edges')
    if not isinstance(nodes, list) or not isinstance(edges, list):
        # Not a graph validation can read; keep what is there for its errors.
        out.update({key: source[key] for key in ('nodes', 'edges') if key in source})
        return _finish(out, metadata, ui)

    annotation_ids = {node.get('id') for node in nodes
                      if isinstance(node, Mapping) and node.get('type') in UI_NODE_TYPES}
    if annotation_ids:
        ui['nodes'] = [node for node in nodes if isinstance(node, Mapping) and node.get('id') in annotation_ids]
        ui['edges'] = [edge for edge in edges if isinstance(edge, Mapping)
                       and (edge.get('source') in annotation_ids or edge.get('target') in annotation_ids)]
        nodes = [node for node in nodes if not (isinstance(node, Mapping) and node.get('id') in annotation_ids)]
        edges = [edge for edge in edges if not (isinstance(edge, Mapping) and (
            edge.get('source') in annotation_ids or edge.get('target') in annotation_ids))]

    by_id = {node.get('id'): node for node in nodes if isinstance(node, Mapping)}
    out['nodes'] = [_node(node) if isinstance(node, Mapping) else node for node in nodes]
    out['edges'] = _edges(edges, by_id)
    _wire_conversation(out['nodes'], out['edges'])
    _parse_read_variables(out['nodes'], out['edges'])
    _declare_agent_loop_extras(out['nodes'])
    return _finish(out, metadata, ui)


# Agent-loop settings version 1 read from an llm's extra_data.
_AGENT_LOOP_KEYS = ('max_iterations', 'wall_clock_timeout', 'per_tool_timeout', 'max_parallel_tools',
                    'max_output_chars')


def _declare_agent_loop_extras(nodes: list) -> None:
    """Rule 15: version 1 put a tool manifest in the agent loop's system prompt
    and offered magic-llm's todo tools; version 2 does each only when the llm
    declares it. Every llm gets ``tool_manifest: true`` and
    ``agent_config.builtin_todo_tools: true``; an llm without ``agent_config``
    gets one, holding the agent-loop keys of its ``extra_data``."""
    for node in nodes:
        if not isinstance(node, dict) or node.get('type') != 'llm':
            continue
        data = node.setdefault('data', {})
        if not isinstance(data, dict):
            continue
        data.setdefault('tool_manifest', True)
        config = data.get('agent_config')
        if config is None:
            config = {}
            extra = data.get('extra_data')
            if isinstance(extra, dict):
                for key in _AGENT_LOOP_KEYS:
                    if key in extra:
                        config[key] = extra.pop(key)
                if not extra:
                    data.pop('extra_data')
            data['agent_config'] = config
        if isinstance(config, dict):
            config.setdefault('builtin_todo_tools', True)


def _parse_read_variables(nodes: list, edges: list) -> None:
    """Rule 14: a parser variable its template reads as JSON is parsed, as version 1 did."""
    for node in nodes:
        if not isinstance(node, dict) or node.get('type') != 'parser':
            continue
        variables = []
        for edge in edges:
            name = edge.get('targetHandle') if isinstance(edge, Mapping) and edge.get('target') == node.get('id') else None
            if isinstance(name, str) and name not in variables:
                variables.append(name)
        data = node.get('data') if isinstance(node.get('data'), dict) else {}
        template = data.get('text', data.get('content', data.get('template')))
        variables = _read_as_json(template if isinstance(template, str) else '', variables)
        if variables:
            data = node.setdefault('data', {})
            if isinstance(data, dict):
                data['parse_json'] = list(dict.fromkeys([*(data.get('parse_json') or []), *variables]))


def _read_as_json(template: str, variables: list) -> list:
    """The variables a template uses other than written out as they are (``{{ v }}``): an
    attribute, an item, a loop, a test, a filter, arithmetic... Version 1 parsed their text as
    JSON first, so the template depends on it. A template that does not parse keeps them all."""
    from jinja2 import TemplateSyntaxError, nodes as jinja_nodes
    from magic_agents.util.template_parser import env

    try:
        tree = env.parse(template)
    except TemplateSyntaxError:
        return list(variables)
    wanted, read = set(variables), set()

    def visit(item, parent) -> None:
        if (isinstance(item, jinja_nodes.Name) and item.ctx == 'load' and item.name in wanted
                and not isinstance(parent, jinja_nodes.Output)):
            read.add(item.name)
        for child in item.iter_child_nodes():
            visit(child, item)

    visit(tree, None)
    return [name for name in variables if name in read]


# ── conversation ─────────────────────────────────────────────────────────

def _wire_conversation(nodes: list, edges: list) -> None:
    """Rule 13: version 1 gave the run's history to every llm without a chat
    edge, and to every node of an inner flow; version 2 gives it where it is
    wired. Connect the chat input's ``history`` to each such llm's ``chat``
    input, and to the ``history`` input of each inner node whose flow has an
    llm or a chat node."""
    chat_input = next((node.get('id') for node in nodes if isinstance(node, Mapping)
                       and node.get('type') == 'user_input' and _data_of(node).get('input') is None), None)
    if chat_input is None:
        return
    wired = {(edge.get('target'), edge.get('targetHandle')) for edge in edges if isinstance(edge, Mapping)}
    taken = {edge.get('id') for edge in edges if isinstance(edge, Mapping)}
    for node in nodes:
        if not isinstance(node, Mapping):
            continue
        node_id, node_type = node.get('id'), node.get('type')
        if node_type == 'llm' and (node_id, 'chat') not in wired:
            port = 'chat'
        elif node_type == 'inner' and (node_id, 'history') not in wired \
                and _has_conversation(_data_of(node).get('flow')):
            port = 'history'
        else:
            continue
        edge_id, suffix = f'history-{node_id}', 1
        while edge_id in taken:
            suffix += 1
            edge_id = f'history-{node_id}-{suffix}'
        taken.add(edge_id)
        edges.append({'id': edge_id, 'source': chat_input, 'sourceHandle': 'history',
                      'target': node_id, 'targetHandle': port})


def _data_of(node: Mapping) -> Mapping:
    return node.get('data') if isinstance(node.get('data'), Mapping) else {}


def _has_conversation(flow: Any) -> bool:
    """Whether a (migrated) flow has an llm or a chat node, in it or in its own inner flows."""
    if not isinstance(flow, Mapping) or not isinstance(flow.get('nodes'), list):
        return False
    return any(isinstance(node, Mapping) and (node.get('type') in ('llm', 'chat')
                                              or _has_conversation(_data_of(node).get('flow')))
               for node in flow['nodes'])


def _finish(out: dict, metadata: dict, ui: dict) -> dict:
    if metadata:
        out['metadata'] = metadata
    if ui:
        out['ui'] = ui
    return out


# ── nodes ────────────────────────────────────────────────────────────────

def _node(node: Mapping) -> dict:
    node_type = node.get('type')
    out: dict[str, Any] = {key: node[key] for key in ('id', 'type') if key in node}
    ui: dict[str, Any] = {}
    for key, value in node.items():
        if key in ('id', 'type', 'data'):
            continue
        if key == 'ui' and isinstance(value, dict):
            ui.update(value)
        else:
            ui[key] = value
    data = node.get('data')
    if isinstance(data, dict):
        data = _data(node_type, dict(data), ui)
    if data is not None or 'data' in node:
        out['data'] = data
    if ui:
        out['ui'] = ui
    return out


def _data(node_type: Any, data: dict, ui: dict) -> dict:
    for key in EDITOR_DATA_FIELDS | EDITOR_DATA_FIELDS_BY_TYPE.get(node_type, frozenset()):
        if key in data:
            ui[key] = data.pop(key)
    if 'position' in data:
        ui['position' if 'position' not in ui else 'data_position'] = data.pop('position')
    if 'handles' in data:
        ui['handles'] = data.pop('handles')
    if node_type in ('end', 'void'):
        ui.update(data)  # version 1 never read an end or void node's data
        return {}
    definition = get_definition(node_type)
    if definition is None:
        return data

    for canonical, names in _FIRST_SET.get(node_type, {}).items():
        present = [name for name in names if name in data]
        if not present:
            continue
        values = [data.pop(name) for name in present]
        chosen = next((value for value in values if value is not None), None)
        data[canonical] = chosen
    if node_type == 'send_message':
        for canonical, alias in (('message', 'content'), ('json_extras', 'extras')):
            if alias in data:
                value = data.pop(alias)
                if not data.get(canonical) and value:
                    data[canonical] = value
    if node_type == 'llm' and 'json_mode' in data:
        if data.pop('json_mode') is True and data.get('json_output', False) is False:
            data['json_output'] = True
    for key in _NO_EFFECT.get(node_type, ()):
        data.pop(key, None)
    if not definition.extra_data:
        data.pop('extra_data', None)

    if node_type == 'chat' and 'memory' in data:
        memory = data.pop('memory')
        if isinstance(memory, dict) and memory and 'max_input_tokens' in memory and data.get('max_input_tokens') is None:
            data['max_input_tokens'] = memory['max_input_tokens']
    if node_type == 'client' and 'client_binding' in data:
        role = data.pop('client_binding')
        for key in _CONCRETE_CLIENT_FIELDS:
            data.pop(key, None)
        data['ref'] = role
    if node_type == 'memory' and isinstance(data.get('memory_entries'), list):
        for entry in data['memory_entries']:
            if isinstance(entry, dict):
                for key in ('id', 'source_id', 'created_at'):
                    entry.pop(key, None)
    if node_type == 'codex' and isinstance(data.get('codex_entries'), list):
        complete, drafts = [], []
        for entry in data['codex_entries']:
            (complete if _complete_codex_entry(entry) else drafts).append(entry)
        data['codex_entries'] = complete
        if drafts:
            ui['codex_drafts'] = drafts
    if node_type == 'inner' and isinstance(data.get('flow'), Mapping):
        data['flow'] = migrate_v1_to_v2(data['flow'])
    if node_type == 'inner' and not data.get('tool_mode'):
        # Version 1 forwarded every sub-flow's content and reasoning to the run;
        # version 2 forwards them only when the node says so (or wires them).
        data['forward_streams'] = True
    return data


def _complete_codex_entry(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return True  # not a draft: validation reports it
    triggers, content = entry.get('triggers'), entry.get('content')
    has_trigger = isinstance(triggers, list) and any(isinstance(t, str) and t.strip() for t in triggers)
    return has_trigger and isinstance(content, str) and bool(content.strip())


# ── edges ────────────────────────────────────────────────────────────────

def _edges(edges: list, by_id: Mapping) -> list:
    out = []
    tool_edges: dict[Any, list[int]] = {}  # llm id -> positions of its tool edges in ``out``
    for edge in edges:
        if not isinstance(edge, Mapping):
            out.append(copy.deepcopy(edge))
            continue
        new: dict[str, Any] = {}
        ui: dict[str, Any] = {}
        for key, value in edge.items():
            if key in ('id', 'source', 'target', 'sourceHandle', 'targetHandle'):
                new[key] = value
            elif key == 'hooks':
                hooks = copy.deepcopy(value)
                if isinstance(hooks, dict):
                    hooks.pop('hook_type', None)
                new[key] = hooks
            elif key == 'ui' and isinstance(value, dict):
                ui.update(value)
            else:
                ui[key] = value
        source, target = by_id.get(edge.get('source')), by_id.get(edge.get('target'))
        tool_output = tool_edge_output(source, target) if source is not None and target is not None else None
        if tool_output is not None:
            new['sourceHandle'] = tool_output.name
            if edge.get('targetHandle'):
                new['targetHandle'] = _port_name(target, edge['targetHandle'], 'input')
            else:
                new['targetHandle'] = _tools_port(target).name
        else:
            if source is not None and isinstance(edge.get('sourceHandle'), str):
                new['sourceHandle'] = _port_name(source, edge['sourceHandle'], 'output')
            if target is not None and isinstance(edge.get('targetHandle'), str):
                new['targetHandle'] = _port_name(target, edge['targetHandle'], 'input')
        if ui:
            new['ui'] = ui
        if target is not None and tool_slot_family(target) is not None \
                and new.get('targetHandle') == _tools_port(target).name:
            tool_edges.setdefault(edge.get('target'), []).append(len(out))
        out.append(new)
    _keep_tool_order(out, edges, by_id, tool_edges)
    return out


def _tools_port(node: Mapping) -> Port:
    family = tool_slot_family(node)
    definition = get_definition(node.get('type'))
    return next(port for port in definition.inputs if port.handle == family.shares)


def _port_name(node: Mapping, handle: str, direction: str) -> str:
    """The version 2 name of the port a version 1 edge end names (or ``handle`` as is)."""
    definition = get_definition(node.get('type'))
    data = node.get('data') if isinstance(node.get('data'), Mapping) else {}
    if definition is None:
        return handle
    if node.get('type') == 'void' and direction == 'input':
        return definition.inputs[0].name  # version 1 accepted any handle into a void node
    renames = data.get('handles') if isinstance(data.get('handles'), Mapping) else None
    view = definition.ports_for(data)
    ports, families = ((view.inputs, view.input_families) if direction == 'input'
                       else (view.outputs, view.output_families))
    for port in ports:
        if port.resolve(renames) == handle:
            if port.alias_of is not None:
                port = next(p for p in ports if p.handle == port.alias_of)
            return port.name if port.v2 else handle
    for family in families:
        if family.internal:
            prefix = family.resolve_prefix(renames)
            if isinstance(prefix, str) and prefix and handle.startswith(prefix):
                shared = next((p for p in ports if p.handle == family.shares), None)
                return shared.name if shared is not None else handle
    return handle


def _keep_tool_order(out: list, v1_edges: list, by_id: Mapping, tool_edges: dict) -> None:
    """Reorder each llm's tool edges so build() numbers the slots in the order
    version 1 sorted them (an llm reads its tools sorted by slot name)."""
    if not tool_edges:
        return
    from magic_agents.agt_flow import _assign_tool_handles
    nodes = copy.deepcopy([node for node in by_id.values()])
    simulated = copy.deepcopy([edge for edge in v1_edges if isinstance(edge, Mapping)])
    _assign_tool_handles(nodes, simulated)
    v1_slot = {}
    mapped = [index for index, edge in enumerate(out) if isinstance(edge, Mapping)]
    for position, edge in zip(mapped, simulated):
        v1_slot[position] = edge.get('targetHandle') or ''
    for positions in tool_edges.values():
        if len(positions) < 2:
            continue
        ordered = sorted(positions, key=lambda position: v1_slot.get(position, ''))  # stable
        slots = sorted(range(len(positions)), key=lambda slot: _slot_name(slot))
        edges = [out[position] for position in ordered]
        for rank, slot in enumerate(slots):
            out[positions[slot]] = edges[rank]


def _slot_name(slot: int) -> str:
    from magic_agents.spec.lower import TOOL_SLOT_PREFIX
    return f'{TOOL_SLOT_PREFIX}{slot}'
