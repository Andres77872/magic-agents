"""A graph's declared interface: what a caller passes in and gets out.

The editor, an HTTP API and an ``inner`` node that runs the graph as a custom
node all read it from here.
"""
from __future__ import annotations

from typing import Any, Mapping

from magic_agents.registry import Port, PortType, get_definition
from magic_agents.spec.format import SCHEMA_VERSION, inner_flow, node_data, require_graph_format
from magic_agents.spec.refs import expand_refs, inner_ref


def graph_interface(spec: Any, *, graphs: Any = None) -> dict:
    """The interface of a graph in version 2 format.

    - ``inputs``: the named inputs (``user_input`` nodes with ``data.input``):
      ``name``, ``port``, ``required``, ``default`` and ``description`` (when
      set) and ``node_id``.
    - ``chat_input``: the conventional ``user_input`` node(s) and their output
      ports (the request message, files, images and extras), or None.
    - ``outputs``: the named outputs (``end`` nodes with ``data.output``):
      ``name``, ``port`` (the type of what feeds the end node: the source
      port's type when every edge into it has the same one, else ``ANY``) and
      ``node_id``. Named outputs are always returned to the caller.
    - ``streams``: the streams that reach the caller's run stream:
      ``{"node": path, "type": node type, "port": "stream" | "reasoning_stream",
      "event": "content" | "reasoning"}``. Every ``llm`` and ``send_message``
      node of the graph; inside an ``inner`` node (not in tool mode) only those
      it forwards (its ``stream`` / ``reasoning_stream`` output is wired, or
      ``forward_streams``), recursively. A tool-mode inner forwards nothing.
    - ``client_roles``: every model role a ``client`` node references
      (``data.ref``), inner flows (and, with ``graphs``, saved graphs) included,
      with the paths of those nodes; build() needs a binding for each.
    - ``refs``: the saved graphs ``inner`` nodes reference: ``ref``,
      ``revision`` and the paths of those nodes. Without ``graphs`` only the
      references this graph (and its embedded flows) makes; with ``graphs``
      (a resolver, as build() takes) those of the saved graphs too.
    """
    graph = expand_refs(spec, graphs).spec if graphs is not None else spec
    require_graph_format(graph)
    return _interface(graph)


def _interface(graph: Mapping) -> dict:
    """Derive ports even while validation is collecting errors in child graphs."""
    nodes = graph.get('nodes') if isinstance(graph, Mapping) else None
    nodes = [node for node in nodes if isinstance(node, Mapping)] if isinstance(nodes, list) else []
    edges = graph.get('edges') if isinstance(graph, Mapping) and isinstance(graph.get('edges'), list) else []
    by_id = {node.get('id'): node for node in nodes}
    inputs, outputs, chat_nodes = [], [], []
    for node in nodes:
        data = node_data(node)
        if node.get('type') == 'user_input':
            if data.get('input') is None:
                chat_nodes.append(node.get('id'))
                continue
            entry = {'name': data['input'], 'port': data.get('port'),
                     'required': data['required'] if isinstance(data.get('required'), bool) else 'default' not in data,
                     'node_id': node.get('id')}
            if 'default' in data:
                entry['default'] = data['default']
            if isinstance(data.get('description'), str):
                entry['description'] = data['description']
            inputs.append(entry)
        elif node.get('type') == 'end' and data.get('output') is not None:
            outputs.append({'name': data['output'], 'port': _fed_type(node.get('id'), by_id, edges),
                            'node_id': node.get('id')})
    chat_input = None
    if chat_nodes:
        ports = [port.name for port in get_definition('user_input').v2_ports({}).outputs]
        chat_input = {'node_ids': chat_nodes, 'ports': ports}
    roles: dict[str, list] = {}
    _roles(graph, (), roles)
    refs: dict[tuple, list] = {}
    _refs(graph, (), refs)
    return {
        'schema_version': SCHEMA_VERSION,
        'inputs': inputs,
        'chat_input': chat_input,
        'outputs': outputs,
        'streams': _streams(graph, ()),
        'client_roles': [{'role': role, 'nodes': paths} for role, paths in sorted(roles.items())],
        'refs': [{'ref': ref, 'revision': revision, 'nodes': paths}
                 for (ref, revision), paths in sorted(refs.items(), key=lambda item: (item[0][0], str(item[0][1])))],
    }


def _fed_type(end_id: Any, by_id: Mapping, edges: list) -> str:
    """The port type of what feeds an end node (ANY when edges disagree or none do)."""
    types = set()
    for edge in edges:
        if not isinstance(edge, Mapping) or edge.get('target') != end_id:
            continue
        source = by_id.get(edge.get('source'))
        definition = get_definition(source.get('type')) if isinstance(source, Mapping) else None
        if definition is None:
            return PortType.ANY
        data = node_data(source)
        port = definition.v2_port(edge.get('sourceHandle'), 'output', data)
        if port is None:
            return PortType.ANY
        types.add(port.type_for(data) if isinstance(port, Port) else port.port)
    return types.pop() if len(types) == 1 else PortType.ANY


def _streams(graph: Any, path: tuple) -> list[dict]:
    found = []
    nodes = graph.get('nodes') if isinstance(graph, Mapping) else None
    edges = graph.get('edges') if isinstance(graph, Mapping) and isinstance(graph.get('edges'), list) else []
    for node in nodes if isinstance(nodes, list) else ():
        if not isinstance(node, Mapping):
            continue
        node_type, node_id = node.get('type'), str(node.get('id'))
        node_path = '/'.join((*path, node_id))
        if node_type == 'llm':
            found.append({'node': node_path, 'type': 'llm', 'port': 'stream', 'event': 'content'})
            found.append({'node': node_path, 'type': 'llm', 'port': 'reasoning_stream', 'event': 'reasoning'})
        elif node_type == 'send_message':
            found.append({'node': node_path, 'type': 'send_message', 'port': 'stream', 'event': 'content'})
        elif node_type == 'inner':
            data = node_data(node)
            flow = inner_flow(node)
            if data.get('tool_mode') or not isinstance(flow, Mapping):
                continue
            wired = {edge.get('sourceHandle') for edge in edges
                     if isinstance(edge, Mapping) and edge.get('source') == node.get('id')}
            forward = bool(data.get('forward_streams'))
            events = {event for event, port in (('content', 'stream'), ('reasoning', 'reasoning_stream'))
                      if forward or port in wired}
            found.extend(entry for entry in _streams(flow, (*path, node_id)) if entry['event'] in events)
    return found


def _roles(graph: Any, path: tuple, roles: dict) -> None:
    nodes = graph.get('nodes') if isinstance(graph, Mapping) else None
    for node in nodes if isinstance(nodes, list) else ():
        if not isinstance(node, Mapping):
            continue
        data = node_data(node)
        if node.get('type') == 'client' and isinstance(data.get('ref'), str):
            roles.setdefault(data['ref'], []).append('/'.join((*path, str(node.get('id')))))
        flow = inner_flow(node)
        if isinstance(flow, Mapping):
            _roles(flow, (*path, str(node.get('id'))), roles)


def _refs(graph: Any, path: tuple, refs: dict) -> None:
    nodes = graph.get('nodes') if isinstance(graph, Mapping) else None
    for node in nodes if isinstance(nodes, list) else ():
        if not isinstance(node, Mapping):
            continue
        node_path = (*path, str(node.get('id')))
        reference = inner_ref(node)
        if reference is not None:
            refs.setdefault(reference, []).append('/'.join(node_path))
        flow = inner_flow(node)
        if isinstance(flow, Mapping):
            _refs(flow, node_path, refs)
