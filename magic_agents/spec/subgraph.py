"""The ports of an ``inner`` node, derived from its subgraph's interface.

An ``inner`` node is a custom node: its subgraph (embedded in ``data.flow``
or loaded by ``data.ref``) declares named inputs (``user_input`` nodes with
``data.input``) and named outputs (``end`` nodes with ``data.output``). The
node gets one input port per named input (its name, port type, ``required``)
and one output port per named output (its name; the type of what feeds that
``end`` node).

The generic ports stay for a subgraph with the conventional chat input:

- inputs ``input`` (the child's chat message) and ``extras`` exist when the
  subgraph has a chat input (``user_input`` without ``data.input``) or declares
  no named input at all;
- input ``history`` (the child's conversation: its chat input's ``history``
  output and its chat nodes' base) exists when the subgraph has a chat input or
  a chat node. It is a context input: it never makes the node run on its own;
- outputs ``stream``, ``content``, ``extras`` and ``reasoning_stream`` always
  exist (tool mode has only ``tool``). A named output called ``content`` or
  ``extras`` replaces the generic output of that name (it carries the named
  output's value).

A named input called like a generic input that is present, a named output
called ``stream`` or ``reasoning_stream``, or a name that is not lower
snake_case gets no port; validation reports it (``INNER_PORT_CONFLICT``,
``INNER_PORT_NAME``).

A ``TOOL`` input takes any number of edges (cardinality many): the child
receives the list of every tool connected to it, in edge order, and passes it
on (connect its ``value`` to an llm's ``tools``). Tool objects are passed by
reference, never copied.

In tool mode the llm's call supplies the named inputs: a derived input is
required only when its type cannot be a tool argument (``MODEL``, ``SKILL``,
``TOOL``); a wired input is fixed for every call and is not a parameter.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from magic_agents.registry.ports import PORT_NAME_PATTERN, Port, PortType
from magic_agents.spec.format import is_v2, node_data

INPUT_HANDLE_PREFIX = 'handle-inner-input-'
OUTPUT_HANDLE_PREFIX = 'handle-inner-output-'
GENERIC_INPUTS = ('input', 'extras', 'history')
GENERIC_OUTPUTS = ('stream', 'content', 'extras', 'reasoning_stream')
# Generic outputs a named output of the same name replaces; the other two are streams.
REPLACEABLE_OUTPUTS = ('content', 'extras')
RESERVED_OUTPUTS = ('stream', 'reasoning_stream')

# Port types a tool argument cannot carry (live objects: a model client,
# skills, tools): such an input is wired or keeps its default, and its value
# reaches the child by reference.
NOT_ARGUMENT_TYPES = frozenset({PortType.MODEL, PortType.SKILL, PortType.TOOL})
# Port types whose derived input takes every connected edge, delivered as a list.
COLLECTED_TYPES = frozenset({PortType.TOOL})

# The JSON Schema of a tool argument of each port type (anything else: any value).
ARGUMENT_SCHEMAS: Mapping[str, dict] = {
    PortType.TEXT: {'type': 'string'},
    PortType.CONTEXT: {'type': 'string'},
    PortType.SCHEMA: {'type': 'object'},
    PortType.MESSAGES: {'type': 'array', 'items': {'type': 'object'}},
    PortType.IMAGE: {'type': 'array'},
    PortType.FILE: {'type': 'array'},
}


def subgraph_of(data: Any) -> Optional[Mapping]:
    """The version 2 subgraph of an inner node's data (embedded or loaded), or None."""
    if not isinstance(data, Mapping):
        return None
    flow = data.get('flow')
    if isinstance(flow, Mapping) and is_v2(flow) and isinstance(flow.get('nodes'), list):
        return flow
    return None


class SubgraphShape:
    """The named inputs and outputs of a subgraph, as an inner node exposes them."""

    def __init__(self, flow: Mapping):
        from magic_agents.spec.interface import graph_interface
        interface = graph_interface(flow)
        self.inputs: list[dict] = interface['inputs']
        self.outputs: list[dict] = interface['outputs']
        self.chat_input: bool = interface['chat_input'] is not None
        # The generic input ports: the conventional chat input, or no named input at all.
        self.generic_inputs: bool = self.chat_input or not self.inputs
        # The history port: something in the subgraph takes a conversation.
        self.takes_conversation: bool = self.chat_input or any(
            isinstance(node, Mapping) and node.get('type') == 'chat' for node in flow.get('nodes') or ())
        self.metadata: Mapping = flow.get('metadata') if isinstance(flow.get('metadata'), Mapping) else {}

    def generic_input_names(self) -> tuple:
        names = ('input', 'extras') if self.generic_inputs else ()
        return names + (('history',) if self.takes_conversation else ())

    def problems(self, tool_mode: bool) -> list[tuple[str, str, str]]:
        """``(code, kind, name)`` for every named input/output that cannot be a port."""
        found = []
        for kind, entries, taken in (('input', self.inputs, self.generic_input_names()),
                                     ('output', [] if tool_mode else self.outputs, RESERVED_OUTPUTS)):
            for entry in entries:
                name = entry['name']
                if not isinstance(name, str) or not PORT_NAME_PATTERN.match(name):
                    found.append(('INNER_PORT_NAME', kind, name))
                elif name in taken:
                    found.append(('INNER_PORT_CONFLICT', kind, name))
        return found


def _valid(name: Any, taken) -> bool:
    return isinstance(name, str) and bool(PORT_NAME_PATTERN.match(name)) and name not in taken


def input_ports(shape: SubgraphShape, tool_mode: bool) -> tuple[Port, ...]:
    ports = []
    for entry in shape.inputs:
        if not _valid(entry['name'], shape.generic_input_names()):
            continue
        port_type = entry.get('port') or PortType.ANY
        required = bool(entry['required']) and (not tool_mode or port_type in NOT_ARGUMENT_TYPES)
        ports.append(Port(f"{INPUT_HANDLE_PREFIX}{entry['name']}", port_type, entry.get('description') or '',
                          required=required, name=entry['name'],
                          **({'cardinality': 'many', 'merge_policy': 'collect'} if port_type in COLLECTED_TYPES
                             else {'cardinality': 'one'})))
    return tuple(ports)


def output_ports(shape: SubgraphShape) -> tuple[Port, ...]:
    return tuple(
        Port(f"{OUTPUT_HANDLE_PREFIX}{entry['name']}", entry.get('port') or PortType.ANY,
             entry.get('description') or '', name=entry['name'])
        for entry in shape.outputs if _valid(entry['name'], RESERVED_OUTPUTS)
    )


def derive_inner_ports(data: Mapping, view):
    """NodeDefinition.derive_ports of ``inner``: the ports of a node with this subgraph."""
    from magic_agents.registry.definition import PortView
    flow = subgraph_of(data)
    if flow is None:
        return view
    shape = SubgraphShape(flow)
    tool_mode = view.mode == 'tool'
    generic = shape.generic_input_names()
    inputs = [port for port in view.inputs if port.name not in GENERIC_INPUTS or port.name in generic]
    inputs.extend(input_ports(shape, tool_mode))
    outputs = list(view.outputs)
    if not tool_mode:
        derived = output_ports(shape)
        replaced = {port.name for port in derived}
        outputs = [port for port in outputs if port.name not in replaced] + list(derived)
    return PortView(view.mode, tuple(inputs), tuple(outputs), view.input_families, view.output_families)


def tool_definition(data: Mapping, flow: Mapping, wired: set) -> dict:
    """The tool an ``inner`` node in tool mode offers, derived where ``data`` leaves it out.

    - name: ``tool_name``; else the subgraph's ``metadata.id``, else ``ref``,
      when it is a valid tool name; else ``run_flow``.
    - description: ``tool_description``; else ``metadata.description``, else
      ``metadata.title``; else the generic description.
    - parameters: ``tool_parameters``; else, when the subgraph declares named
      inputs, an object schema with one property per named input that is not
      ``wired`` (the names of the inputs the parent graph connects) and whose
      type can be an argument: its type from the port type, its description
      from the input's ``description``, its ``default``; ``required`` from the
      interface. Else none (any object, passed to the chat input).

    Returns only the fields it derived.
    """
    import re
    shape = SubgraphShape(flow)
    derived: dict[str, Any] = {}
    if 'tool_name' not in data:
        for candidate in (shape.metadata.get('id'), data.get('ref')):
            if isinstance(candidate, str) and re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', candidate):
                derived['tool_name'] = candidate
                break
    if 'tool_description' not in data:
        for candidate in (shape.metadata.get('description'), shape.metadata.get('title')):
            if isinstance(candidate, str) and candidate.strip():
                derived['tool_description'] = candidate
                break
    if 'tool_parameters' not in data and shape.inputs:
        properties, required = {}, []
        for entry in shape.inputs:
            name, port_type = entry['name'], entry.get('port') or PortType.ANY
            if name in wired or port_type in NOT_ARGUMENT_TYPES:
                continue
            schema = dict(ARGUMENT_SCHEMAS.get(port_type, {}))
            if entry.get('description'):
                schema['description'] = entry['description']
            if 'default' in entry:
                schema['default'] = entry['default']
            properties[name] = schema
            if entry['required']:
                required.append(name)
        parameters = {'type': 'object', 'properties': properties, 'additionalProperties': False}
        if required:
            parameters['required'] = required
        derived['tool_parameters'] = parameters
    return derived


def named_inputs(flow: Mapping) -> dict[str, str]:
    """``{input name: user_input node id}`` of a (lowered or version 2) subgraph."""
    found = {}
    for node in flow.get('nodes', []) if isinstance(flow, Mapping) else ():
        data = node_data(node) if isinstance(node, Mapping) else {}
        if node.get('type') == 'user_input' and isinstance(data.get('input'), str):
            found[data['input']] = node.get('id')
    return found


def collected_inputs(flow: Mapping) -> frozenset:
    """Names of the named inputs whose port type takes every connected edge (``TOOL``)."""
    found = set()
    for node in flow.get('nodes', []) if isinstance(flow, Mapping) else ():
        data = node_data(node) if isinstance(node, Mapping) else {}
        if node.get('type') == 'user_input' and isinstance(data.get('input'), str) \
                and data.get('port') in COLLECTED_TYPES:
            found.add(data['input'])
    return frozenset(found)


def named_outputs(flow: Mapping) -> dict[str, str]:
    """``{output name: end node id}`` of a (lowered or version 2) subgraph."""
    found = {}
    for node in flow.get('nodes', []) if isinstance(flow, Mapping) else ():
        data = node_data(node) if isinstance(node, Mapping) else {}
        if node.get('type') == 'end' and isinstance(data.get('output'), str):
            found[data['output']] = node.get('id')
    return found
