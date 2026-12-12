"""Port types, port declarations and the compatibility rule between port types.

A port type is a string, as in ComfyUI: the built-in ones are listed in
``PORT_TYPES``; a custom node may declare its own string, which then connects
only to the same string and to ``ANY``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Optional


class PortType:
    """The built-in port types."""

    TEXT = 'TEXT'
    JSON = 'JSON'
    MESSAGES = 'MESSAGES'
    MODEL = 'MODEL'
    TOOL = 'TOOL'
    SKILL = 'SKILL'
    SCHEMA = 'SCHEMA'
    CONTEXT = 'CONTEXT'
    IMAGE = 'IMAGE'
    AUDIO = 'AUDIO'
    FILE = 'FILE'
    ANY = 'ANY'


PORT_TYPES: Mapping[str, str] = MappingProxyType({
    PortType.TEXT: 'A string. A streaming output carries completion chunks whose text makes up the string.',
    PortType.JSON: 'A structured value: object, array, number, boolean, string or null.',
    PortType.MESSAGES: 'A chat history: a ModelChat, or a list of role/content message objects.',
    PortType.MODEL: 'A configured model client, ready to call.',
    PortType.TOOL: 'A tool for an llm node: executable, schema-only (run by the caller) or an MCP tool bundle.',
    PortType.SKILL: 'A catalog of embedded skills for an llm node.',
    PortType.SCHEMA: "A JSON Schema object. The llm's schema input takes one (structured output).",
    PortType.CONTEXT: ('Retrieved fragments for a prompt. No built-in port uses it yet: codex and memory '
                       'emit the user message with the fragments prepended, which is TEXT.'),
    PortType.IMAGE: 'Image references: URLs, data URIs or image descriptors.',
    PortType.AUDIO: 'Audio content. No built-in port uses it yet.',
    PortType.FILE: 'File descriptors.',
    PortType.ANY: 'No restriction: the port carries, or accepts, any value.',
})

# Connections between different types that today's nodes accept. Each entry is
# (source, target) -> (coercion, why).
COERCIONS: Mapping[tuple[str, str], tuple[str, str]] = MappingProxyType({
    (PortType.TEXT, PortType.JSON): (
        'parse',
        'Inputs that take a structured value parse a JSON string or keep the string as the value: '
        'loop.handle_list, parser and conditional inputs, send_message.handle_send_extra, the fetch body '
        'inputs and the llm and python_exec setting inputs.',
    ),
    (PortType.JSON, PortType.TEXT): (
        'stringify',
        'Text inputs turn a structured value into text: llm takes "value" or "content" from an object '
        '(a conditional route) and JSON-encodes the rest; codex, memory, client and fetch inputs use str().',
    ),
    (PortType.SCHEMA, PortType.JSON): ('subtype', 'A JSON Schema is a JSON value.'),
    (PortType.CONTEXT, PortType.TEXT): ('subtype', 'Retrieved fragments are prompt text.'),
})

CARDINALITIES = ('one', 'many')
MERGE_POLICIES = ('first-wins', 'collect', 'merge')

# A port's name in graph JSON version 2: lower snake_case, no ``handle`` prefix.
PORT_NAME_PATTERN = re.compile(r'^[a-z][a-z0-9_]*$')


def default_port_name(handle: str, rename: tuple = ()) -> str:
    """The short name of a port declared without ``name``.

    The first ``data.handles`` key it reads, without an ``output_``/``input_``
    prefix (``output_content`` -> ``content``); else the handle without its
    ``handle`` prefix, in snake_case (``handle-client-model`` -> ``client_model``).
    """
    for key in rename:
        if not isinstance(key, str):
            continue
        for prefix in ('output_', 'input_'):
            if key.startswith(prefix) and len(key) > len(prefix):
                key = key[len(prefix):]
        if PORT_NAME_PATTERN.match(key):
            return key
    name = re.sub(r'^handle(?=[-_])', '', handle)
    name = re.sub(r'[^A-Za-z0-9]+', '_', name).strip('_').lower()
    return name if PORT_NAME_PATTERN.match(name) else 'port'


@dataclass(frozen=True)
class Compatibility:
    """Whether a source port type may feed a target port type, and how."""

    compatible: bool
    coercion: Optional[str] = None  # None for the same type or ANY; else a COERCIONS name

    def __bool__(self) -> bool:
        return self.compatible


def port_compatibility(source: str, target: str) -> Compatibility:
    """Compare the type of an output (``source``) with the type of an input (``target``).

    Equal types and ``ANY`` on either side are compatible. Different types are
    compatible only through an entry of ``COERCIONS``.
    """
    if source == target or PortType.ANY in (source, target):
        return Compatibility(True)
    rule = COERCIONS.get((source, target))
    if rule is not None:
        return Compatibility(True, rule[0])
    return Compatibility(False)


def _first_present(handles: Mapping[str, Any], keys: tuple[str, ...], default: Any, strings_only: bool) -> Any:
    """``handles.get(k1, handles.get(k2, default))``, as the node constructors read renames."""
    for key in keys:
        if key in handles:
            value = handles[key]
            if not strings_only or isinstance(value, str):
                return value
    return default


@dataclass(frozen=True)
class Port:
    """One input or output of a node type.

    ``name`` is the port's name in graph JSON version 2: the one name edges use.
    ``handle`` is the name the node uses internally (and graph JSON version 1
    used on edges); build() translates ``name`` to ``handle``. A version 1
    graph could rename the handle with ``data.handles``; ``rename`` lists the
    keys the node reads, in order, and the version 1 migrator reads them.
    """

    handle: str
    port: str
    description: str = ''
    required: bool = False
    # Fan-in of an input: 'one', 'many' or None (not declared; fan-in checks
    # report several edges into it as ambiguous).
    cardinality: Optional[str] = None
    # How a 'many' input combines its edges (default first-wins). Descriptive.
    merge_policy: Optional[str] = None
    # Output whose chunks go to the run's stream instead of over edges.
    stream: bool = False
    rename: tuple[str, ...] = ()
    # Input that overrides config field ``setting`` at run time (an execution
    # setting, not data): lifecycle child calls cannot target it.
    setting: Optional[str] = None
    # Output name an author may use for another output (``alias_of``); build()
    # reroutes such an edge to the real one.
    alias_of: Optional[str] = None
    # Name in graph JSON version 2 (lower snake_case, unique per node, direction
    # and mode). Omitted: derived with default_port_name().
    name: Optional[str] = None
    # False: the declaration exists only for version 1 graphs (an alias output,
    # or a default member of a family whose names the graph chooses). It is
    # not a version 2 port and the catalog does not list it.
    v2: bool = True
    # Config field whose value is this port's type (a named graph input
    # declares its type in data); ``port`` is the type when the field is unset.
    type_field: Optional[str] = None
    # An input that never makes the node run on its own: when the route of
    # every other input was not taken (they were all bypassed), the node is
    # bypassed whether or not this one delivered.
    context: bool = False

    def __post_init__(self):
        if not isinstance(self.handle, str) or not self.handle:
            raise ValueError('Port handle must be a non-empty string')
        if self.name is None:
            object.__setattr__(self, 'name', default_port_name(self.handle, tuple(self.rename)))
        if not isinstance(self.name, str) or not PORT_NAME_PATTERN.match(self.name):
            raise ValueError(f"Port '{self.handle}': name {self.name!r} must be lower snake_case")
        if not isinstance(self.port, str) or not self.port:
            raise ValueError(f"Port '{self.handle}' needs a port type")
        if self.cardinality not in (None, *CARDINALITIES):
            raise ValueError(f"Port '{self.handle}': cardinality must be one of {CARDINALITIES} or None")
        if self.merge_policy is not None and (self.cardinality != 'many' or self.merge_policy not in MERGE_POLICIES):
            raise ValueError(f"Port '{self.handle}': merge_policy {MERGE_POLICIES} applies to cardinality 'many'")
        object.__setattr__(self, 'rename', tuple(self.rename))

    @property
    def multiple(self) -> bool:
        return self.cardinality == 'many'

    def resolve(self, handles: Optional[Mapping[str, Any]] = None, *, strings_only: bool = False) -> Any:
        """The handle this port uses for a node with these ``data.handles``."""
        if not isinstance(handles, Mapping):
            return self.handle
        return _first_present(handles, self.rename, self.handle, strings_only)

    def type_for(self, data: Optional[Mapping[str, Any]] = None) -> str:
        """The port type for a node with this config (``type_field`` may set it)."""
        if self.type_field and isinstance(data, Mapping):
            value = data.get(self.type_field)
            if isinstance(value, str) and value:
                return value
        return self.port

    def to_json(self) -> dict:
        """The port as the catalog lists it: its version 2 name, never the internal handle."""
        data = {'name': self.name, 'port': self.port, 'required': self.required,
                'multiple': self.multiple, 'cardinality': self.cardinality}
        if self.merge_policy is not None or self.multiple:
            data['merge_policy'] = self.merge_policy or 'first-wins'
        if self.stream:
            data['stream'] = True
        if self.setting is not None:
            data['setting'] = self.setting
        if self.type_field is not None:
            data['type_field'] = self.type_field
        if self.context:
            data['context'] = True
        if self.description:
            data['description'] = self.description
        return data


@dataclass(frozen=True)
class PortFamily:
    """Ports whose names are chosen per graph: llm tool slots, parser template
    variables, conditional routes.

    A member name starts with ``prefix`` (renamable with ``data.handles[rename_prefix]``);
    with ``open`` any other name is accepted too, and with no prefix every
    name is. ``names_from`` lists config fields that declare the names.
    """

    name: str
    port: str
    description: str = ''
    prefix: Optional[str] = None
    rename_prefix: Optional[str] = None
    # Prefix of the names build() assigns to edges without a targetHandle.
    generated_prefix: Optional[str] = None
    open: bool = False
    names_from: tuple[str, ...] = ()
    # Declared port whose fan-in rules the members share.
    shares: Optional[str] = None
    # True: how build() implements a version 2 port internally (the llm tool
    # slots behind its ``tools`` input), not names a graph chooses. Version 2
    # graphs cannot name its members and the catalog does not list it.
    internal: bool = False
    # Where the members come from when the node's config derives them (an
    # ``inner`` node's subgraph interface): the definition's ``derive_ports``
    # lists them as ports of the node, with their own names, types and
    # ``required``. None: the graph chooses the names.
    derived_from: Optional[str] = None

    def __post_init__(self):
        if not self.name or not isinstance(self.port, str) or not self.port:
            raise ValueError('PortFamily needs a name and a port type')
        object.__setattr__(self, 'names_from', tuple(self.names_from))

    @property
    def any_name(self) -> bool:
        """Every handle name belongs to the family (unless config declares the names)."""
        return self.open or self.prefix is None

    def resolve_prefix(self, handles: Optional[Mapping[str, Any]] = None) -> Any:
        if self.prefix is None or not self.rename_prefix or not isinstance(handles, Mapping):
            return self.prefix
        return handles.get(self.rename_prefix, self.prefix)

    def declared_names(self, data: Optional[Mapping[str, Any]]) -> Optional[list]:
        """Names listed by the node's config, or None when it lists none."""
        if not self.names_from or not isinstance(data, Mapping):
            return None
        names: list = []
        for field_name in self.names_from:
            value = data.get(field_name)
            if isinstance(value, str):
                names.append(value)
            elif isinstance(value, (list, tuple)):
                names.extend(item for item in value if isinstance(item, str))
        return names or None

    def matches(self, handle: Any, data: Optional[Mapping[str, Any]] = None) -> bool:
        if not isinstance(handle, str) or not handle:
            return False
        declared = self.declared_names(data)
        if declared is not None:
            return handle in declared
        prefix = self.resolve_prefix((data or {}).get('handles') if isinstance(data, Mapping) else None)
        if isinstance(prefix, str) and prefix and handle.startswith(prefix):
            return True
        return self.any_name

    def to_json(self) -> dict:
        """The family as the catalog lists it: the graph chooses its member names."""
        data = {'name': self.name, 'port': self.port, 'open': self.any_name and self.derived_from is None}
        if self.derived_from is not None:
            data['derived_from'] = self.derived_from
        if self.names_from:
            data['names_from'] = list(self.names_from)
        if self.description:
            data['description'] = self.description
        return data
