"""Node definitions and the registry that holds one per node type."""
from __future__ import annotations

import importlib
import logging
import threading
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional, Union

from magic_agents.registry.conditions import Condition
from magic_agents.registry.ports import Port, PortFamily, PortType

# The output a node with policy ``on_error: "route"`` gets (NodePolicy.py): its typed error.
ERROR_PORT = Port('error', PortType.JSON, 'The typed error ({code, message, retryable, details}) when the node '
                  'fails. Present when the policy routes errors (on_error "route").', name='error')


def routes_errors(data: Any) -> bool:
    """Whether a node config sets ``policy.on_error`` to ``route``."""
    policy = data.get('policy') if isinstance(data, Mapping) else getattr(data, 'policy', None)
    if isinstance(policy, Mapping):
        return policy.get('on_error') == 'route'
    return getattr(policy, 'on_error', None) == 'route'

logger = logging.getLogger(__name__)

# Groups of the primitive catalog (docs/111226_refactor/08_primitivas_objetivo.md), in catalog order.
CATEGORIES: Mapping[str, str] = {
    'input_output': 'Input and output',
    'values': 'Values',
    'model': 'Model',
    'control': 'Control',
    'capabilities': 'Capabilities',
    'context': 'Context',
    'composition': 'Composition',
}

# How a lifecycle Hook child call may target the node: 'data' (its data
# inputs), 'resource' (never: it provides a resource) or 'orchestration'
# (never directly: it drives other nodes).
CHILD_CALL_POLICIES = ('data', 'resource', 'orchestration')

# Config-model fields no graph JSON version 2 may set on any node type: the
# editor position (it belongs in the node's ``ui``) and version 1 handle
# renames (a version 2 port has one name).
V1_ONLY_FIELDS = frozenset({'position', 'handles'})


@dataclass(frozen=True)
class BuildContext:
    """What build() passes to a node factory besides the node's own data."""

    node_id: str
    load_chat: Optional[Callable] = None
    deps: Mapping[str, Any] = field(default_factory=dict)

    def node_deps(self) -> dict:
        """Constructor dependencies injected for this node (``build(..., deps=...)``)."""
        return dict(self.deps.get(self.node_id, {}))


@dataclass(frozen=True)
class NodeMode:
    """A shape the node takes when its config matches ``when``.

    Each port group left as None keeps the base declaration; a tuple replaces it.
    """

    name: str
    when: Condition
    description: str = ''
    inputs: Optional[tuple[Port, ...]] = None
    outputs: Optional[tuple[Port, ...]] = None
    input_families: Optional[tuple[PortFamily, ...]] = None
    output_families: Optional[tuple[PortFamily, ...]] = None

    def to_json(self) -> dict:
        data: dict[str, Any] = {'name': self.name, 'when': self.when.to_json()}
        if self.description:
            data['description'] = self.description
        for key in ('inputs', 'outputs', 'input_families', 'output_families'):
            value = getattr(self, key)
            if value is not None:
                data[key] = [item.to_json() for item in value if _is_v2(item)]
        return data


def _is_v2(item) -> bool:
    """Whether a port or family is part of graph JSON version 2."""
    return item.v2 if isinstance(item, Port) else not item.internal


@dataclass(frozen=True)
class PortView:
    """The ports of one node, after its mode is applied."""

    mode: Optional[str]
    inputs: tuple[Port, ...]
    outputs: tuple[Port, ...]
    input_families: tuple[PortFamily, ...]
    output_families: tuple[PortFamily, ...]


def _unique(ports, kind: str, node_type: str):
    seen = set()
    for item in ports:
        key = item.handle if isinstance(item, Port) else item.name
        if key in seen:
            raise ValueError(f"Node type '{node_type}' declares {kind} '{key}' twice")
        seen.add(key)


def _unique_v2_names(view: 'PortView', node_type: str) -> None:
    """Version 2 port names are unique per direction in every shape of the node."""
    for kind, ports in (('input', view.inputs), ('output', view.outputs)):
        names = [port.name for port in ports if port.v2]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            mode = f" (mode '{view.mode}')" if view.mode else ''
            raise ValueError(f"Node type '{node_type}'{mode} names two {kind} ports {duplicates}")


@dataclass(frozen=True)
class NodeDefinition:
    """Everything the runtime, the editor and graph validation know about a node type."""

    type: str
    title: str
    category: str
    # Runtime class, or 'package.module:Class' imported the first time a node is built.
    node_class: Union[type, str]
    config_model: Optional[type] = None  # pydantic model of ``data``; None: data is not read
    description: str = ''
    inputs: tuple[Port, ...] = ()
    outputs: tuple[Port, ...] = ()
    input_families: tuple[PortFamily, ...] = ()
    output_families: tuple[PortFamily, ...] = ()
    modes: tuple[NodeMode, ...] = ()
    # factory(data, extra, context) -> node, for a constructor that does not
    # take ``data=<validated config model>``. ``data`` excludes ``handles``;
    # ``extra`` holds debug, node_id, node_type and handles.
    factory: Optional[Callable[[dict, dict, BuildContext], Any]] = None
    # Attribute name on ModelAgentFlowTypesModel (default: type.upper()).
    constant: Optional[str] = None
    hook_target: bool = True  # a lifecycle Hook may target it
    child_call: str = 'data'
    # Graph JSON version 1 field aliases, ``{alias: version 2 field}``. The
    # version 1 migrator collapses them; a version 2 graph may not use them.
    field_aliases: Mapping[str, str] = field(default_factory=dict)
    # Config-model fields a version 2 graph may not set: build() fills them,
    # or they have no effect.
    v1_only_fields: tuple[str, ...] = ()
    # Whether ``extra_data`` (options passed to the model provider) applies.
    extra_data: bool = False
    # derive_ports(data, view) -> view: the ports of a node whose ports depend
    # on its config beyond its modes (``inner``: its subgraph's named inputs
    # and outputs). Its families declare ``derived_from`` for the catalog.
    derive_ports: Optional[Callable[[Mapping, 'PortView'], 'PortView']] = None

    def __post_init__(self):
        if not isinstance(self.type, str) or not self.type:
            raise ValueError('NodeDefinition.type must be a non-empty string')
        if not isinstance(self.category, str) or not self.category:
            raise ValueError(f"Node type '{self.type}' needs a category")
        if self.child_call not in CHILD_CALL_POLICIES:
            raise ValueError(f"Node type '{self.type}': child_call must be one of {CHILD_CALL_POLICIES}")
        if not self.constant_name.isidentifier():
            raise ValueError(f"Node type '{self.type}': constant '{self.constant_name}' is not an identifier")
        for key in ('inputs', 'outputs', 'input_families', 'output_families', 'modes', 'v1_only_fields'):
            object.__setattr__(self, key, tuple(getattr(self, key)))
        object.__setattr__(self, 'field_aliases', MappingProxyType(dict(self.field_aliases)))
        for groups in [(self.inputs, self.outputs, self.input_families, self.output_families)] + [
                (m.inputs or (), m.outputs or (), m.input_families or (), m.output_families or ()) for m in self.modes]:
            for kind, group in zip(('input', 'output', 'input family', 'output family'), groups):
                _unique(group, kind, self.type)
        for mode in (None, *self.modes):
            _unique_v2_names(self._view(mode), self.type)

    @property
    def constant_name(self) -> str:
        return self.constant or self.type.upper()

    # ── ports ────────────────────────────────────────────────────────────
    def mode_for(self, data: Any) -> Optional[NodeMode]:
        """The first mode whose condition matches ``data``, or None for the base shape."""
        return next((mode for mode in self.modes if mode.when.matches(data)), None)

    def ports_for(self, data: Any = None) -> PortView:
        view = self._view(self.mode_for(data))
        if self.derive_ports is not None and isinstance(data, Mapping):
            view = self.derive_ports(data, view)
        if routes_errors(data) and all(port.name != ERROR_PORT.name for port in view.outputs):
            view = PortView(view.mode, view.inputs, (*view.outputs, ERROR_PORT), view.input_families,
                            view.output_families)
        return view

    @property
    def takes_policy(self) -> bool:
        """Whether some config of this type can take ``data.policy`` (see policy_refusal)."""
        if self.config_model is None or not self.hook_target or self.child_call != 'data':
            return False
        shapes = [self._view(mode) for mode in (None, *self.modes)]
        return any(not any(port.port == PortType.TOOL and port.alias_of is None for port in view.outputs)
                   for view in shapes)

    def policy_refusal(self, data: Any = None) -> Optional[str]:
        """Why a node of this type and config cannot take ``data.policy``, or None when it can."""
        if not self.hook_target or self.child_call != 'data':
            return {'resource': 'it provides a resource to other nodes, it does not run an operation',
                    'orchestration': 'it runs other nodes; give the policy to the nodes it runs'}.get(
                self.child_call, 'its failures are handled by its own settings')
        if self.tool_output(data) is not None:
            return 'it provides a tool: its work runs when an llm calls the tool, and a failure goes back to the model'
        return None

    def _view(self, mode: Optional[NodeMode]) -> PortView:
        def pick(key):
            value = getattr(mode, key) if mode is not None else None
            return getattr(self, key) if value is None else value

        return PortView(mode.name if mode else None, pick('inputs'), pick('outputs'),
                        pick('input_families'), pick('output_families'))

    # ── graph JSON version 2 ─────────────────────────────────────────────
    def v2_ports(self, data: Any = None) -> PortView:
        """The version 2 ports of a node with this config: version 1 aliases and
        internal families left out."""
        view = self.ports_for(data)
        return PortView(view.mode,
                        tuple(port for port in view.inputs if port.v2),
                        tuple(port for port in view.outputs if port.v2),
                        tuple(family for family in view.input_families if not family.internal),
                        tuple(family for family in view.output_families if not family.internal))

    def v2_port(self, name: Any, direction: str, data: Any = None) -> Optional[Union[Port, PortFamily]]:
        """The version 2 port (or family) an edge end named ``name`` lands on, or None.

        A declared port's name wins (derived ports included); otherwise a
        family whose names the graph chooses (parser variables, conditional
        context and routes, python_exec handler keys) takes the name as is.
        """
        if not isinstance(name, str) or not name:
            return None
        view = self.v2_ports(data)
        ports, families = ((view.inputs, view.input_families) if direction == 'input'
                           else (view.outputs, view.output_families))
        for port in ports:
            if port.name == name:
                return port
        for family in families:
            if family.derived_from is None and family.matches(name, data):
                return family
        return None

    def v2_fields(self) -> frozenset:
        """The config fields a version 2 graph may set in ``data``."""
        if self.config_model is None:
            return frozenset()
        excluded = set(V1_ONLY_FIELDS) | set(self.field_aliases) | set(self.v1_only_fields)
        if not self.extra_data:
            excluded.add('extra_data')
        # A field with an alias is written in data by its alias (``interrupt``'s ``schema``).
        return frozenset(field.alias or name for name, field in self.config_model.model_fields.items()
                         if name not in excluded)

    def v2_config_schema(self) -> Optional[dict]:
        """The config model's JSON Schema restricted to the version 2 fields."""
        if self.config_model is None:
            return None
        schema = self.config_model.model_json_schema()
        allowed = self.v2_fields()
        properties = schema.get('properties')
        if isinstance(properties, dict):
            schema['properties'] = {key: value for key, value in properties.items() if key in allowed}
        if isinstance(schema.get('required'), list):
            schema['required'] = [key for key in schema['required'] if key in allowed]
        schema['additionalProperties'] = False
        return schema

    def _union(self, key: str) -> tuple:
        merged: dict = {}
        for group in [getattr(self, key)] + [getattr(mode, key) or () for mode in self.modes]:
            for item in group:
                merged.setdefault(item.handle if isinstance(item, Port) else item.name, item)
        return tuple(merged.values())

    def all_inputs(self) -> tuple[Port, ...]:
        """Inputs declared by the base shape or any mode (first declaration wins)."""
        return self._union('inputs')

    def all_outputs(self) -> tuple[Port, ...]:
        return self._union('outputs')

    def all_input_families(self) -> tuple[PortFamily, ...]:
        return self._union('input_families')

    def all_output_families(self) -> tuple[PortFamily, ...]:
        return self._union('output_families')

    def tool_output(self, data: Any = None) -> Optional[Port]:
        """The output a tool provider emits its tool on in this config, or None."""
        view = self.ports_for(data)
        return next((port for port in view.outputs if port.port == PortType.TOOL and port.alias_of is None), None)

    # ── construction ─────────────────────────────────────────────────────
    def resolve_node_class(self) -> type:
        if isinstance(self.node_class, str):
            module_name, _, attribute = self.node_class.partition(':')
            return getattr(importlib.import_module(module_name), attribute)
        return self.node_class

    def create(self, node: dict, *, load_chat: Optional[Callable] = None, debug: bool = False,
               deps: Optional[Mapping[str, Any]] = None) -> Any:
        """Validate ``node['data']`` with the config model and construct the runtime node."""
        extra = {'debug': debug, 'node_id': node['id'], 'node_type': node['type']}
        # Keep authored handle aliases intact for fresh invocation factories.
        node_data = dict(node.get('data', {}))
        # JSON may rename handles via data.handles; the node constructor reads them.
        handles = node_data.pop('handles', None)
        if handles:
            extra['handles'] = handles
        logger.debug("Creating node %s of type %s (data keys: %s)", node['id'], self.type, list(node_data))
        if self.factory is not None:
            created = self.factory(node_data, extra, BuildContext(node['id'], load_chat, deps or {}))
        else:
            node_class = self.resolve_node_class()
            if self.config_model is None:
                return node_class(**extra)
            # Strict validation: config models reject unknown fields.
            created = node_class(**extra, data=self.config_model(**node_data))
        if node_data.get('policy') is not None:
            from magic_agents.models.factory.Nodes.NodePolicy import NodePolicy
            created.policy = NodePolicy.model_validate(node_data['policy'])
        context = frozenset(port.resolve(handles, strings_only=True)
                            for port in self.ports_for(node_data).inputs if port.context)
        if context:
            created.CONTEXT_INPUTS = context
        return created

    # ── export ───────────────────────────────────────────────────────────
    def config_schema(self) -> Optional[dict]:
        return self.config_model.model_json_schema() if self.config_model is not None else None

    def to_json(self) -> dict:
        """The definition as the catalog lists it, in graph JSON version 2 terms."""
        return {
            'type': self.type,
            'title': self.title,
            'category': self.category,
            'description': self.description,
            'inputs': [port.to_json() for port in self.inputs if port.v2],
            'outputs': [port.to_json() for port in self.outputs if port.v2],
            'input_families': [family.to_json() for family in self.input_families if not family.internal],
            'output_families': [family.to_json() for family in self.output_families if not family.internal],
            'modes': [mode.to_json() for mode in self.modes],
            'config_schema': self.v2_config_schema(),
            'hook_target': self.hook_target,
            'child_call': self.child_call,
            'takes_policy': self.takes_policy,
        }


class NodeRegistry:
    """One NodeDefinition per node type.

    The built-in definitions are declared next to their node classes and
    register when ``magic_agents.node_system`` is imported; every query loads
    them first.
    """

    def __init__(self, builtins_module: Optional[str] = 'magic_agents.node_system'):
        self._definitions: dict[str, NodeDefinition] = {}
        self._lock = threading.RLock()
        self._builtins_module = builtins_module
        self._builtins_loaded = builtins_module is None
        self._revision = 0

    def _ensure_builtins(self) -> None:
        if self._builtins_loaded:
            return
        module = importlib.import_module(self._builtins_module)
        if not getattr(module, 'BUILTIN_NODES_REGISTERED', False):
            # Queried while the node modules are still importing: the set is partial.
            raise RuntimeError('The node registry was queried while magic_agents.node_system was importing')
        self._builtins_loaded = True

    def register(self, definition: NodeDefinition, *, replace: bool = False) -> NodeDefinition:
        if not isinstance(definition, NodeDefinition):
            raise TypeError('register() takes a NodeDefinition')
        with self._lock:
            existing = self._definitions.get(definition.type)
            if existing is not None and not replace:
                raise ValueError(f"Node type '{definition.type}' is already registered")
            for other in self._definitions.values():
                if other.type != definition.type and other.constant_name == definition.constant_name:
                    raise ValueError(f"Constant '{definition.constant_name}' already names node type '{other.type}'")
            self._definitions[definition.type] = definition
            self._revision += 1
        return definition

    def unregister(self, node_type: str) -> NodeDefinition:
        with self._lock:
            definition = self._definitions.pop(node_type)
            self._revision += 1
        return definition

    def get(self, node_type: Any) -> Optional[NodeDefinition]:
        self._ensure_builtins()
        return self._definitions.get(node_type) if isinstance(node_type, str) else None

    def require(self, node_type: Any) -> NodeDefinition:
        definition = self.get(node_type)
        if definition is None:
            raise KeyError(node_type)
        return definition

    def definitions(self) -> tuple[NodeDefinition, ...]:
        """Every definition in catalog order: category order, then type."""
        self._ensure_builtins()
        order = {slug: index for index, slug in enumerate(CATEGORIES)}
        return tuple(sorted(self._definitions.values(),
                            key=lambda d: (order.get(d.category, len(order)), d.category, d.type)))

    def types(self) -> tuple[str, ...]:
        return tuple(sorted(definition.type for definition in self.definitions()))

    def constants(self) -> dict[str, str]:
        """``{constant name: node type}`` for ModelAgentFlowTypesModel."""
        return {definition.constant_name: definition.type for definition in self.definitions()}

    @property
    def revision(self) -> int:
        """Changes on every (un)registration; derived tables recompute on change."""
        self._ensure_builtins()
        return self._revision


registry = NodeRegistry()


def register_node(definition: NodeDefinition, *, replace: bool = False) -> NodeDefinition:
    """Add a node type to the registry. build(), validation and the catalog pick it up."""
    return registry.register(definition, replace=replace)


def unregister_node(node_type: str) -> NodeDefinition:
    return registry.unregister(node_type)


def get_definition(node_type: Any) -> Optional[NodeDefinition]:
    return registry.get(node_type)


def node_types() -> tuple[str, ...]:
    return registry.types()
