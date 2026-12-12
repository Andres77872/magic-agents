"""Port-type check of the edges of an authored graph (raw node and edge dicts).

It needs no node instances, so it runs on graphs that cannot be built here
(for example ones with symbolic clients) and on every nested ``inner`` flow
the caller passes in. build() adds its result to the contract report as
warnings; it never blocks a graph.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Union

from magic_agents.registry.definition import get_definition
from magic_agents.registry.ports import Compatibility, Port, PortFamily, port_compatibility

PORT_TYPE_MISMATCH = 'PORT_TYPE_MISMATCH'


@dataclass(frozen=True)
class ResolvedPort:
    """The declared port (or family) an edge end lands on."""

    node_id: Any
    node_type: Any
    handle: Any
    declaration: Union[Port, PortFamily]

    @property
    def port(self) -> str:
        return self.declaration.port


@dataclass(frozen=True)
class EdgePortTypes:
    edge: Mapping[str, Any]
    source: Optional[ResolvedPort]
    target: Optional[ResolvedPort]
    compatibility: Optional[Compatibility]  # None when either end is unresolved


def _data(node: Mapping) -> Mapping:
    data = node.get('data')
    return data if isinstance(data, Mapping) else {}


def resolve_port(node: Mapping, handle: Any, direction: str) -> Optional[ResolvedPort]:
    """The declared input/output port of ``node`` that ``handle`` names, or None.

    A handle renamed by ``data.handles`` is matched first, then default names,
    then the node's port families (llm tool slots, parser variables,
    conditional routes, python_exec handler keys).
    """
    definition = get_definition(node.get('type'))
    if definition is None or not isinstance(handle, str) or not handle:
        return None
    data = _data(node)
    view = definition.ports_for(data)
    ports, families = ((view.inputs, view.input_families) if direction == 'input'
                       else (view.outputs, view.output_families))
    renames = data.get('handles')
    for port in ports:
        if port.resolve(renames) == handle:
            return ResolvedPort(node.get('id'), node.get('type'), handle, port)
    for port in ports:
        if port.handle == handle:
            return ResolvedPort(node.get('id'), node.get('type'), handle, port)
    for family in families:
        if family.matches(handle, data):
            return ResolvedPort(node.get('id'), node.get('type'), handle, family)
    return None


def edge_port_types(nodes: Iterable[Mapping], edges: Iterable[Mapping]) -> list[EdgePortTypes]:
    """Resolve both ends of every edge and compare their port types."""
    by_id = {node.get('id'): node for node in nodes if isinstance(node, Mapping)}
    results = []
    for edge in edges:
        if not isinstance(edge, Mapping):
            continue
        source_node, target_node = by_id.get(edge.get('source')), by_id.get(edge.get('target'))
        source = resolve_port(source_node, edge.get('sourceHandle'), 'output') if source_node else None
        target = resolve_port(target_node, edge.get('targetHandle'), 'input') if target_node else None
        compatibility = port_compatibility(source.port, target.port) if source and target else None
        results.append(EdgePortTypes(edge, source, target, compatibility))
    return results


def port_type_diagnostics(nodes: Iterable[Mapping], edges: Iterable[Mapping]) -> list[dict]:
    """A warning for every edge whose source port type the target port does not accept."""
    diagnostics = []
    for result in edge_port_types(nodes, edges):
        if result.compatibility is None or result.compatibility.compatible:
            continue
        edge, source, target = result.edge, result.source, result.target
        edge_id = edge.get('id', 'unknown')
        diagnostics.append({
            'type': 'PortTypeMismatch',
            'severity': 'warning',
            'code': PORT_TYPE_MISMATCH,
            'edge_id': edge_id,
            'source': edge.get('source'),
            'target': edge.get('target'),
            'sourceHandle': edge.get('sourceHandle'),
            'targetHandle': edge.get('targetHandle'),
            'source_port_type': source.port,
            'target_port_type': target.port,
            'error_message': (
                f"Edge '{edge_id}' connects {source.node_type} '{edge.get('source')}' output "
                f"'{edge.get('sourceHandle')}' ({source.port}) to {target.node_type} '{edge.get('target')}' "
                f"input '{edge.get('targetHandle')}' ({target.port}); a {target.port} input does not "
                f"accept {source.port}."
            ),
        })
    return diagnostics
