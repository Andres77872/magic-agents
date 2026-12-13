"""Graph JSON version 2: the authored format build() works on.

- ``validate_spec`` / ``require_valid_spec``: blocking validation (all errors together).
- ``graph_interface``: a graph's named inputs, outputs and model roles.
- ``ClientBinding``: what ``build(..., clients={role: binding})`` takes per role.
- ``DirectoryGraphResolver`` / ``MappingGraphResolver`` / ``prefetch_graphs``:
  what ``build(..., graphs=...)`` takes to load the saved graphs ``inner``
  nodes reference (``data.ref``); see ``magic_agents.spec.refs``.

See docs/wiki/GRAPH_FORMAT_V2.md.
"""
from magic_agents.spec.bindings import ClientBinding
from magic_agents.spec.errors import GraphValidationError
from magic_agents.spec.format import SCHEMA_VERSION, is_v2, require_graph_format
from magic_agents.spec.interface import graph_interface
from magic_agents.spec.lower import lower_spec
from magic_agents.spec.refs import DirectoryGraphResolver, MappingGraphResolver, prefetch_graphs
from magic_agents.spec.validate import require_valid_spec, validate_spec

__all__ = [
    'SCHEMA_VERSION', 'ClientBinding', 'DirectoryGraphResolver', 'GraphValidationError', 'MappingGraphResolver',
    'graph_interface', 'is_v2', 'lower_spec', 'prefetch_graphs', 'require_graph_format',
    'require_valid_spec',
    'validate_spec',
]
