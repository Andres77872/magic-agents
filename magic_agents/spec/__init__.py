"""Graph JSON version 2: the authored format build() works on.

- ``validate_spec`` / ``require_valid_spec``: blocking validation (all errors together).
- ``migrate_v1_to_v2``: pure version 1 -> version 2 conversion. build() applies
  it to a spec without ``schema_version`` (the temporary bridge: one call site,
  ``magic_agents.agt_flow._as_v2``).
- ``graph_interface``: a graph's named inputs, outputs and model roles.
- ``ClientBinding``: what ``build(..., clients={role: binding})`` takes per role.
- ``DirectoryGraphResolver`` / ``MappingGraphResolver`` / ``prefetch_graphs``:
  what ``build(..., graphs=...)`` takes to load the saved graphs ``inner``
  nodes reference (``data.ref``); see ``magic_agents.spec.refs``.

See docs/wiki/GRAPH_FORMAT_V2.md.
"""
from magic_agents.spec.bindings import ClientBinding
from magic_agents.spec.errors import GraphValidationError
from magic_agents.spec.format import SCHEMA_VERSION, is_v2
from magic_agents.spec.interface import graph_interface
from magic_agents.spec.lower import lower_spec
from magic_agents.spec.migrate import migrate_v1_to_v2
from magic_agents.spec.refs import DirectoryGraphResolver, MappingGraphResolver, prefetch_graphs
from magic_agents.spec.validate import require_valid_spec, validate_spec

__all__ = [
    'SCHEMA_VERSION', 'ClientBinding', 'DirectoryGraphResolver', 'GraphValidationError', 'MappingGraphResolver',
    'graph_interface', 'is_v2', 'lower_spec', 'migrate_v1_to_v2', 'prefetch_graphs', 'require_valid_spec',
    'validate_spec',
]
