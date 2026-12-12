"""The node catalog as plain JSON data: what an HTTP API serves and the editor renders."""
from __future__ import annotations

import hashlib
import json

from magic_agents.registry.definition import CATEGORIES, ERROR_PORT, registry
from magic_agents.registry.ports import COERCIONS, PORT_TYPES

# Version of the catalog document's shape. Bump it when a field changes meaning
# or disappears; ``catalog_hash`` changes with the content. 2: ports are listed
# by their graph JSON version 2 name (no internal handle or version 1 renames)
# and config schemas list only the version 2 fields. 3: every input port
# declares ``cardinality``: ``one`` is one value per run (several edges only
# from exclusive routes: different routes of one conditional, or a node's
# outputs and its error output), ``many`` takes every edge.
CATALOG_VERSION = 3


def catalog() -> dict:
    """Every registered node type with its ports, modes and config JSON Schema.

    Nodes come in category order, then by type; ports keep their declared order.
    """
    body = {
        'port_types': [{'name': name, 'description': text} for name, text in PORT_TYPES.items()],
        'coercions': [{'source': source, 'target': target, 'coercion': coercion, 'description': text}
                      for (source, target), (coercion, text) in COERCIONS.items()],
        'categories': [{'slug': slug, 'title': title} for slug, title in CATEGORIES.items()],
        'nodes': [definition.to_json() for definition in registry.definitions()],
        'policy': _policy(),
    }
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return {'catalog_version': CATALOG_VERSION, 'catalog_hash': digest, **body}


def _policy() -> dict:
    """``data.policy``: its schema, its retry classes and the port ``on_error: "route"`` adds."""
    from magic_agents.models.factory.Nodes.NodePolicy import RETRY_CLASSES, NodePolicy
    return {
        'description': ('Timeout, retry and failure handling, the same for every node type whose takes_policy is '
                        'true (a config that provides a tool is refused).'),
        'schema': NodePolicy.model_json_schema(),
        'retry_classes': list(RETRY_CLASSES),
        'error_port': ERROR_PORT.to_json(),
    }


def catalog_json(*, indent: int | None = 2) -> str:
    return json.dumps(catalog(), indent=indent, ensure_ascii=False)
