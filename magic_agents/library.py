"""The standard library of custom nodes (``library/nodes``), by reference.

``standard_library()`` is a ``DirectoryGraphResolver`` over the library's
graphs, keyed by ``metadata.id``: ``build(..., graphs=standard_library())``
runs ``{"type": "inner", "data": {"ref": "serp_search"}}`` without the caller
supplying the graph. ``LIBRARY_NODES`` is the directory: ``library/nodes``
next to the package in a source tree (a checkout, an editable install), else
where an installed wheel puts it, ``share/magic_agents/library/nodes`` under
the install's data directory (``setup.cfg``, ``options.data_files``).
"""
from __future__ import annotations

import sysconfig
from functools import cache
from pathlib import Path

from magic_agents.spec import DirectoryGraphResolver

_SOURCE_TREE = Path(__file__).resolve().parent.parent / 'library' / 'nodes'
LIBRARY_NODES = (_SOURCE_TREE if _SOURCE_TREE.is_dir()
                 else Path(sysconfig.get_path('data')) / 'share' / 'magic_agents' / 'library' / 'nodes')


@cache
def standard_library() -> DirectoryGraphResolver:
    """The library's graphs, read once per process. Raises ``FileNotFoundError``
    when the install has no library directory."""
    if not LIBRARY_NODES.is_dir():
        raise FileNotFoundError(f'the magic-agents standard library is not installed at {LIBRARY_NODES}')
    return DirectoryGraphResolver(LIBRARY_NODES)
