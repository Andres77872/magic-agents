"""Saved graphs referenced by ``inner`` nodes (``data.ref``, optional ``data.revision``).

An ``inner`` node runs either an embedded graph (``data.flow``) or a saved one
(``data.ref``). build() loads referenced graphs with the ``graphs`` argument:
a callable ``graphs(ref, revision) -> graph spec`` (``revision`` is None when
the node gives none). Loading is recursive (a saved graph may reference
others), each ``(ref, revision)`` is loaded once per build, and a reference
cycle is an error naming the cycle.

A loaded graph may be version 1: it is migrated with ``migrate_v1_to_v2`` and
built through the same bridge as a version 1 top-level graph (the errors
version 1 did not block on are tolerated inside it).

build() is synchronous, so ``graphs`` is a synchronous callable. A loader that
is asynchronous (a database) fetches every graph a spec needs first with
``await prefetch_graphs(spec, loader)``, which returns a synchronous resolver.

Error codes:

| Code | Rule |
| --- | --- |
| ``REF_UNRESOLVED`` | A ``ref`` and no ``graphs`` resolver was given. |
| ``REF_NOT_FOUND`` | The resolver found no graph (it returned None or raised ``LookupError``). |
| ``REF_RESOLVE_FAILED`` | The resolver raised another exception, or returned an awaitable. |
| ``REF_INVALID`` | The resolver returned something that is not a graph object. |
| ``REF_CYCLE`` | A saved graph references itself, directly or through others. |
"""
from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Optional, Union

from magic_agents.spec.format import is_v2, node_data

Revision = Optional[Union[str, int]]
GraphResolver = Callable[[str, Revision], Any]

_MAX_ERROR_MESSAGE = 300


class ResolvedFlow(dict):
    """A saved graph build() loaded for an ``inner`` node with ``ref``.

    It is the graph spec itself (a dict, version 2), placed in the node's
    ``data.flow`` so validation, lowering and the interface read it as they
    read an embedded flow. ``ref`` and ``revision`` say where it came from;
    ``migrated`` that it was a version 1 graph.
    """

    def __init__(self, graph: Mapping, *, ref: str, revision: Revision = None, migrated: bool = False):
        super().__init__(graph)
        self.ref = ref
        self.revision = revision
        self.migrated = migrated

    def __deepcopy__(self, memo):
        return ResolvedFlow(copy.deepcopy(dict(self), memo), ref=self.ref, revision=self.revision,
                            migrated=self.migrated)


def ref_label(ref: Any, revision: Revision = None) -> str:
    return f"{ref}@{revision}" if revision is not None else str(ref)


def inner_ref(node: Mapping) -> Optional[tuple]:
    """``(ref, revision)`` of an ``inner`` node that references a saved graph, or None."""
    if not isinstance(node, Mapping) or node.get('type') != 'inner':
        return None
    data = node_data(node)
    ref = data.get('ref')
    if not isinstance(ref, str) or not ref.strip():
        return None
    revision = data.get('revision')
    return ref, revision if isinstance(revision, (str, int)) and not isinstance(revision, bool) else None


def _has_refs(graph: Any) -> bool:
    nodes = graph.get('nodes') if isinstance(graph, Mapping) else None
    for node in nodes if isinstance(nodes, list) else ():
        if inner_ref(node) is not None:
            return True
        flow = node_data(node).get('flow') if isinstance(node, Mapping) and node.get('type') == 'inner' else None
        if isinstance(flow, Mapping) and _has_refs(flow):
            return True
    return False


class Expansion:
    """The result of ``expand_refs``: the spec with every resolvable reference loaded."""

    def __init__(self, spec: Any):
        self.spec = spec
        self.errors: list[dict] = []
        # (ref, revision) -> the loaded version 2 graph, or None when it failed.
        self.graphs: dict[tuple, Optional[dict]] = {}
        # Paths (tuples of inner node ids) of the loaded graphs that were version 1.
        self.migrated_paths: set[tuple] = set()
        # Paths of inner nodes whose ref could not be loaded.
        self.unresolved_paths: set[tuple] = set()
        # (ref, revision) -> paths of the inner nodes that reference it.
        self.uses: dict[tuple, list[str]] = {}

    def add(self, code: str, message: str, path: tuple, **fields) -> None:
        where = f"In inner flow '{' > '.join(path[:-1])}': " if len(path) > 1 else ''
        self.errors.append({'code': code, 'message': where + message, 'path': list(path[:-1]), **fields})


def expand_refs(spec: Any, graphs: Optional[GraphResolver] = None) -> Expansion:
    """Load the saved graphs ``spec`` references (recursively) into its inner nodes.

    Returns the expanded spec (a copy when anything was loaded; ``spec`` itself
    is never modified) and the reference errors. An inner node whose graph was
    loaded gets it in ``data.flow`` as a ``ResolvedFlow``.
    """
    expansion = Expansion(spec)
    if not _has_refs(spec):
        return expansion
    expanded = dict(spec)
    expanded['nodes'] = copy.deepcopy(spec['nodes'])
    expansion.spec = expanded
    _expand(expanded, (), (), graphs, expansion)
    return expansion


def _expand(graph: Mapping, path: tuple, stack: tuple, graphs, expansion: Expansion) -> None:
    nodes = graph.get('nodes')
    for node in nodes if isinstance(nodes, list) else ():
        if not isinstance(node, dict) or node.get('type') != 'inner':
            continue
        node_id = str(node.get('id'))
        node_path = (*path, node_id)
        data = node.get('data') if isinstance(node.get('data'), dict) else None
        if data is None:
            continue
        reference = inner_ref(node)
        flow = data.get('flow')
        if reference is None:
            if isinstance(flow, Mapping):
                _expand(flow, node_path, stack, graphs, expansion)
            continue
        if flow is not None and not isinstance(flow, ResolvedFlow):
            continue  # flow and ref together: validation reports it
        ref, revision = reference
        label = ref_label(ref, revision)
        expansion.uses.setdefault(reference, []).append('/'.join(node_path))
        if reference in stack:
            cycle = ' > '.join(ref_label(*item) for item in (*stack[stack.index(reference):], reference))
            expansion.add('REF_CYCLE', f"Inner node '{node_id}' references saved graph '{label}', which is already "
                                       f"being loaded: the references form a cycle ({cycle}).",
                          node_path, node_id=node_id, ref=ref, revision=revision, cycle=cycle.split(' > '))
            expansion.unresolved_paths.add(node_path)
            continue
        if graphs is None:
            expansion.add('REF_UNRESOLVED', f"Inner node '{node_id}' references saved graph '{label}', but no graph "
                                            f"resolver was given; pass build(..., graphs=resolver), a callable "
                                            f"(ref, revision) -> graph.", node_path, node_id=node_id, ref=ref,
                          revision=revision)
            expansion.unresolved_paths.add(node_path)
            continue
        if reference not in expansion.graphs:
            expansion.graphs[reference] = _load(graphs, ref, revision, node_id, node_path, expansion)
        loaded = expansion.graphs[reference]
        if loaded is None:
            expansion.unresolved_paths.add(node_path)
            continue
        graph_copy, migrated = loaded
        resolved = ResolvedFlow(copy.deepcopy(graph_copy), ref=ref, revision=revision, migrated=migrated)
        data['flow'] = resolved
        if migrated:
            expansion.migrated_paths.add(node_path)
        _expand(resolved, node_path, (*stack, reference), graphs, expansion)


def _load(graphs, ref, revision, node_id, node_path, expansion: Expansion):
    label = ref_label(ref, revision)
    try:
        result = graphs(ref, revision)
    except LookupError as exc:
        expansion.add('REF_NOT_FOUND', f"Inner node '{node_id}' references saved graph '{label}', which the "
                                       f"resolver did not find{_reason(exc)}.", node_path, node_id=node_id, ref=ref,
                      revision=revision)
        return None
    except Exception as exc:  # the resolver is the caller's code: report it, never crash validation
        expansion.add('REF_RESOLVE_FAILED', f"Loading saved graph '{label}' for inner node '{node_id}' failed: "
                                            f"{type(exc).__name__}{_reason(exc)}.", node_path, node_id=node_id,
                      ref=ref, revision=revision)
        return None
    if inspect.isawaitable(result):
        if hasattr(result, 'close'):
            result.close()
        expansion.add('REF_RESOLVE_FAILED', f"The graph resolver returned an awaitable for saved graph '{label}'; "
                                            f"build() is synchronous: load the graphs first with "
                                            f"'await prefetch_graphs(spec, resolver)' and pass the resolver it "
                                            f"returns.", node_path, node_id=node_id, ref=ref, revision=revision)
        return None
    if result is None:
        expansion.add('REF_NOT_FOUND', f"Inner node '{node_id}' references saved graph '{label}', which the "
                                       f"resolver did not find.", node_path, node_id=node_id, ref=ref,
                      revision=revision)
        return None
    if not isinstance(result, Mapping):
        expansion.add('REF_INVALID', f"The graph resolver returned a {type(result).__name__} for saved graph "
                                     f"'{label}'; it must return a graph object.", node_path, node_id=node_id,
                      ref=ref, revision=revision)
        return None
    if is_v2(result):
        return copy.deepcopy(dict(result)), False
    from magic_agents.spec.migrate import migrate_v1_to_v2
    return migrate_v1_to_v2(result), True


def _reason(exc: BaseException) -> str:
    text = str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc)
    text = text.strip()
    return f": {text[:_MAX_ERROR_MESSAGE]}" if text else ''


def references(graph: Any, path: tuple = ()) -> list[tuple]:
    """Every ``(ref, revision, node path)`` of ``graph`` and of the flows it embeds or has loaded."""
    found = []
    nodes = graph.get('nodes') if isinstance(graph, Mapping) else None
    for node in nodes if isinstance(nodes, list) else ():
        if not isinstance(node, Mapping):
            continue
        node_path = (*path, str(node.get('id')))
        reference = inner_ref(node)
        if reference is not None:
            found.append((*reference, '/'.join(node_path)))
        flow = node_data(node).get('flow') if node.get('type') == 'inner' else None
        if isinstance(flow, Mapping):
            found.extend(references(flow, node_path))
    return found


# ── resolvers ────────────────────────────────────────────────────────────

class DirectoryGraphResolver:
    """A resolver over a directory of graph JSON files, keyed by ``metadata.id``.

    Every ``*.json`` file under ``directory`` (recursively) whose ``metadata.id``
    is a string is a saved graph. A file may set ``metadata.revision``; a
    reference with a revision matches only a file with that revision, and a
    reference without one matches the id when exactly one file declares it
    (several revisions of one id make it ambiguous: a ``LookupError``).

    ``resolver(ref, revision)`` returns a copy of the graph; an unknown id
    raises ``LookupError``. Two files declaring the same id and revision are an
    error when the resolver is created.
    """

    def __init__(self, *directories: Union[str, Path]):
        if not directories:
            raise ValueError('DirectoryGraphResolver needs at least one directory')
        self._graphs: dict[tuple, tuple[dict, Path]] = {}
        for directory in directories:
            root = Path(directory)
            if not root.is_dir():
                raise ValueError(f'{root} is not a directory')
            for path in sorted(root.rglob('*.json')):
                graph = json.loads(path.read_text(encoding='utf-8'))
                metadata = graph.get('metadata') if isinstance(graph, dict) else None
                graph_id = metadata.get('id') if isinstance(metadata, dict) else None
                if not isinstance(graph_id, str) or not graph_id:
                    continue
                revision = metadata.get('revision')
                key = (graph_id, revision)
                if key in self._graphs:
                    raise ValueError(f"Graph id '{ref_label(graph_id, revision)}' is declared by "
                                     f"{self._graphs[key][1]} and {path}")
                self._graphs[key] = (graph, path)

    @property
    def ids(self) -> list[str]:
        return sorted({graph_id for graph_id, _ in self._graphs})

    def path(self, ref: str, revision: Revision = None) -> Path:
        return self._find(ref, revision)[1]

    def _find(self, ref: str, revision: Revision) -> tuple[dict, Path]:
        if revision is not None:
            if (ref, revision) in self._graphs:
                return self._graphs[(ref, revision)]
            raise LookupError(f"no graph with id '{ref}' and revision {revision!r}")
        matches = [value for (graph_id, _), value in self._graphs.items() if graph_id == ref]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise LookupError(f"no graph with id '{ref}'")
        raise LookupError(f"graph id '{ref}' has {len(matches)} revisions; the reference must name one")

    def __call__(self, ref: str, revision: Revision = None) -> dict:
        return copy.deepcopy(self._find(ref, revision)[0])


class MappingGraphResolver:
    """A resolver over graphs already loaded: ``{(ref, revision): graph}`` (``revision`` None for none)."""

    def __init__(self, graphs: Mapping[tuple, Mapping]):
        self._graphs = {key: copy.deepcopy(dict(value)) for key, value in graphs.items()}

    def __call__(self, ref: str, revision: Revision = None) -> dict:
        try:
            return copy.deepcopy(self._graphs[(ref, revision)])
        except KeyError:
            raise LookupError(f"graph '{ref_label(ref, revision)}' was not prefetched") from None


async def prefetch_graphs(spec: Any, loader: Callable[[str, Revision], Union[Any, Awaitable[Any]]]
                          ) -> MappingGraphResolver:
    """Load every saved graph ``spec`` references, recursively, with a sync or async ``loader``.

    Each ``(ref, revision)`` is loaded once. Returns a synchronous resolver
    over the loaded graphs to pass as ``build(..., graphs=...)``. A reference
    the loader cannot load (it raises or returns None) is left out: build()
    then reports it with its code. Cycles stop the walk (build() reports them).
    """
    from magic_agents.spec.migrate import migrate_v1_to_v2
    loaded: dict[tuple, Mapping] = {}
    pending = [spec]
    seen: set = set()
    while pending:
        graph = pending.pop()
        for ref, revision, _ in references(graph):
            key = (ref, revision)
            if key in seen:
                continue
            seen.add(key)
            try:
                result = loader(ref, revision)
                if inspect.isawaitable(result):
                    result = await result
            except Exception:
                continue
            if isinstance(result, Mapping):
                loaded[key] = result
                pending.append(result if is_v2(result) else migrate_v1_to_v2(result))
    return MappingGraphResolver(loaded)
