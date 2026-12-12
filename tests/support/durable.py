"""Run a graph durably recorded in memory, stop it as a crash would, and continue it."""
from __future__ import annotations

import asyncio
import copy
import hashlib

from magic_agents.agt_flow import build
from magic_agents.execution.reactive_executor import execute_graph_reactive
from magic_agents.execution.storage import canonical_bytes
from tests.execution.storage.test_recorder import Store, config


class CutAfter(Store):
    """Stops the run (the next commit raises CancelledError, as a process that died) right after
    the commit of the first event ``boundary(event)`` accepts; ``events`` lists every committed event."""

    def __init__(self, boundary=None):
        super().__init__()
        self.boundary, self.pending = boundary, False

    async def commit(self, lease, transition):
        if self.pending:
            self.pending = False
            raise asyncio.CancelledError()
        receipt = await super().commit(lease, transition)
        if self.boundary is not None and any(self.boundary(event) for event in transition.events):
            self.boundary, self.pending = None, True
        return receipt


def runtime_for(store, spec):
    """The RuntimeConfig recording ``spec`` in ``store``."""
    runtime = config(store)
    runtime.execution_snapshot = runtime.execution_snapshot.model_copy(update={
        'graph_definition': spec, 'graph_digest': hashlib.sha256(canonical_bytes(spec)).hexdigest()})
    return runtime


async def run_recorded(spec, runtime, *, prepare=None, message='go', **build_kwargs):
    """Build ``spec`` and run it with ``runtime``; ``prepare(graph)`` may wrap nodes first. Returns the graph."""
    graph = build(copy.deepcopy(spec), message=message, **build_kwargs)
    if prepare is not None:
        prepare(graph)
    async for _ in execute_graph_reactive(graph, runtime_config=runtime):
        pass
    return graph


def counting(graph, calls: list, *node_ids):
    """Record ``(node id, inputs)`` for every process() of the given nodes (replayed nodes do not process)."""
    for node_id in node_ids:
        node = graph.nodes[node_id]
        original = node.process

        async def observed(chat_log, *, original=original, node=node, node_id=node_id):
            calls.append((node_id, copy.deepcopy(node.inputs)))
            async for item in original(chat_log):
                yield item

        node.process = observed
