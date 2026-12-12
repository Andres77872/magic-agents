"""Run a graph that can interrupt, keep its record as JSON, and continue it with answers."""
from __future__ import annotations

import copy

from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.execution.memory_store import MemoryExecutionStore, execution_snapshot
from magic_agents.execution.storage import ExecutionRecord
from magic_agents.hooks.runtime_config import RuntimeConfig


async def start(spec: dict, *, message: str = 'hi', **build_kwargs):
    """Run ``spec`` recorded in memory; return (built graph, events, the record as the caller keeps it: JSON)."""
    store, snapshot = MemoryExecutionStore(), execution_snapshot(spec)
    built = build(copy.deepcopy(spec), message=message, **build_kwargs)
    events = [event async for event in run_agent(
        built, hooks=RuntimeConfig(execution_store=store, execution_snapshot=snapshot), lifecycle_events=True)]
    return built, events, (await store.load(snapshot.identity)).model_dump(mode='json')


async def resume(spec: dict, kept: dict, answers: dict | None, *, message: str = 'hi', **build_kwargs):
    """Continue the kept record with ``answers``; return (built graph, events, the new record as JSON)."""
    record = ExecutionRecord.model_validate(kept)
    store = MemoryExecutionStore([record])
    built = build(copy.deepcopy(spec), message=message, **build_kwargs)
    events = [event async for event in run_agent(
        built, hooks=RuntimeConfig(execution_store=store, execution_snapshot=record.snapshot,
                                   execution_restore=record),
        resume=answers, lifecycle_events=True)]
    return built, events, (await store.load(record.snapshot.identity)).model_dump(mode='json')


def last(events: list) -> dict:
    """The run's terminal run.* event."""
    return events[-1]


def requests(events: list) -> list[dict]:
    """The requests of the run.interrupted event that ended the run."""
    assert events[-1]['type'] == 'run.interrupted', events[-1]
    return events[-1]['content']['interrupts']


def counting(monkeypatch, node_class) -> list:
    """Record the node id of every process() of ``node_class`` (replayed nodes do not process)."""
    calls: list = []
    original = node_class.process

    async def process(self, chat_log):
        calls.append(self.node_id)
        async for item in original(self, chat_log):
            yield item

    monkeypatch.setattr(node_class, 'process', process)
    return calls
