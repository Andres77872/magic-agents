"""A node that completes without emitting one of its connected outputs.

That output never arrives: its edges are bypassed when the node completes. A
consumer with other inputs runs with what arrived; one whose every input was
bypassed is skipped (``not_ready``). Nothing waits for the graph timeout.

Graphs run on a real MagicLLM ``openai`` client with a scripted HTTP layer.
"""
from __future__ import annotations

import time

import pytest

from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.util.aio import wait_for
from tests.support.openai_wire import OpenAIWire, edge, failures, llm_graph, node, reply

pytestmark = pytest.mark.asyncio


def with_tool_calls_consumer(*extra_nodes, extra_edges=()):
    """An llm with no tools: it completes without emitting ``tool_calls``, which feeds ``calls``."""
    spec = llm_graph({'stream': False})
    spec['timeout'] = 30  # far above the test's own limit: nothing may wait for it
    spec['nodes'] += [node('calls', 'parser', {'text': 'calls: {{ calls }}'}), node('out-calls', 'end', {'output': 'calls'}),
                      *extra_nodes]
    spec['edges'] += [edge('e-calls', 'llm', 'tool_calls', 'calls', 'calls'),
                      edge('e-out-calls', 'calls', 'text', 'out-calls', 'input'), *extra_edges]
    return spec


async def run(spec, **kwargs):
    built = build(spec, message='hi', **kwargs)
    started = time.monotonic()
    events = await wait_for(_collect(built), 5)
    return built, events, time.monotonic() - started


async def _collect(built):
    return [event async for event in run_agent(built, lifecycle_events=True)]


def skipped(events):
    return {event['content']['node_id']: event['content']['reason'] for event in events
            if event['type'] == 'node.skipped'}


async def test_a_consumer_of_an_output_that_never_came_is_skipped_at_once(monkeypatch):
    OpenAIWire(reply('the answer')).install(monkeypatch)
    built, events, elapsed = await run(with_tool_calls_consumer())
    assert failures(events) == []
    assert elapsed < 5
    assert skipped(events) == {'calls': 'not_ready', 'out-calls': 'not_ready'}
    assert built.nodes['out-content'].inputs == {'handle_flow_input': 'the answer'}
    assert built.nodes['out-calls'].inputs == {}
    assert events[-1]['type'] == 'run.completed'


async def test_a_consumer_with_other_inputs_runs_with_what_arrived(monkeypatch):
    OpenAIWire(reply('the answer')).install(monkeypatch)
    spec = with_tool_calls_consumer(extra_edges=[edge('e-also', 'llm', 'content', 'calls', 'answer')])
    next(item for item in spec['nodes'] if item['id'] == 'calls')['data']['text'] = '{{ answer }} / {{ calls }}'
    built, events, _ = await run(spec)
    assert failures(events) == []
    assert 'calls' not in skipped(events)
    assert built.nodes['out-calls'].inputs == {'handle_flow_input': 'the answer / '}
