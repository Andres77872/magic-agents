"""``now()`` in templates: the current time, ``{"epoch_ms": int, "iso": "...Z"}``.

Parser, fetch and loop ``until`` templates have it. One call reads the clock
once. A durably recorded run that continues after an interruption sees the
times its finished nodes recorded, never new ones.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
from contextlib import asynccontextmanager

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.execution.reactive_executor import execute_graph_reactive
from magic_agents.execution.recovery import inspect_recovery
from magic_agents.execution.storage import canonical_bytes
from magic_agents.util import template_parser
from tests.execution.storage.test_recorder import Store, config
from tests.support.openai_wire import edge, failures, node

pytestmark = pytest.mark.asyncio

T0 = 1_765_432_100_123  # 2025-12-11T05:48:20.123Z


class Clock:
    """The clock templates read: it moves only when told."""

    def __init__(self, monkeypatch, start: int = T0):
        self.ms = start
        monkeypatch.setattr(template_parser, '_epoch_ms', lambda: self.ms)


async def run(spec, **build_kwargs):
    graph = build(copy.deepcopy(spec), message='go', **build_kwargs)
    return graph, [event async for event in run_agent(graph)]


def ended(graph, end_id='out'):
    return graph.nodes[end_id].inputs.get('handle_flow_input')


async def test_a_parser_reads_the_time_in_epoch_milliseconds_and_iso(monkeypatch):
    Clock(monkeypatch)
    spec = {'schema_version': 2, 'nodes': [
        node('in', 'user_input'), node('when', 'parser', {'text': '{{ now().epoch_ms }} {{ now().iso }}'}),
        node('out', 'end', {'output': 'when'})],
        'edges': [edge('a', 'in', 'message', 'when', 'go'), edge('b', 'when', 'text', 'out', 'input')]}
    graph, events = await run(spec)
    assert failures(events) == []
    assert ended(graph) == f'{T0} 2025-12-11T05:48:20.123Z'


async def test_a_duration_is_the_difference_of_two_readings(monkeypatch):
    clock = Clock(monkeypatch)
    spec = {'schema_version': 2, 'nodes': [
        node('in', 'user_input'), node('start', 'parser', {'text': '{{ now() | tojson }}'}),
        node('work', 'parser', {'text': 'worked'}),
        node('took', 'parser', {'text': '{{ now().epoch_ms - (start | fromjson).epoch_ms }}'}),
        node('out', 'end', {'output': 'duration_ms'})],
        'edges': [edge('a', 'in', 'message', 'start', 'go'), edge('b', 'start', 'text', 'work', 'after'),
                  edge('c', 'work', 'text', 'took', 'done'), edge('d', 'start', 'text', 'took', 'start'),
                  edge('e', 'took', 'text', 'out', 'input')]}
    graph = build(copy.deepcopy(spec), message='go')
    work = graph.nodes['work']
    original = work.process

    async def advancing(chat_log):
        clock.ms += 1500
        async for item in original(chat_log):
            yield item

    work.process = advancing
    events = [event async for event in run_agent(graph)]
    assert failures(events) == []
    assert ended(graph) == '1500'


@asynccontextmanager
async def echo_server():
    seen = []

    async def echo(request):
        seen.append({'header': request.headers.get('X-Sent-At'), 'body': await request.json()})
        return web.json_response({'ok': True})

    app = web.Application()
    app.router.add_post('/echo', echo)
    server = TestServer(app)
    await server.start_server()
    try:
        yield str(server.make_url('/echo')), seen
    finally:
        await server.close()


async def test_a_fetch_template_reads_the_time(monkeypatch):
    Clock(monkeypatch)
    async with echo_server() as (url, seen):
        spec = {'schema_version': 2, 'nodes': [
            node('in', 'user_input'),
            node('send', 'fetch', {'url': url, 'method': 'POST', 'headers': {'X-Sent-At': '{{ now().iso }}'},
                                   'json_data': {'at': '{{ now().epoch_ms }}'}}),
            node('out', 'end', {'output': 'response'})],
            'edges': [edge('a', 'in', 'message', 'send', 'input'), edge('b', 'send', 'response', 'out', 'input')]}
        graph, events = await run(spec)
    assert failures(events) == []
    assert seen == [{'header': '2025-12-11T05:48:20.123Z', 'body': {'at': str(T0)}}]


async def test_an_until_loop_stops_at_a_deadline(monkeypatch):
    clock = Clock(monkeypatch)
    spec = {'schema_version': 2, 'nodes': [
        node('deadline', 'user_input', {'input': 'deadline', 'port': 'JSON'}),
        node('poll', 'loop', {'until': 'now().epoch_ms >= value | int', 'max_iterations': 10}),
        node('tick', 'parser', {'text': '{{ d }}'}),
        node('out', 'end', {'output': 'ticks'})],
        'edges': [edge('a', 'deadline', 'value', 'poll', 'start'), edge('b', 'poll', 'item', 'tick', 'go'),
                  edge('d', 'deadline', 'value', 'tick', 'd'),
                  edge('c', 'tick', 'text', 'poll', 'loop'), edge('e', 'poll', 'end', 'out', 'input')]}
    graph = build(copy.deepcopy(spec), message='go', inputs={'deadline': T0 + 3000})
    tick = graph.nodes['tick']
    original = tick.process

    async def advancing(chat_log):
        clock.ms += 1000
        async for item in original(chat_log):
            yield item

    tick.process = advancing
    events = [event async for event in run_agent(graph)]
    assert failures(events) == []
    assert len(ended(graph)) == 3


# ── durable recording ─────────────────────────────────────────────────────

class CutAfter(Store):
    """Stops the run (as a crash would) right after the commit that ``boundary`` matches."""

    def __init__(self, boundary):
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


def recorded(store, raw):
    runtime = config(store)
    runtime.execution_snapshot = runtime.execution_snapshot.model_copy(update={
        'graph_definition': raw, 'graph_digest': hashlib.sha256(canonical_bytes(raw)).hexdigest()})
    return runtime


async def test_a_continued_run_sees_the_time_its_finished_nodes_recorded(monkeypatch):
    clock = Clock(monkeypatch)
    raw = {'type': 'graph', 'nodes': [
        {'id': 'input', 'type': 'user_input'},
        {'id': 'stamp', 'type': 'parser', 'data': {'text': '{{ now().epoch_ms }}'}},
        {'id': 'later', 'type': 'parser', 'data': {'text': '{{ s }}/{{ now().epoch_ms }}'}}],
        'edges': [
            {'id': 'a', 'source': 'input', 'sourceHandle': 'handle_user_message', 'target': 'stamp',
             'targetHandle': 'go'},
            {'id': 'b', 'source': 'stamp', 'sourceHandle': 'handle_parser_output', 'target': 'later',
             'targetHandle': 's'}]}
    store = CutAfter(lambda event: event.kind == 'node_end' and event.data.get('node_id') == 'stamp')
    runtime = recorded(store, raw)
    with pytest.raises(asyncio.CancelledError):
        async for _ in execute_graph_reactive(build(raw, message='go'), runtime_config=runtime):
            pass
    assert inspect_recovery(store.record).recoverable
    clock.ms += 60_000
    runtime.execution_restore = store.record
    graph = build(raw, message='go')
    async for _ in execute_graph_reactive(graph, runtime_config=runtime):
        pass
    assert store.record.state.status == 'completed'
    assert graph.nodes['later'].outputs['handle_parser_output']['content'] == f'{T0}/{T0 + 60_000}'


async def test_a_continued_until_loop_keeps_the_decision_it_recorded(monkeypatch):
    """Cut after iteration 0, whose until (a deadline) did not hold; the clock passes the deadline
    before the continuation, which still runs iteration 1 as recorded instead of re-deciding."""
    clock = Clock(monkeypatch)
    raw = {'type': 'graph', 'nodes': [
        {'id': 'input', 'type': 'user_input'},
        {'id': 'deadline', 'type': 'text', 'data': {'text': str(T0 + 5000)}},
        {'id': 'poll', 'type': 'loop', 'data': {'until': 'now().epoch_ms >= value | int', 'max_iterations': 5}},
        {'id': 'tick', 'type': 'parser', 'data': {'text': '{{ d }}'}},
        {'id': 'final', 'type': 'parser', 'data': {'text': '{{ ticks | length }}'}}],
        'edges': [
            {'id': 'a', 'source': 'input', 'sourceHandle': 'handle_user_message', 'target': 'deadline',
             'targetHandle': 'handle_flow_input'},
            {'id': 'b', 'source': 'deadline', 'sourceHandle': 'handle_text_output', 'target': 'poll',
             'targetHandle': 'handle_start'},
            {'id': 'c', 'source': 'poll', 'sourceHandle': 'handle_item', 'target': 'tick', 'targetHandle': 'go'},
            {'id': 'd', 'source': 'deadline', 'sourceHandle': 'handle_text_output', 'target': 'tick',
             'targetHandle': 'd'},
            {'id': 'e', 'source': 'tick', 'sourceHandle': 'handle_parser_output', 'target': 'poll',
             'targetHandle': 'handle_loop'},
            {'id': 'f', 'source': 'poll', 'sourceHandle': 'handle_end', 'target': 'final', 'targetHandle': 'ticks'}]}
    store = CutAfter(lambda event: event.kind == 'loop_checkpoint' and event.data['next_index'] == 1)
    runtime = recorded(store, raw)
    with pytest.raises(asyncio.CancelledError):
        async for _ in execute_graph_reactive(build(raw, message='go'), runtime_config=runtime):
            pass
    assert inspect_recovery(store.record).recoverable
    clock.ms += 10_000
    runtime.execution_restore = store.record
    graph = build(raw, message='go')
    async for _ in execute_graph_reactive(graph, runtime_config=runtime):
        pass
    assert store.record.state.status == 'completed'
    assert graph.nodes['final'].outputs['handle_parser_output']['content'] == '2'
