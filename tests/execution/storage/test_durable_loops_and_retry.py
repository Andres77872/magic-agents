"""Durable recording of graphs with several loops and with retry policies.

Each loop keeps its own cursor (loops one after another, side by side, nested,
in list and until mode); a continuation re-enters each where it stopped and
never repeats an iteration that completed. A retried node records each
attempt: a continuation goes on with the attempt that was running (same
number) or waits out the backoff it was in, and never counts an attempt twice.
"""
from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from magic_agents.execution.recovery import inspect_recovery
from magic_agents.node_system.NodeParser import NodeParser
from tests.support.durable import CutAfter, counting, run_recorded, runtime_for
from tests.support.openai_wire import edge, node

pytestmark = pytest.mark.asyncio


def v2(nodes, edges):
    return {'schema_version': 2, 'nodes': nodes, 'edges': edges}


def checkpoint_graphs(store):
    return store.record.state.checkpoint['graphs']


def top(store):
    return next(graph for graph in checkpoint_graphs(store).values() if graph['node_path'] == [])


async def cut_then_continue(spec, store, *, prepare=None, **build_kwargs):
    """Run until the store cuts the run, check it can continue, continue it; return the continued graph."""
    runtime = runtime_for(store, spec)
    with pytest.raises(asyncio.CancelledError):
        await run_recorded(spec, runtime, prepare=prepare, **build_kwargs)
    inspection = inspect_recovery(store.record)
    assert inspection.recoverable, inspection
    runtime.execution_restore = store.record
    graph = await run_recorded(spec, runtime, prepare=prepare, **build_kwargs)
    assert store.record.state.status == 'completed'
    return graph


def text(graph, node_id):
    return graph.nodes[node_id].outputs['handle_parser_output']['content']


# ── loops ──────────────────────────────────────────────────────────────────

def sequential_loops() -> dict:
    """A list loop over three letters, then an until loop counting to 3, then both results."""
    return v2([
        node('in', 'user_input'),
        node('letters', 'parser', {'text': '["a", "b", "c"]'}),
        node('a', 'loop'), node('a_body', 'parser', {'text': '{{ v }}!'}),
        node('b_start', 'parser', {'text': '0'}),
        node('b', 'loop', {'until': 'value | int >= 3', 'max_iterations': 5}),
        node('b_body', 'parser', {'text': '{{ n | int + 1 }}'}),
        node('final', 'parser', {'text': "{{ x | join(',') }}|{{ y | join(',') }}"}),
    ], [
        edge('e1', 'in', 'message', 'letters', 'go'), edge('e2', 'letters', 'text', 'a', 'list'),
        edge('e3', 'a', 'item', 'a_body', 'v'), edge('e4', 'a_body', 'text', 'a', 'loop'),
        edge('e5', 'a', 'end', 'b_start', 'after'), edge('e6', 'b_start', 'text', 'b', 'start'),
        edge('e7', 'b', 'item', 'b_body', 'n'), edge('e8', 'b_body', 'text', 'b', 'loop'),
        edge('e9', 'a', 'end', 'final', 'x'), edge('e10', 'b', 'end', 'final', 'y'),
    ])


@pytest.mark.parametrize('cut_loop, next_index', [('a', 2), ('b', 2)])
async def test_loops_one_after_another_each_continue_where_they_stopped(cut_loop, next_index):
    calls = []
    store = CutAfter(lambda event: event.kind == 'loop_checkpoint' and event.data['node_id'] == cut_loop
                     and event.data['next_index'] == next_index)
    graph = await cut_then_continue(sequential_loops(), store,
                                    prepare=lambda g: counting(g, calls, 'letters', 'a_body', 'b_body', 'final'))
    assert text(graph, 'final') == 'a!,b!,c!|1,2,3'
    ran = [node_id for node_id, _ in calls]
    assert (ran.count('letters'), ran.count('a_body'), ran.count('b_body'), ran.count('final')) == (1, 3, 3, 1)
    loops = top(store)['loops']
    assert {key: (cursor['next_index'], cursor['lifecycle']) for key, cursor in loops.items()} == {
        'a': (3, 'ended'), 'b': (3, 'ended')}


async def test_loops_side_by_side_continue_without_repeating_an_iteration():
    spec = v2([
        node('in', 'user_input'),
        node('letters', 'parser', {'text': '["a", "b", "c"]'}), node('digits', 'parser', {'text': '[1, 2, 3, 4]'}),
        node('a', 'loop'), node('a_body', 'parser', {'text': '{{ v }}!'}),
        node('b', 'loop'), node('b_body', 'parser', {'text': '{{ v }}?'}),
        node('final', 'parser', {'text': "{{ x | join(',') }}|{{ y | join(',') }}"}),
    ], [
        edge('e1', 'in', 'message', 'letters', 'go'), edge('e2', 'in', 'message', 'digits', 'go'),
        edge('e3', 'letters', 'text', 'a', 'list'), edge('e4', 'digits', 'text', 'b', 'list'),
        edge('e5', 'a', 'item', 'a_body', 'v'), edge('e6', 'a_body', 'text', 'a', 'loop'),
        edge('e7', 'b', 'item', 'b_body', 'v'), edge('e8', 'b_body', 'text', 'b', 'loop'),
        edge('e9', 'a', 'end', 'final', 'x'), edge('e10', 'b', 'end', 'final', 'y'),
    ])
    calls = []
    store = CutAfter(lambda event: event.kind == 'loop_checkpoint' and event.data['node_id'] == 'b'
                     and event.data['next_index'] == 2)
    graph = await cut_then_continue(spec, store, prepare=lambda g: counting(g, calls, 'a_body', 'b_body'))
    assert text(graph, 'final') == 'a!,b!,c!|1?,2?,3?,4?'
    ran = [node_id for node_id, _ in calls]
    assert (ran.count('a_body'), ran.count('b_body')) == (3, 4)


def nested_loops() -> dict:
    """For each of two letters, a list of two items made from it, each item marked; then all marks."""
    return v2([
        node('in', 'user_input'),
        node('letters', 'parser', {'text': '["x", "y"]'}),
        node('outer', 'loop'),
        node('pair', 'parser', {'text': '["{{ o }}1", "{{ o }}2"]'}),
        node('inner', 'loop'),
        node('mark', 'parser', {'text': '{{ i }}+'}),
        node('joined', 'parser', {'text': "{{ r | join(',') }}"}),
        node('final', 'parser', {'text': "{{ all | join(';') }}"}),
    ], [
        edge('e1', 'in', 'message', 'letters', 'go'), edge('e2', 'letters', 'text', 'outer', 'list'),
        edge('e3', 'outer', 'item', 'pair', 'o'), edge('e4', 'pair', 'text', 'inner', 'list'),
        edge('e5', 'inner', 'item', 'mark', 'i'), edge('e6', 'mark', 'text', 'inner', 'loop'),
        edge('e7', 'inner', 'end', 'joined', 'r'), edge('e8', 'joined', 'text', 'outer', 'loop'),
        edge('e9', 'outer', 'end', 'final', 'all'),
    ])


@pytest.mark.parametrize('boundary', [
    # Inside the second outer iteration, after the inner loop's first item.
    lambda event: event.kind == 'loop_checkpoint' and event.data.get('cursor_key') == 'outer:1/inner'
    and event.data['next_index'] == 1,
    # Between the outer iterations.
    lambda event: event.kind == 'loop_checkpoint' and event.data.get('cursor_key') == 'outer'
    and event.data['next_index'] == 1,
], ids=['within_inner', 'between_outer'])
async def test_nested_loops_continue_in_the_inner_iteration_they_stopped_in(boundary):
    calls = []
    store = CutAfter(boundary)
    graph = await cut_then_continue(nested_loops(), store,
                                    prepare=lambda g: counting(g, calls, 'pair', 'mark', 'joined', 'final'))
    assert text(graph, 'final') == 'x1+,x2+;y1+,y2+'
    ran = [node_id for node_id, _ in calls]
    assert (ran.count('pair'), ran.count('mark'), ran.count('joined'), ran.count('final')) == (2, 4, 2, 1)
    # The cursors of finished outer iterations' inner loops are not kept.
    assert set(top(store)['loops']) == {'outer'}


# ── retry ──────────────────────────────────────────────────────────────────

class Attempts:
    """NodeParser.process of node ``node_id``: the first ``slow`` calls take ``seconds``; counts every call."""

    def __init__(self, monkeypatch, node_id, *, slow=1, seconds=5.0):
        self.calls = 0
        original = NodeParser.process
        attempts = self

        async def process(node, chat_log):
            if node.node_id == node_id:
                attempts.calls += 1
                if attempts.calls <= slow:
                    await asyncio.sleep(seconds)
            async for item in original(node, chat_log):
                yield item

        monkeypatch.setattr(NodeParser, 'process', process)


def retried_parser(policy) -> dict:
    return v2([
        node('in', 'user_input'), node('work', 'parser', {'text': 'done {{ m }}', 'policy': policy}),
        node('after', 'parser', {'text': '{{ w }}!'}),
    ], [edge('e1', 'in', 'message', 'work', 'm'), edge('e2', 'work', 'text', 'after', 'w')])


TIMEOUT_RETRY = {'timeout': 0.2, 'retry': {'max_attempts': 3, 'backoff_s': 0, 'on': ['timeout']}}


def node_record(store, node_id, path=()):
    graph = next(graph for graph in checkpoint_graphs(store).values() if graph['node_path'] == list(path))
    return graph['nodes'][node_id]


async def test_a_retried_node_runs_recorded_and_records_each_attempt(monkeypatch):
    attempts = Attempts(monkeypatch, 'work')
    store = CutAfter()
    spec = retried_parser(TIMEOUT_RETRY)
    graph = await run_recorded(spec, runtime_for(store, spec))
    assert store.record.state.status == 'completed'
    assert text(graph, 'after') == 'done go!'
    assert attempts.calls == 2
    retry = node_record(store, 'work')['retry']
    assert retry['attempt'] == 2
    assert [failed['error']['code'] for failed in retry['failed']] == ['NODE_TIMEOUT']


async def test_an_attempt_running_at_the_interruption_runs_again_with_its_own_number(monkeypatch):
    attempts = Attempts(monkeypatch, 'work')
    store = CutAfter(lambda event: event.kind == 'attempt_start' and event.data['attempt'] == 2)
    graph = await cut_then_continue(retried_parser(TIMEOUT_RETRY), store)
    assert text(graph, 'after') == 'done go!'
    assert attempts.calls == 3  # attempt 1 timed out, attempt 2 was interrupted, then ran again
    retry = node_record(store, 'work')['retry']
    assert retry['attempt'] == 2 and len(retry['failed']) == 1


@asynccontextmanager
async def answers(*statuses):
    """A loopback server answering POST /submit with the given statuses in order (then 200)."""
    calls = []

    async def handle(request):
        calls.append(time.monotonic())
        status = statuses[len(calls) - 1] if len(calls) <= len(statuses) else 200
        return web.json_response({'call': len(calls)}, status=status)

    app = web.Application()
    app.router.add_post('/submit', handle)
    async with TestServer(app) as server:
        yield str(server.make_url('/submit')), calls


async def test_a_run_interrupted_while_waiting_to_retry_a_request_waits_out_the_rest_and_sends_it_once():
    """A fetch in flight cannot be continued (its request may have been sent); one waiting for its
    retry can: the failed request is recorded, the next is not sent yet."""
    policy = {'retry': {'max_attempts': 3, 'backoff_s': 0.4, 'statuses': [429, 503], 'on': []}}
    async with answers(503) as (url, calls):
        spec = v2([
            node('in', 'user_input'),
            node('submit', 'fetch', {'url': url, 'method': 'POST', 'json_data': {'prompt': '{{ input }}'},
                                     'policy': policy}),
            node('show', 'parser', {'text': 'call {{ r.call }}'}),
        ], [edge('e1', 'in', 'message', 'submit', 'input'), edge('e2', 'submit', 'response', 'show', 'r')])
        store = CutAfter(lambda event: event.kind == 'attempt_failed')
        started = time.monotonic()
        graph = await cut_then_continue(spec, store)
    assert text(graph, 'show') == 'call 2'
    assert len(calls) == 2
    assert calls[1] - started >= 0.4  # the backoff was waited out, across the interruption
    retry = node_record(store, 'submit')['retry']
    assert retry['attempt'] == 2
    assert [failed['error']['details']['http_status'] for failed in retry['failed']] == [503]


async def test_a_fetch_interrupted_in_flight_is_not_continued():
    async with answers() as (url, calls):
        spec = v2([
            node('in', 'user_input'),
            node('submit', 'fetch', {'url': url, 'method': 'POST',
                                     'policy': {'retry': {'max_attempts': 2, 'statuses': [503], 'on': []}}}),
        ], [edge('e1', 'in', 'message', 'submit', 'input')])
        store = CutAfter(lambda event: event.kind == 'attempt_start')
        runtime = runtime_for(store, spec)
        with pytest.raises(asyncio.CancelledError):
            await run_recorded(spec, runtime)
    assert inspect_recovery(store.record).reason == 'node_recovery_unqualified'


async def test_a_retried_inner_node_continues_in_the_subgraph_of_its_running_attempt(monkeypatch):
    """Each attempt runs the subgraph again; a continuation re-enters the running attempt's
    subgraph (its finished steps are not run again), not a failed attempt's."""
    Attempts(monkeypatch, 'slow')
    first = []
    original = NodeParser.process

    async def counted(node, chat_log):
        if node.node_id == 'first':
            first.append(True)
        async for item in original(node, chat_log):
            yield item

    monkeypatch.setattr(NodeParser, 'process', counted)
    flow = v2([
        node('in', 'user_input'), node('first', 'parser', {'text': '{{ m }}-1'}),
        node('slow', 'parser', {'text': '{{ f }}-2'}), node('out', 'end', {'output': 'result'}),
    ], [edge('c1', 'in', 'message', 'first', 'm'), edge('c2', 'first', 'text', 'slow', 'f'),
        edge('c3', 'slow', 'text', 'out', 'input')])
    spec = v2([
        node('in', 'user_input'),
        node('sub', 'inner', {'flow': flow, 'policy': {'timeout': 0.3, 'retry': {'max_attempts': 2, 'backoff_s': 0,
                                                                              'on': ['timeout']}}}),
        node('after', 'parser', {'text': '{{ r }}!'}),
    ], [edge('e1', 'in', 'message', 'sub', 'input'), edge('e2', 'sub', 'result', 'after', 'r')])

    def first_done_in_attempt_two(event):
        return (event.kind == 'node_end' and event.data.get('node_id') == 'first'
                and event.data.get('node_path') == ['sub'] and len(first) == 2)

    store = CutAfter(first_done_in_attempt_two)
    graph = await cut_then_continue(spec, store)
    assert text(graph, 'after') == 'go-1-2!'
    assert len(first) == 2  # attempt 1 and attempt 2; the continuation replayed attempt 2's
    assert node_record(store, 'sub')['retry']['attempt'] == 2


async def test_a_recorded_llm_retried_after_a_rate_limit_keeps_only_the_answering_attempt(monkeypatch):
    from magic_llm.util.http import HttpError
    from tests.support.openai_wire import OpenAIWire, llm_graph, reply
    wire = OpenAIWire(HttpError('provider failed', status_code=429, response_content=b'{}'),
                      reply('fine')).install(monkeypatch)
    spec = llm_graph({'stream': False, 'policy': {'retry': {'max_attempts': 2, 'backoff_s': 0,
                                                            'on': ['rate_limit']}}},
                     api_info={'api_key': 'test-only', 'retries': 1})
    store = CutAfter()
    graph = await run_recorded(spec, runtime_for(store, spec))
    assert store.record.state.status == 'completed'
    assert len(wire.requests) == 2
    assert graph.nodes['out-content'].inputs['handle_flow_input'] == 'fine'
    record = node_record(store, 'llm')
    assert record['retry']['attempt'] == 2
    assert [failed['error']['code'] for failed in record['retry']['failed']] == ['PROVIDER_RATE_LIMITED']
    # Only the second attempt's provider call is in the record.
    assert len(record.get('provider_attempts', {})) == 1
