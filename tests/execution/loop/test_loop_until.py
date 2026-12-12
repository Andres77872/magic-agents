"""A loop in until mode repeats its body until a condition on the fed-back value holds.

``data.until`` (a Jinja expression) switches the loop to until mode: its
``start`` input is the first item, each later item is the value fed back by the
previous iteration, and the loop ends after the first iteration whose value
meets the condition. ``max_iterations`` bounds it (hitting the bound fails the
loop with ``LOOP_MAX_ITERATIONS_EXCEEDED``) and ``delay`` waits between
iterations. This is how a graph polls an asynchronous job (submit, poll the
status until it is done, fetch the result). HTTP endpoints are a loopback
aiohttp server; no provider is called.
"""
import asyncio
import copy
import time
from contextlib import asynccontextmanager

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.spec import GraphValidationError, validate_spec
from magic_agents.util.aio import wait_for
from tests.support.openai_wire import edge, failures, node

pytestmark = pytest.mark.asyncio


def v2(nodes, edges, **extra):
    return {'schema_version': 2, 'nodes': nodes, 'edges': edges, **extra}


async def run(spec, **build_kwargs):
    graph = build(copy.deepcopy(spec), message='go', **build_kwargs)
    events = await wait_for(_drain(run_agent(graph)), 20)
    return graph, events


async def _drain(source):
    return [event async for event in source]


def iterations(events, loop_id='poll'):
    return [event['content']['iteration'] for event in events if event.get('type') == 'debug'
            and event['content'].get('event_type') == 'ITERATION_START'
            and event['content'].get('loop_node_id') == loop_id]


@asynccontextmanager
async def job_server(statuses):
    """A queue job: each GET /status answers the next status of ``statuses`` (the last one repeats)."""
    seen = []
    polled = asyncio.Event()

    async def status(request):
        seen.append(time.monotonic())
        polled.set()
        value = statuses[min(len(seen), len(statuses)) - 1]
        return web.json_response({'status': value, 'poll': len(seen)}, status=200 if value == 'COMPLETED' else 202)

    app = web.Application()
    app.router.add_get('/status', status)
    server = TestServer(app)
    await server.start_server()
    try:
        yield str(server.make_url('/status')), seen, polled
    finally:
        await server.close()


def polling(loop_data, *, extra_nodes=(), extra_edges=(), **graph):
    """job (named JSON input, holds status_url) -> poll (until loop) { check: GET status_url } -> out."""
    return v2([
        node('job', 'user_input', {'input': 'job', 'port': 'JSON'}),
        node('address', 'parser', {'text': '{{ job.status_url }}'}),
        node('poll', 'loop', loop_data),
        node('check', 'fetch', {'method': 'GET'}),
        node('out', 'end', {'output': 'statuses'}),
        *extra_nodes,
    ], [
        edge('start', 'job', 'value', 'poll', 'start'),
        edge('to-address', 'job', 'value', 'address', 'job'),
        edge('status-url', 'address', 'text', 'check', 'url'),
        edge('each', 'poll', 'item', 'check', 'input'),
        edge('feed', 'check', 'response', 'poll', 'loop'),
        edge('done', 'poll', 'end', 'out', 'input'),
        *extra_edges,
    ], **graph)


UNTIL_DONE = "value.status == 'COMPLETED'"


async def test_an_until_loop_polls_until_the_job_is_done():
    async with job_server(['IN_QUEUE', 'IN_PROGRESS', 'COMPLETED']) as (url, seen, _):
        graph, events = await run(polling({'until': UNTIL_DONE, 'max_iterations': 10, 'delay': 0.05}),
                                  inputs={'job': {'status_url': url}})

    assert failures(events) == []
    assert [status['status'] for status in graph.nodes['out'].inputs['handle_flow_input']] == [
        'IN_QUEUE', 'IN_PROGRESS', 'COMPLETED']
    assert len(seen) == 3 and iterations(events) == [0, 1, 2]
    # It waits its delay before every iteration after the first.
    assert seen[1] - seen[0] >= 0.05 and seen[2] - seen[1] >= 0.05


async def test_each_item_is_the_value_fed_back_by_the_previous_iteration():
    spec = v2([
        node('seed', 'user_input', {'input': 'seed', 'port': 'JSON'}),
        node('count', 'loop', {'until': 'value | int >= 3', 'max_iterations': 10}),
        node('next', 'parser', {'text': '{{ n | int + 1 }}'}),
        node('out', 'end', {'output': 'counts'}),
    ], [
        edge('a', 'seed', 'value', 'count', 'start'), edge('b', 'count', 'item', 'next', 'n'),
        edge('c', 'next', 'text', 'count', 'loop'), edge('d', 'count', 'end', 'out', 'input'),
    ])
    graph, events = await run(spec, inputs={'seed': 0})

    assert failures(events) == []
    assert graph.nodes['out'].inputs['handle_flow_input'] == ['1', '2', '3']


async def test_the_condition_reads_the_item_and_the_iteration_index():
    spec = v2([
        node('seed', 'user_input', {'input': 'seed', 'port': 'JSON'}),
        node('settle', 'loop', {'until': 'value == item or iteration >= 5', 'max_iterations': 10}),
        node('halve', 'parser', {'text': '{{ (n | int) // 2 }}'}),
        node('out', 'end', {'output': 'steps'}),
    ], [
        edge('a', 'seed', 'value', 'settle', 'start'), edge('b', 'settle', 'item', 'halve', 'n'),
        edge('c', 'halve', 'text', 'settle', 'loop'), edge('d', 'settle', 'end', 'out', 'input'),
    ])
    graph, events = await run(spec, inputs={'seed': 8})

    assert failures(events) == []
    # 8 -> 4 -> 2 -> 1 -> 0 -> 0: the value stops changing (item '0', value '0').
    assert graph.nodes['out'].inputs['handle_flow_input'] == ['4', '2', '1', '0', '0']


async def test_hitting_max_iterations_fails_the_loop_with_a_code():
    async with job_server(['IN_PROGRESS']) as (url, seen, _):
        graph, events = await run(polling({'until': UNTIL_DONE, 'max_iterations': 3}),
                                  inputs={'job': {'status_url': url}})

    (failure,) = [failure for failure in failures(events) if failure['node_id'] == 'poll']
    assert failure['error_code'] == 'LOOP_MAX_ITERATIONS_EXCEEDED'
    assert '3 iterations' in failure['error_message']
    # It ran exactly its bound, and nothing after the loop received a value.
    assert len(seen) == 3
    assert graph.nodes['out'].inputs == {}


async def test_max_iterations_and_delay_can_come_from_inputs():
    spec = polling({'until': UNTIL_DONE, 'max_iterations': 10}, extra_nodes=[
        node('polls', 'user_input', {'input': 'polls', 'port': 'JSON'}),
        node('every', 'user_input', {'input': 'every', 'port': 'JSON'}),
    ], extra_edges=[edge('bound', 'polls', 'value', 'poll', 'max_iterations'),
                    edge('wait', 'every', 'value', 'poll', 'delay')])
    async with job_server(['IN_PROGRESS']) as (url, seen, _):
        graph, events = await run(spec, inputs={'job': {'status_url': url}, 'polls': 2, 'every': 0.1})

    (failure,) = [failure for failure in failures(events) if failure['node_id'] == 'poll']
    assert failure['error_code'] == 'LOOP_MAX_ITERATIONS_EXCEEDED'
    assert len(seen) == 2 and seen[1] - seen[0] >= 0.1


@pytest.mark.parametrize(('setting', 'value'), [('max_iterations', 0), ('max_iterations', 'many'),
                                                ('delay', -1), ('delay', 'soon')])
async def test_an_invalid_setting_from_an_input_fails_the_loop(setting, value):
    spec = polling({'until': UNTIL_DONE, 'max_iterations': 10}, extra_nodes=[
        node('given', 'user_input', {'input': 'given', 'port': 'JSON'})],
        extra_edges=[edge('given-edge', 'given', 'value', 'poll', setting)])
    async with job_server(['COMPLETED']) as (url, seen, _):
        graph, events = await run(spec, inputs={'job': {'status_url': url}, 'given': value})

    (failure,) = [failure for failure in failures(events) if failure['node_id'] == 'poll']
    assert failure['error_code'] == 'LOOP_SETTING_INVALID'
    assert seen == []


async def test_an_until_loop_without_a_bound_at_run_time_fails_before_its_first_iteration():
    # The port is connected (so the graph validates) but delivers null and the data sets no bound.
    spec = polling({'until': UNTIL_DONE}, extra_nodes=[
        node('polls', 'user_input', {'input': 'polls', 'port': 'JSON', 'required': False})],
        extra_edges=[edge('bound', 'polls', 'value', 'poll', 'max_iterations')])
    async with job_server(['COMPLETED']) as (url, seen, _):
        graph, events = await run(spec, inputs={'job': {'status_url': url}})

    (failure,) = [failure for failure in failures(events) if failure['node_id'] == 'poll']
    assert failure['error_code'] == 'LOOP_UNBOUNDED'
    assert seen == []


async def test_a_condition_that_cannot_be_evaluated_fails_the_loop():
    spec = v2([
        node('seed', 'user_input', {'input': 'seed', 'port': 'JSON'}),
        node('count', 'loop', {'until': 'value / 0 > 1', 'max_iterations': 3}),
        node('next', 'parser', {'text': '{{ n | int + 1 }}'}),
        node('out', 'end', {'output': 'counts'}),
    ], [
        edge('a', 'seed', 'value', 'count', 'start'), edge('b', 'count', 'item', 'next', 'n'),
        edge('c', 'next', 'text', 'count', 'loop'), edge('d', 'count', 'end', 'out', 'input'),
    ])
    graph, events = await run(spec, inputs={'seed': 0})

    (failure,) = [failure for failure in failures(events) if failure['node_id'] == 'count']
    assert failure['error_code'] == 'LOOP_UNTIL_FAILED'
    assert graph.nodes['out'].inputs == {}


async def test_cancelling_the_run_interrupts_the_delay():
    spec = polling({'until': UNTIL_DONE, 'max_iterations': 5, 'delay': 30})
    async with job_server(['IN_PROGRESS']) as (url, seen, polled):
        graph = build(copy.deepcopy(spec), message='go', inputs={'job': {'status_url': url}})
        consumer = asyncio.create_task(_drain(run_agent(graph)))
        await wait_for(polled.wait(), 5)
        await asyncio.sleep(0.2)  # the first poll is done: the loop waits its delay
        started = time.monotonic()
        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await wait_for(consumer, 5)
        assert time.monotonic() - started < 2
    assert len(seen) == 1


async def test_a_delay_spaces_the_items_of_a_list_loop():
    async with job_server(['COMPLETED']) as (url, seen, _):
        spec = v2([
            node('items', 'user_input', {'input': 'items', 'port': 'JSON'}),
            node('each', 'loop', {'delay': 0.1}),
            node('check', 'fetch', {'method': 'GET', 'url': url}),
            node('out', 'end', {'output': 'all'}),
        ], [
            edge('a', 'items', 'value', 'each', 'list'), edge('b', 'each', 'item', 'check', 'input'),
            edge('c', 'check', 'response', 'each', 'loop'), edge('d', 'each', 'end', 'out', 'input'),
        ])
        graph, events = await run(spec, inputs={'items': [1, 2, 3]})

    assert failures(events) == []
    assert len(graph.nodes['out'].inputs['handle_flow_input']) == 3
    assert seen[1] - seen[0] >= 0.1 and seen[2] - seen[1] >= 0.1


async def test_nodes_after_a_loop_wait_for_it_beyond_the_graph_timeout():
    """The graph timeout bounds a wait for inputs; a loop bounds its own run (its list or max_iterations)."""
    async with job_server(['IN_QUEUE', 'IN_QUEUE', 'IN_PROGRESS', 'COMPLETED']) as (url, seen, _):
        spec = polling({'until': UNTIL_DONE, 'max_iterations': 10, 'delay': 0.4}, timeout=1)
        graph, events = await run(spec, inputs={'job': {'status_url': url}})

    assert failures(events) == []
    assert len(graph.nodes['out'].inputs['handle_flow_input']) == 4


async def test_nodes_after_a_list_loop_wait_for_it_beyond_the_graph_timeout():
    async def slow(request):
        await asyncio.sleep(0.4)
        return web.json_response({'ok': True})

    app = web.Application()
    app.router.add_get('/slow', slow)
    server = TestServer(app)
    await server.start_server()
    try:
        spec = v2([
            node('items', 'user_input', {'input': 'items', 'port': 'JSON'}),
            node('each', 'loop'),
            node('get', 'fetch', {'method': 'GET', 'url': str(server.make_url('/slow'))}),
            node('count', 'parser', {'text': '{{ all | length }}'}),
            node('out', 'end', {'output': 'n'}),
        ], [
            edge('a', 'items', 'value', 'each', 'list'), edge('b', 'each', 'item', 'get', 'input'),
            edge('c', 'get', 'response', 'each', 'loop'), edge('d', 'each', 'end', 'count', 'all'),
            edge('e', 'count', 'text', 'out', 'input'),
        ], timeout=1)
        graph, events = await run(spec, inputs={'items': [1, 2, 3, 4]})
    finally:
        await server.close()

    assert failures(events) == []
    assert graph.nodes['out'].inputs == {'handle_flow_input': '4'}


# ── validation ───────────────────────────────────────────────────────────


def codes(spec):
    return sorted({error['code'] for error in validate_spec(spec)})


async def test_an_until_loop_needs_a_bound_in_data_or_on_its_input():
    spec = polling({'until': UNTIL_DONE})
    assert codes(spec) == ['REQUIRED_INPUT']
    (error,) = validate_spec(spec)
    assert error['node_id'] == 'poll' and error['port'] == 'max_iterations'
    with pytest.raises(GraphValidationError):
        build(copy.deepcopy(spec), message='go', inputs={'job': {}})


async def test_an_until_loop_takes_start_not_list():
    spec = polling({'until': UNTIL_DONE, 'max_iterations': 3})
    spec['edges'][0]['targetHandle'] = 'list'
    assert codes(spec) == ['REQUIRED_INPUT', 'UNKNOWN_PORT']


@pytest.mark.parametrize('data', [
    {'until': 'value.status ==', 'max_iterations': 3},   # not an expression
    {'until': UNTIL_DONE, 'max_iterations': 3, 'delay': -1},
    {'until': UNTIL_DONE, 'max_iterations': 3, 'delay': float('inf')},
])
async def test_invalid_until_or_delay_data_is_refused(data):
    assert codes(polling(data)) == ['INVALID_DATA']
