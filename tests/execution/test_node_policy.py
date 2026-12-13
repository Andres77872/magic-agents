"""``data.policy``: per-node timeout, retry and failure handling.

Graphs are version 2 JSON built with build() and run with run_agent(). Fetch
nodes call a loopback HTTP server whose answers each test scripts; no
external service or provider is used.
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
from magic_agents.hooks import RuntimeConfig
from magic_agents.hooks.flow_hooks import FlowHooks
from magic_agents.spec import GraphValidationError
from magic_agents.util.aio import wait_for
from tests.support.openai_wire import OpenAIWire, edge, llm_graph, node, reply

def v2(nodes, edges, **extra):
    return {'schema_version': 2, 'nodes': nodes, 'edges': edges, **extra}


class Outcome(FlowHooks):
    """How the run ended, and which nodes were skipped and why."""

    def __init__(self):
        self.graph = None
        self.bypassed = {}

    async def on_graph_end(self, context):
        self.graph = 'completed'

    async def on_graph_error(self, context, error):
        self.graph = 'failed'

    async def on_node_bypass(self, context, reason):
        self.bypassed[context.node_id] = reason


async def run(spec, *, seconds=10):
    graph = build(copy.deepcopy(spec), message='go')
    outcome = Outcome()

    async def drain():
        return [event async for event in run_agent(graph, hooks=RuntimeConfig(graph_hooks=[outcome]))]

    events = await wait_for(drain(), seconds)
    return graph, events, outcome


def failures(events):
    return [(event['content']['node_id'], event['content'].get('error_code'), event['content'].get('on_error'))
            for event in events if event.get('type') == 'debug' and event['content'].get('error_type')
            and event['content'].get('node_id')]


def execution(events, node_id):
    """The lifecycle record of a node's invocation (HOOK_RESULT), as consumers receive it."""
    return next(event['content']['data']['execution'] for event in events if event.get('type') == 'debug'
                and event['content'].get('event_type') == 'HOOK_RESULT' and event['content']['node_id'] == node_id)


@asynccontextmanager
async def http(*answers, delay=0.0):
    """A loopback server answering GET /x with the given statuses in order (then 200)."""
    calls = []

    async def handle(request):
        calls.append(time.monotonic())
        if delay:
            await asyncio.sleep(delay)
        status = answers[len(calls) - 1] if len(calls) <= len(answers) else 200
        return web.json_response({'call': len(calls)}, status=status)

    app = web.Application()
    app.router.add_get('/x', handle)
    async with TestServer(app) as server:
        yield str(server.make_url('/x')), calls


def fetch_graph(url, policy, *, error_consumer=False):
    """in -> get (fetch) -> show -> out; ``side`` runs beside it: in -> side -> out2."""
    nodes = [
        node('in', 'user_input'),
        node('get', 'fetch', {'url': url, 'policy': policy}),
        node('show', 'parser', {'text': 'got {{ r.call }}'}),
        node('out', 'end', {'output': 'result'}),
        node('side', 'parser', {'text': 'side ran'}),
        node('out2', 'end', {'output': 'side'}),
    ]
    edges = [
        edge('e0', 'in', 'message', 'get', 'input'),
        edge('e1', 'get', 'response', 'show', 'r'),
        edge('e2', 'show', 'text', 'out', 'input'),
        edge('e3', 'in', 'message', 'side', 'm'),
        edge('e4', 'side', 'text', 'out2', 'input'),
    ]
    if error_consumer:
        nodes += [node('why', 'parser', {'text': '{{ e.code }} {{ e.details.http_status }}'}),
                  node('out3', 'end', {'output': 'why'})]
        edges += [edge('e5', 'get', 'error', 'why', 'e'), edge('e6', 'why', 'text', 'out3', 'input')]
    return v2(nodes, edges)


# ── retry ──────────────────────────────────────────────────────────────────

async def test_a_rate_limited_node_is_retried_after_waiting_and_then_succeeds():
    """T-42: two 429 answers, two retries with growing waits, then the node's result."""
    policy = {'retry': {'max_attempts': 3, 'backoff_s': 0.05, 'backoff_multiplier': 2, 'on': ['rate_limit']}}
    async with http(429, 429) as (url, calls):
        graph, events, outcome = await run(fetch_graph(url, policy))

    assert len(calls) == 3
    waits = [later - earlier for earlier, later in zip(calls, calls[1:])]
    assert waits[0] >= 0.05 and waits[1] >= 0.1
    assert graph.nodes['out'].inputs == {'handle_flow_input': 'got 3'}
    assert not failures(events) and outcome.graph == 'completed'
    record = execution(events, 'get')
    assert [(attempt['error']['code'], attempt['error']['details']['http_status']) for attempt in record['attempts']] \
        == [('HTTP_ERROR', 429), ('HTTP_ERROR', 429)]
    assert record['outcome']['status'] == 'success'


async def test_the_last_retryable_failure_fails_the_node_once_attempts_run_out():
    policy = {'retry': {'max_attempts': 2, 'backoff_s': 0, 'on': ['unavailable']}}
    async with http(503, 503, 503) as (url, calls):
        graph, events, outcome = await run(fetch_graph(url, policy))

    assert len(calls) == 2
    assert failures(events) == [('get', 'HTTP_ERROR', None)]
    assert outcome.graph == 'failed' and outcome.bypassed['show'] == 'upstream_error'


@pytest.mark.parametrize('status, on', [(400, ['rate_limit', 'timeout', 'unavailable']), (503, ['rate_limit'])])
async def test_a_failure_the_retry_does_not_list_is_not_repeated(status, on):
    """400 is not retryable at its source; 503 is, but only rate limits are listed."""
    async with http(status) as (url, calls):
        _, events, outcome = await run(fetch_graph(url, {'retry': {'max_attempts': 3, 'backoff_s': 0, 'on': on}}))

    assert len(calls) == 1
    assert failures(events) == [('get', 'HTTP_ERROR', None)] and outcome.graph == 'failed'


async def test_statuses_name_the_http_failures_a_retry_repeats():
    """With statuses, an HTTP failure is retried only when its status is listed: 503 is, 500 is not."""
    policy = {'retry': {'max_attempts': 3, 'backoff_s': 0, 'statuses': [429, 503], 'on': []}}
    async with http(503, 429) as (url, calls):
        graph, events, outcome = await run(fetch_graph(url, policy))
    assert len(calls) == 3 and graph.nodes['out'].inputs == {'handle_flow_input': 'got 3'}
    assert outcome.graph == 'completed'
    async with http(500) as (url, calls):
        _, events, outcome = await run(fetch_graph(url, policy))
    assert len(calls) == 1 and failures(events) == [('get', 'HTTP_ERROR', None)]


async def test_statuses_leave_other_failures_to_their_class():
    """A timeout is not an HTTP status: it is retried when on lists timeout."""
    policy = {'timeout': 0.2, 'retry': {'max_attempts': 2, 'backoff_s': 0, 'statuses': [503], 'on': ['timeout']}}
    async with http(delay=5) as (url, calls):
        _, events, _ = await run(fetch_graph(url, policy))
    assert len(calls) == 2


# A model whose provider client makes one attempt (magic-llm's own retries off),
# so each node attempt is one request.
ONE_ATTEMPT = {'api_key': 'test-only', 'retries': 1}


def provider_error(status):
    from magic_llm.util.http import HttpError
    return HttpError('provider failed', status_code=status, response_content=b'{"error": {"message": "the prompt"}}')


async def test_an_llm_rate_limited_by_its_provider_is_retried_by_its_policy(monkeypatch):
    wire = OpenAIWire(provider_error(429), reply('fine')).install(monkeypatch)
    policy = {'retry': {'max_attempts': 2, 'backoff_s': 0, 'on': ['rate_limit']}}
    graph, events, outcome = await run(llm_graph({'stream': False, 'policy': policy}, api_info=ONE_ATTEMPT))

    assert len(wire.requests) == 2
    assert not failures(events) and outcome.graph == 'completed'
    (attempt,) = execution(events, 'llm')['attempts']
    assert attempt['error']['code'] == 'PROVIDER_RATE_LIMITED' and attempt['error']['retryable'] is True
    assert attempt['error']['details'] == {'exception_type': 'ProviderGenerationError', 'retry_class': 'rate_limit',
                                           'status_code': 429}
    assert 'the prompt' not in attempt['error']['message']


@pytest.mark.parametrize('status, code', [(503, 'PROVIDER_UNAVAILABLE'), (400, 'PROVIDER_UNAVAILABLE')])
async def test_an_llm_provider_failure_the_retry_does_not_list_is_not_repeated(monkeypatch, status, code):
    """503 is retryable (unavailable) but only rate limits are listed; 400 is not retryable at its source."""
    wire = OpenAIWire(provider_error(status), reply('fine')).install(monkeypatch)
    policy = {'retry': {'max_attempts': 3, 'backoff_s': 0, 'on': ['rate_limit']}}
    _, events, outcome = await run(llm_graph({'stream': False, 'policy': policy}, api_info=ONE_ATTEMPT))

    assert len(wire.requests) == 1
    assert failures(events) == [('llm', code, None)] and outcome.graph == 'failed'


async def test_an_llm_provider_failure_carries_its_code_without_a_policy(monkeypatch):
    OpenAIWire(provider_error(429)).install(monkeypatch)
    _, events, outcome = await run(llm_graph({'stream': False}, api_info=ONE_ATTEMPT))
    assert failures(events) == [('llm', 'PROVIDER_RATE_LIMITED', None)] and outcome.graph == 'failed'


# ── timeout ────────────────────────────────────────────────────────────────

async def test_a_node_past_its_timeout_fails_with_node_timeout():
    async with http(delay=5) as (url, calls):
        started = time.monotonic()
        _, events, outcome = await run(fetch_graph(url, {'timeout': 0.2}))
        elapsed = time.monotonic() - started

    assert elapsed < 3
    assert failures(events) == [('get', 'NODE_TIMEOUT', None)]
    assert outcome.graph == 'failed' and outcome.bypassed['show'] == 'upstream_error'


async def test_each_attempt_gets_the_whole_timeout_and_timeouts_retry_when_listed():
    policy = {'timeout': 0.2, 'retry': {'max_attempts': 2, 'backoff_s': 0, 'on': ['timeout']}}
    async with http(delay=5) as (url, calls):
        _, events, _ = await run(fetch_graph(url, policy))

    assert len(calls) == 2
    assert failures(events) == [('get', 'NODE_TIMEOUT', None)]
    record = execution(events, 'get')
    assert record['attempts'][0]['error'] == {
        'code': 'NODE_TIMEOUT', 'message': "Node 'get' did not finish within its policy timeout of 0.2 s",
        'retryable': True, 'details': {'timeout_s': 0.2}}


# ── on_error ───────────────────────────────────────────────────────────────

async def test_a_skipped_failure_releases_its_consumers_and_the_run_completes():
    """T-41: on_error skip. The node's consumers are skipped, the rest of the graph finishes."""
    async with http(500) as (url, _):
        graph, events, outcome = await run(fetch_graph(url, {'on_error': 'skip'}))

    assert failures(events) == [('get', 'HTTP_ERROR', 'skip')]
    assert outcome.bypassed == {'show': 'not_ready', 'out': 'not_ready'}
    assert graph.nodes['out2'].inputs == {'handle_flow_input': 'side ran'}
    assert outcome.graph == 'completed'


async def test_a_fallback_is_delivered_on_the_named_outputs_instead_of_the_failure():
    policy = {'on_error': {'fallback': {'response': {'call': 'none'}}}}
    async with http(500) as (url, _):
        graph, events, outcome = await run(fetch_graph(url, policy))

    assert graph.nodes['out'].inputs == {'handle_flow_input': 'got none'}
    assert not failures(events) and outcome.graph == 'completed'
    record = execution(events, 'get')
    assert record['original_outcome']['error']['code'] == 'HTTP_ERROR' and record['recovered'] is True
    assert record['policy'] == {'on_error': 'fallback'}


async def test_an_onerror_hook_answers_before_the_policy_fallback():
    """The policy is the default for failures the authored onError Hooks leave failed."""
    async with http(500) as (url, _):
        spec = fetch_graph(url, {'on_error': {'fallback': {'response': {'call': 'policy'}}}})
        spec['nodes'].append(node('recover', 'hook', {
            'lifecycle_event': 'onError', 'target_node_ids': ['get'], 'failure_policy': 'fail',
            'function_template': (
                'def recover(context, chat_log):\n'
                '    return {"action": "outcome", "outcome": {"status": "success", '
                '"content": {"handle_fetch_output": {"call": "hook"}}}}\n')}))
        graph, events, _ = await run(spec)

    assert graph.nodes['out'].inputs == {'handle_flow_input': 'got hook'}
    assert 'policy' not in execution(events, 'get')


async def test_a_routed_failure_goes_out_of_the_error_port_and_releases_the_other_outputs():
    async with http(503) as (url, _):
        graph, events, outcome = await run(fetch_graph(url, {'on_error': 'route'}, error_consumer=True))

    assert graph.nodes['out3'].inputs == {'handle_flow_input': 'HTTP_ERROR 503'}
    assert outcome.bypassed == {'show': 'not_ready', 'out': 'not_ready'}
    assert not failures(events) and outcome.graph == 'completed'


async def test_a_node_that_routes_errors_releases_the_error_consumers_when_it_succeeds():
    async with http() as (url, _):
        graph, events, outcome = await run(fetch_graph(url, {'on_error': 'route'}, error_consumer=True))

    assert graph.nodes['out'].inputs == {'handle_flow_input': 'got 1'}
    assert outcome.bypassed == {'why': 'not_ready', 'out3': 'not_ready'}
    assert outcome.graph == 'completed'


# ── validation ─────────────────────────────────────────────────────────────

def codes(spec):
    with pytest.raises(GraphValidationError) as refused:
        build(spec, message='go')
    return [(error['code'], error.get('node_id')) for error in refused.value.errors]


def test_nodes_that_run_no_operation_of_their_own_refuse_a_policy():
    spec = v2([node('in', 'user_input'), node('loop', 'loop', {'policy': {'timeout': 5}}),
               node('tool', 'fetch', {'url': 'https://example.com', 'tool_mode': True, 'policy': {'timeout': 5}})],
              [edge('e0', 'in', 'message', 'loop', 'list')])
    assert codes(spec) == [('POLICY_UNSUPPORTED', 'loop'), ('POLICY_UNSUPPORTED', 'tool')]


def test_a_policy_is_validated_by_its_shape_and_against_the_node_ports():
    spec = fetch_graph('https://example.com', {'on_error': {'fallback': {'nope': 1}}})
    assert codes(spec) == [('POLICY_FALLBACK_PORT', 'get')]
    spec = fetch_graph('https://example.com', {'retry': {'max_attempts': 1}})
    assert codes(spec) == [('INVALID_DATA', 'get')]
    # A retry with nothing to retry, or a status that is not one.
    for retry in ({'max_attempts': 2, 'on': []}, {'max_attempts': 2, 'statuses': [600]},
                  {'max_attempts': 2, 'statuses': []}):
        assert codes(fetch_graph('https://example.com', {'retry': retry})) == [('INVALID_DATA', 'get')]
    # The error port exists only when the policy routes errors.
    spec = fetch_graph('https://example.com', {'timeout': 5}, error_consumer=True)
    assert codes(spec) == [('UNKNOWN_PORT', 'get')]


# ── runs that repeat work only through their own controls ──────────────────

async def test_a_coordinated_run_refuses_a_retry_policy_before_any_node_runs(monkeypatch):
    from magic_agents.coordination.service import CoordinationError
    from tests.execution.loop.test_loop_scheduling import coordinated

    spec = coordinated(participant_in_body=False)
    next(item for item in spec['nodes'] if item['id'] == 'each')['data']['policy'] = {
        'retry': {'max_attempts': 2}}
    graph = build(spec, message='Hello')
    started = []
    from magic_agents.node_system.NodeParser import NodeParser
    monkeypatch.setattr(NodeParser, 'process', lambda self, chat_log: started.append(self.node_id))
    with pytest.raises(CoordinationError) as refused:
        await wait_for(_drain(run_agent(graph)), 10)
    assert refused.value.code == 'unsupported_coordination_capability'
    assert "'each' has a retry policy" in str(refused.value)
    assert started == []


async def _drain(source):
    return [event async for event in source]
