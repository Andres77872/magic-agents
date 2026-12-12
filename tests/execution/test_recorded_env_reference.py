"""A recorded run keeps a named input's env reference (``{{env.NAME}}`` in its
``default``) as the placeholder text it is: the fetch that receives it still
resolves it, and the run record never holds the env value.

Built with build() and run with run_agent() under durable recording
(MemoryExecutionStore), against a loopback aiohttp server.
"""
from __future__ import annotations

import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from tests.execution.interrupts.support import start

pytestmark = pytest.mark.asyncio


def node(node_id, node_type, data=None):
    return {'id': node_id, 'type': node_type, 'data': data or {}}


def edge(edge_id, source, source_port, target, target_port):
    return {'id': edge_id, 'source': source, 'sourceHandle': source_port, 'target': target, 'targetHandle': target_port}


async def test_a_recorded_run_sends_the_env_value_and_records_only_the_reference(monkeypatch):
    monkeypatch.setenv('RECORDED_FETCH_TEST_KEY', 'key-from-env')
    keys = []

    async def hit(request):
        keys.append(request.headers.get('X-Key'))
        return web.json_response({'ok': True})

    app = web.Application()
    app.router.add_get('/hit', hit)
    server = TestServer(app)
    await server.start_server()
    try:
        spec = {'schema_version': 2, 'nodes': [
            node('in', 'user_input'),
            node('headers', 'user_input', {'input': 'headers', 'port': 'JSON',
                                           'default': {'X-Key': '{{env.RECORDED_FETCH_TEST_KEY}}'}}),
            node('address', 'parser', {'text': str(server.make_url('/hit'))}),
            node('send', 'fetch', {'method': 'GET'}),
            node('out', 'end', {'output': 'result'}),
        ], 'edges': [
            edge('a', 'in', 'message', 'address', 'trigger'),
            edge('b', 'address', 'text', 'send', 'url'),
            edge('c', 'headers', 'value', 'send', 'headers'),
            edge('d', 'send', 'response', 'out', 'input'),
        ]}
        built, events, record = await start(spec)
    finally:
        await server.close()
    assert events[-1]['type'] == 'run.completed', events[-1]
    assert keys == ['key-from-env']
    assert built.nodes['out'].inputs['handle_flow_input'] == {'ok': True}
    kept = json.dumps(record)
    assert 'key-from-env' not in kept and '{{env.RECORDED_FETCH_TEST_KEY}}' in kept
