"""A fetch node's ``headers`` input is a context input: headers (an API key from a
named input, for example) never make a request on their own. A fetch whose other
inputs came from a route that was not taken sends nothing.

Built with build() and run with run_agent() against a loopback aiohttp server.
"""
from __future__ import annotations

import copy

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from magic_agents import run_agent
from magic_agents.agt_flow import build

pytestmark = pytest.mark.asyncio


def node(node_id, node_type, data=None):
    return {'id': node_id, 'type': node_type, 'data': data or {}}


def edge(edge_id, source, source_port, target, target_port):
    return {'id': edge_id, 'source': source, 'sourceHandle': source_port, 'target': target, 'targetHandle': target_port}


def guarded_fetch(base):
    """Fetch {base}/hit only when the message is "go"; its headers come from a named input."""
    return {'schema_version': 2, 'nodes': [
        node('in', 'user_input'),
        node('headers', 'user_input', {'input': 'headers', 'port': 'JSON', 'default': {'X-Key': 'local'}}),
        node('gate', 'conditional', {'condition': "{{ 'go' if value == 'go' else 'stop' }}",
                                     'output_handles': ['go', 'stop']}),
        node('address', 'parser', {'text': f'{base}/hit'}),
        node('send', 'fetch', {'method': 'GET'}),
        node('stopped', 'parser', {'text': 'stopped'}),
        node('out', 'end', {'output': 'result'}),
    ], 'edges': [
        edge('a', 'in', 'message', 'gate', 'input'),
        edge('b', 'gate', 'go', 'address', 'route'),
        edge('c', 'address', 'text', 'send', 'url'),
        edge('d', 'headers', 'value', 'send', 'headers'),
        edge('e', 'gate', 'stop', 'stopped', 'route'),
        edge('f', 'send', 'response', 'out', 'input'),
        edge('g', 'stopped', 'text', 'out', 'input'),
    ]}


async def run(base, message):
    built = build(copy.deepcopy(guarded_fetch(base)), message=message)
    events = [event async for event in run_agent(built)]
    errors = [event for event in events if event.get('type') == 'debug'
              and isinstance(event.get('content'), dict) and event['content'].get('error_type')]
    return built.nodes['out'].inputs.get('handle_flow_input'), errors


async def test_headers_alone_never_send_a_request():
    hits = []

    async def hit(request):
        hits.append(request.headers.get('X-Key'))
        return web.json_response({'hit': True})

    app = web.Application()
    app.router.add_get('/hit', hit)
    server = TestServer(app)
    await server.start_server()
    try:
        base = str(server.make_url('/')).rstrip('/')
        assert await run(base, 'stop') == ('stopped', [])
        assert hits == []
        assert await run(base, 'go') == ({'hit': True}, [])
        assert hits == ['local']
    finally:
        await server.close()
