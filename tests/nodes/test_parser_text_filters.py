"""The text filters a parser template has besides Jinja's own: ``sha256``,
``urlsplit``, ``urlquote``, ``urlunquote``, ``tojson`` with its
``sort_keys`` / ``ensure_ascii`` options and ``fromjson`` with its fallback.

Built with build() and run with run_agent().
"""
from __future__ import annotations

import copy
import hashlib
import json

import pytest

from magic_agents import run_agent
from magic_agents.agt_flow import build

pytestmark = pytest.mark.asyncio


def graph(text, port='TEXT'):
    return {'schema_version': 2, 'nodes': [
        {'id': 'in', 'type': 'user_input', 'data': {'input': 'v', 'port': port}},
        {'id': 'p', 'type': 'parser', 'data': {'text': text}},
        {'id': 'out', 'type': 'end', 'data': {'output': 'text'}},
    ], 'edges': [
        {'id': 'a', 'source': 'in', 'sourceHandle': 'value', 'target': 'p', 'targetHandle': 'v'},
        {'id': 'b', 'source': 'p', 'sourceHandle': 'text', 'target': 'out', 'targetHandle': 'input'},
    ]}


async def rendered(text, value, port='TEXT'):
    built = build(copy.deepcopy(graph(text, port)), inputs={'v': value})
    events = [event async for event in run_agent(built)]
    assert not [event for event in events if event.get('type') == 'debug'
                and isinstance(event.get('content'), dict) and event['content'].get('error_type')]
    return built.nodes['out'].inputs['handle_flow_input']


async def test_sha256_is_the_hex_digest_of_the_utf8_text():
    assert await rendered('{{ v | sha256 }}', 'ünï') == hashlib.sha256('ünï'.encode()).hexdigest()


async def test_urlsplit_gives_the_parts_of_a_url():
    text = '{% set u = v | urlsplit %}{{ [u.scheme, u.netloc, u.hostname, u.port, u.path, u.query, u.fragment] | tojson }}'
    assert json.loads(await rendered(text, 'https://Example.COM.:8443/a/b?x=1#top')) == [
        'https', 'Example.COM.:8443', 'example.com.', 8443, '/a/b', 'x=1', 'top']


async def test_urlsplit_of_a_url_without_a_port_or_that_cannot_be_split():
    text = '{{ [(v | urlsplit).port, ("http://[::1" | urlsplit), ("http://host:port/" | urlsplit)] | tojson }}'
    assert json.loads(await rendered(text, 'http://example.com/')) == [None, None, None]


async def test_tojson_sorts_keys_and_keeps_non_ascii_text_when_asked():
    value = {'b': 'ünï', 'a': [1, {'d': None, 'c': True}]}
    assert await rendered('{{ v | tojson(sort_keys=true, ensure_ascii=false) }}', value, port='JSON') == \
        json.dumps(value, sort_keys=True, ensure_ascii=False)
    assert await rendered('{{ v | tojson }}', value, port='JSON') == json.dumps(value)


async def test_urlunquote_decodes_percent_escapes_and_urlquote_encodes_all_but_the_safe_characters():
    assert await rendered('{{ v | urlunquote }}', '/a%20b/%C3%BC%2F%zz') == '/a b/ü/%zz'
    assert await rendered('{{ v | urlquote }}', '/a b/ü?x=1&y') == '/a%20b/%C3%BC%3Fx%3D1%26y'
    assert await rendered("{{ v | urlquote('/%:@') }}", '/a b/100%/u@h:1') == '/a%20b/100%/u@h:1'
    assert await rendered("{{ v | urlquote('') }}", 'a/b c') == 'a%2Fb%20c'


async def test_fromjson_gives_its_fallback_for_text_that_is_not_json_and_fails_without_one():
    text = '{{ [v | fromjson(none), "[1, 2]" | fromjson(none), "nope" | fromjson("x")] | tojson }}'
    assert json.loads(await rendered(text, '{"detail": "bad prompt"}')) == [{'detail': 'bad prompt'}, [1, 2], 'x']
    assert json.loads(await rendered('{{ v | fromjson(none) | tojson }}', 'Internal Server Error')) is None

    built = build(copy.deepcopy(graph('{{ v | fromjson }}')), inputs={'v': 'Internal Server Error'})
    events = [event async for event in run_agent(built)]
    assert [event for event in events if event.get('type') == 'debug' and isinstance(event.get('content'), dict)
            and event['content'].get('error_type')]
