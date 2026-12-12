"""The standard library of custom nodes (``library/nodes``): every entry is a
version 2 graph with metadata and a declared interface, built from primitive
nodes, and runs by reference through a ``DirectoryGraphResolver``, once as a
node of a parent graph and once as an llm tool.

Models are a real MagicLLM ``openai`` client with a scripted HTTP client
(``OpenAIWire``); HTTP endpoints are a loopback aiohttp server.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re

import pytest

from magic_agents.registry import get_definition
from magic_agents.spec import graph_interface, validate_spec
from tests.library.helpers import (ENTRIES, LIBRARY, PAGE_TEXT, PNG, ROLES, as_node, as_tool, contents, delivered,
                                   http_server, offered, tool_results)
from tests.support.openai_wire import OpenAIWire, call, chunks, edge, failures, node, reply, run, stream_call

pytestmark = pytest.mark.asyncio


# ── the entries ──────────────────────────────────────────────────────────


async def test_the_library_holds_the_documented_entries():
    assert LIBRARY.ids == ENTRIES == ['a2a_call', 'agent_loop', 'ask_when_missing', 'compact_history',
                                      'file_upload', 'guardrail_llm', 'http_request', 'image_edit_hosted',
                                      'image_generate', 'image_generate_hosted', 'image_generate_queue', 'judge',
                                      'page_read', 'retrieve', 'serp_search', 'web_read', 'web_scrape',
                                      'web_search']


async def test_the_package_resolves_the_library_by_reference():
    from magic_agents.library import standard_library
    assert standard_library().ids == ENTRIES
    assert standard_library()('serp_search') == LIBRARY('serp_search')


@pytest.mark.parametrize('ref', ENTRIES)
async def test_an_entry_is_a_valid_custom_node_of_primitive_nodes(ref):
    graph = LIBRARY(ref)
    interface = graph_interface(graph)

    assert validate_spec(graph) == []
    assert graph['metadata']['id'] == ref and LIBRARY.path(ref).stem == ref
    assert graph['metadata']['title'] and graph['metadata']['description']
    assert interface['chat_input'] is None and interface['inputs'] and interface['outputs']
    assert all(entry['description'] for entry in interface['inputs'])
    # Primitives only: no node of an entry runs another graph.
    assert [n['type'] for n in graph['nodes'] if n['type'] == 'inner'] == []
    assert all(get_definition(n['type']) is not None for n in graph['nodes'])


async def test_the_interface_of_a_graph_using_the_library_reports_its_refs_and_roles():
    spec = as_node('agent_loop', {'message': 'TEXT'}, ('reply',),
                   extra_nodes=[node('reader', 'inner', {'ref': 'web_read', 'tool_mode': True})],
                   extra_edges=[edge('equip', 'reader', 'tool', 'custom', 'tools')])
    interface = graph_interface(spec, graphs=LIBRARY)
    assert interface['refs'] == [{'ref': 'agent_loop', 'revision': None, 'nodes': ['custom']},
                                 {'ref': 'web_read', 'revision': None, 'nodes': ['reader']}]
    assert interface['client_roles'] == [{'role': 'agent', 'nodes': ['custom/model']}]


# ── agent_loop ───────────────────────────────────────────────────────────


async def test_agent_loop_as_a_node_calls_every_tool_connected_to_its_tools_input(monkeypatch):
    async with http_server() as (base, seen):
        wire = OpenAIWire(
            chunks({'tool_calls': [stream_call(0, 'c1', 'web_read', {'url': f'{base}/page'}),
                                   stream_call(1, 'c2', 'http_request', {'url': f'{base}/echo', 'method': 'POST',
                                                                         'body': {'ping': 1}})]}),
            chunks({'content': 'Cats sleep, '}, {'content': 'dogs bark.'}),
        ).install(monkeypatch)
        spec = as_node('agent_loop', {'message': 'TEXT', 'system': 'TEXT'}, ('reply',), extra_nodes=[
            node('reader', 'inner', {'ref': 'web_read', 'tool_mode': True}),
            node('http', 'inner', {'ref': 'http_request', 'tool_mode': True}),
        ], extra_edges=[edge('t1', 'reader', 'tool', 'custom', 'tools'), edge('t2', 'http', 'tool', 'custom', 'tools')])
        built, events = await run(spec, graphs=LIBRARY, clients=ROLES,
                                  inputs={'message': 'What do cats do?', 'system': 'Be brief.'})

    assert failures(events) == []
    assert delivered(built, 'out-reply') == 'Cats sleep, dogs bark.'
    first, second = wire.requests
    assert first['model'] == 'agent-model'
    # The connected tools and nothing else; the system input is the system message.
    assert {tool['function']['name'] for tool in first['tools']} == {'web_read', 'http_request'}
    assert first['messages'][-1] == {'role': 'user', 'content': 'What do cats do?'}
    assert first['messages'][0] == {'role': 'system', 'content': 'Be brief.'}
    assert tool_results(second) == [PAGE_TEXT, {'method': 'POST', 'body': {'ping': 1}}]
    assert seen == [{'method': 'POST', 'body': {'ping': 1}}]
    # Its stream output is not connected: the agent's text is not part of the run's stream.
    assert contents(events) == []


async def test_agent_loop_as_a_tool_runs_a_sub_agent_on_the_agent_role(monkeypatch):
    wire = OpenAIWire(
        reply(None, calls=[call('c1', 'agent_loop', {'message': 'Plan a trip.'})]),
        chunks({'content': 'Go to '}, {'content': 'Rome.'}),
        reply('The sub-agent says: Go to Rome.'),
    ).install(monkeypatch)
    built, events = await run(as_tool('agent_loop'), graphs=LIBRARY, clients=ROLES)

    assert failures(events) == []
    parent, child, final = wire.requests
    assert offered(parent, 'agent_loop')['function'] == {
        'name': 'agent_loop',
        'description': LIBRARY('agent_loop')['metadata']['description'],
        'parameters': {'type': 'object', 'additionalProperties': False, 'required': ['message'], 'properties': {
            'message': {'type': 'string', 'description': 'The task or question to answer. Empty text to continue a '
                                                         'conversation that ends with tool results.'},
            'system': {'type': 'string', 'description': 'Instructions for the agent (its system prompt). Optional.'},
        }}}
    assert (parent['model'], child['model'], final['model']) == ('parent', 'agent-model', 'parent')
    assert child['messages'][-1] == {'role': 'user', 'content': 'Plan a trip.'}
    # Two named outputs: the tool result is an object of them (no call is pending).
    assert tool_results(final) == [{'reply': 'Go to Rome.', 'tool_calls': []}]
    assert delivered(built, 'out') == 'The sub-agent says: Go to Rome.'


ASK_USER = {'type': 'function', 'function': {'name': 'ask_user', 'description': 'Ask the person.',
                                              'parameters': {'type': 'object', 'properties': {'q': {'type': 'string'}}}}}


def conversational_agent() -> dict:
    """agent_loop as a node of a chat graph: the chat input's message and history, a caller-run tool."""
    spec = as_node('agent_loop', {}, ('reply', 'tool_calls'), extra_nodes=[
        node('in', 'user_input'), node('ask', 'node_tool', {'tool': ASK_USER})], extra_edges=[
        edge('feed', 'in', 'message', 'custom', 'message'), edge('converse', 'in', 'history', 'custom', 'history'),
        edge('equip', 'ask', 'tool', 'custom', 'tools')])
    return spec


async def test_agent_loop_as_a_node_takes_the_conversation_on_its_history_input(monkeypatch):
    wire = OpenAIWire(chunks({'content': 'Yes, Rome.'})).install(monkeypatch)
    history = [{'role': 'user', 'content': 'Plan a trip.'}, {'role': 'assistant', 'content': 'Where to?'}]
    built, events = await run(conversational_agent(), message='Rome?', history_messages=history, graphs=LIBRARY,
                              clients=ROLES)

    assert failures(events) == []
    assert [(m['role'], m['content']) for m in wire.requests[0]['messages'] if m['role'] != 'system'] == [
        ('user', 'Plan a trip.'), ('assistant', 'Where to?'), ('user', 'Rome?')]
    assert delivered(built, 'out-reply') == 'Yes, Rome.'
    assert delivered(built, 'out-tool_calls')['tool_calls'] == []


async def test_agent_loop_returns_a_caller_run_call_and_continues_from_its_result(monkeypatch):
    OpenAIWire(chunks({'tool_calls': [stream_call(0, 'c1', 'ask_user', {'q': 'Which city?'})]})).install(monkeypatch)
    first, events = await run(conversational_agent(), message='Plan a trip.', graphs=LIBRARY, clients=ROLES)
    assert failures(events) == []
    pending = delivered(first, 'out-tool_calls')
    assert [item['id'] for item in pending['tool_calls']] == ['c1']

    history = [{'role': 'user', 'content': 'Plan a trip.'}, *pending['messages'],
               {'role': 'tool', 'tool_call_id': 'c1', 'content': 'Rome.'}]
    wire = OpenAIWire(chunks({'content': 'Rome it is.'})).install(monkeypatch)
    second, events = await run(conversational_agent(), message=None, history_messages=history, graphs=LIBRARY,
                               clients=ROLES)

    assert failures(events) == []
    assert [(m['role'], m.get('tool_call_id')) for m in wire.requests[0]['messages'] if m['role'] != 'system'] == [
        ('user', None), ('assistant', None), ('tool', 'c1')]
    assert delivered(second, 'out-reply') == 'Rome it is.'


# ── judge and guardrail_llm (structured output) ─────────────────────────


VERDICT = {'pass': False, 'score': 0.25, 'reason': 'It names no source.'}
DECISION = {'allowed': False, 'violations': ['no personal data'], 'reason': 'It contains a phone number.'}


def structured_request(request) -> dict:
    return request['response_format']['json_schema']


async def test_judge_as_a_node_returns_the_validated_verdict(monkeypatch):
    wire = OpenAIWire(reply(json.dumps(VERDICT))).install(monkeypatch)
    built, events = await run(as_node('judge', {'candidate': 'TEXT', 'criteria': 'TEXT'}, ('verdict',)),
                              graphs=LIBRARY, clients=ROLES,
                              inputs={'candidate': 'Paris is in France.', 'criteria': 'Cite a source.'})

    assert failures(events) == []
    assert delivered(built, 'out-verdict') == VERDICT
    (request,) = wire.requests
    assert request['model'] == 'judge-model'
    assert structured_request(request)['name'] == 'verdict'
    assert request['messages'][-1] == {'role': 'user',
                                       'content': 'Criteria:\nCite a source.\n\nCandidate:\nParis is in France.'}


async def test_judge_as_a_tool_returns_the_verdict_object(monkeypatch):
    wire = OpenAIWire(
        reply(None, calls=[call('c1', 'judge', {'candidate': 'Paris is in France.', 'criteria': 'Cite a source.'})]),
        reply(json.dumps(VERDICT)),
        reply('It fails.'),
    ).install(monkeypatch)
    built, events = await run(as_tool('judge'), graphs=LIBRARY, clients=ROLES)

    assert failures(events) == []
    assert offered(wire.requests[0], 'judge')['function']['parameters']['required'] == ['candidate', 'criteria']
    assert tool_results(wire.requests[2]) == [VERDICT]
    assert delivered(built, 'out') == 'It fails.'


async def test_guardrail_llm_as_a_node_returns_the_decision(monkeypatch):
    wire = OpenAIWire(reply(json.dumps(DECISION))).install(monkeypatch)
    built, events = await run(as_node('guardrail_llm', {'text': 'TEXT', 'policy': 'TEXT'}, ('decision',)),
                              graphs=LIBRARY, clients=ROLES,
                              inputs={'text': 'Call me at 555-0100.', 'policy': 'No personal data.'})

    assert failures(events) == []
    assert delivered(built, 'out-decision') == DECISION
    (request,) = wire.requests
    assert request['model'] == 'guardrail-model'
    assert structured_request(request)['name'] == 'decision'
    assert request['messages'][-1]['content'] == 'Policy:\nNo personal data.\n\nText to check:\nCall me at 555-0100.'


async def test_guardrail_llm_as_a_tool_returns_the_decision_object(monkeypatch):
    wire = OpenAIWire(
        reply(None, calls=[call('c1', 'guardrail_llm', {'text': 'Call me at 555-0100.', 'policy': 'No personal data.'})]),
        reply(json.dumps(DECISION)),
        reply('Blocked.'),
    ).install(monkeypatch)
    built, events = await run(as_tool('guardrail_llm'), graphs=LIBRARY, clients=ROLES)

    assert failures(events) == []
    assert tool_results(wire.requests[2]) == [DECISION]
    assert delivered(built, 'out') == 'Blocked.'


# ── compact_history ──────────────────────────────────────────────────────


HISTORY = [
    {'role': 'user', 'content': 'My cat is Tom.'},
    {'role': 'assistant', 'content': 'Noted: Tom.'},
    {'role': 'user', 'content': [{'type': 'text', 'text': 'He is 3.'}]},
]
TRANSCRIPT = ('user: My cat is Tom.\nassistant: Noted: Tom.\n'
              'user: [{"type": "text", "text": "He is 3."}]\n')


async def test_compact_history_as_a_node_summarizes_a_transcript_of_the_messages(monkeypatch):
    wire = OpenAIWire(reply('The cat Tom is 3.')).install(monkeypatch)
    built, events = await run(as_node('compact_history', {'messages': 'MESSAGES'}, ('summary',)),
                              graphs=LIBRARY, clients=ROLES, inputs={'messages': HISTORY})

    assert failures(events) == []
    assert delivered(built, 'out-summary') == 'The cat Tom is 3.'
    (request,) = wire.requests
    assert request['model'] == 'summarizer-model'
    assert request['messages'][0]['role'] == 'system'
    assert request['messages'][0]['content'].startswith('Summarize the conversation below')
    assert request['messages'][-1] == {'role': 'user', 'content': TRANSCRIPT}


async def test_compact_history_as_a_tool_takes_the_messages_as_an_argument(monkeypatch):
    wire = OpenAIWire(
        reply(None, calls=[call('c1', 'compact_history', {'messages': HISTORY, 'instructions': 'One line.'})]),
        reply('Tom, 3.'),
        reply('Compacted.'),
    ).install(monkeypatch)
    built, events = await run(as_tool('compact_history'), graphs=LIBRARY, clients=ROLES)

    assert failures(events) == []
    parameters = offered(wire.requests[0], 'compact_history')['function']['parameters']
    assert parameters['properties']['messages']['type'] == 'array' and parameters['required'] == ['messages']
    child = wire.requests[1]
    assert child['messages'][0] == {'role': 'system', 'content': 'One line.'}
    assert child['messages'][-1]['content'] == TRANSCRIPT
    assert tool_results(wire.requests[2]) == ['Tom, 3.']


# ── web_read, web_search, http_request (loopback HTTP) ──────────────────


async def test_web_read_as_a_node_returns_the_visible_text_of_a_page(monkeypatch):
    async with http_server() as (base, _):
        built, events = await run(as_node('web_read', {'url': 'TEXT'}, ('text',)), graphs=LIBRARY,
                                  inputs={'url': f'{base}/page'})
    assert failures(events) == []
    assert delivered(built, 'out-text') == PAGE_TEXT


async def test_web_read_as_a_tool_gives_the_model_the_page_text(monkeypatch):
    async with http_server() as (base, _):
        wire = OpenAIWire(reply(None, calls=[call('c1', 'web_read', {'url': f'{base}/page'})]),
                          reply('Read.')).install(monkeypatch)
        built, events = await run(as_tool('web_read'), graphs=LIBRARY)
    assert failures(events) == []
    assert offered(wire.requests[0], 'web_read')['function']['parameters']['required'] == ['url']
    assert tool_results(wire.requests[1]) == [PAGE_TEXT]


async def test_web_search_as_a_node_sends_the_query_to_the_given_endpoint(monkeypatch):
    async with http_server() as (base, seen):
        built, events = await run(
            as_node('web_search', {'query': 'TEXT', 'endpoint': 'TEXT', 'headers': 'JSON'}, ('results',)),
            graphs=LIBRARY,
            inputs={'query': 'cats & dogs?', 'endpoint': f'{base}/search?lang=en', 'headers': {'X-Key': 'local'}})
    assert failures(events) == []
    assert delivered(built, 'out-results') == {'results': [{'title': 'About cats & dogs?'}]}
    assert seen == [{'q': 'cats & dogs?', 'lang': 'en', 'key': 'local'}]


async def test_web_search_as_a_tool_with_its_endpoint_wired_offers_only_the_query(monkeypatch):
    async with http_server() as (base, seen):
        wire = OpenAIWire(reply(None, calls=[call('c1', 'web_search', {'query': 'cats'})]),
                          reply('Found.')).install(monkeypatch)
        spec = as_tool('web_search', extra_nodes=[
            node('endpoint', 'user_input', {'input': 'search_endpoint', 'port': 'TEXT'}),
            node('headers', 'user_input', {'input': 'search_headers', 'port': 'JSON'}),
        ], extra_edges=[edge('fix-endpoint', 'endpoint', 'value', 'custom', 'endpoint'),
                        edge('fix-headers', 'headers', 'value', 'custom', 'headers')])
        built, events = await run(spec, graphs=LIBRARY, inputs={'search_endpoint': f'{base}/search',
                                                                'search_headers': {'X-Key': 'local'}})
    assert failures(events) == []
    assert offered(wire.requests[0], 'web_search')['function']['parameters'] == {
        'type': 'object', 'additionalProperties': False, 'required': ['query'],
        'properties': {'query': {'type': 'string', 'description': 'What to search for.'}}}
    assert tool_results(wire.requests[1]) == [{'results': [{'title': 'About cats'}]}]
    assert seen == [{'q': 'cats', 'lang': None, 'key': 'local'}]


async def test_web_search_takes_its_key_by_env_reference_in_a_default_of_the_parent(monkeypatch):
    monkeypatch.setenv('LIBRARY_TEST_SEARCH_KEY', 'key-from-env')
    async with http_server() as (base, seen):
        wire = OpenAIWire(reply(None, calls=[call('c1', 'web_search', {'query': 'cats'})]),
                          reply('Found.')).install(monkeypatch)
        spec = as_tool('web_search', extra_nodes=[
            node('endpoint', 'user_input', {'input': 'search_endpoint', 'port': 'TEXT'}),
            node('headers', 'user_input', {'input': 'search_headers', 'port': 'JSON',
                                           'default': {'X-Key': '{{env.LIBRARY_TEST_SEARCH_KEY}}'}}),
        ], extra_edges=[edge('fix-endpoint', 'endpoint', 'value', 'custom', 'endpoint'),
                        edge('fix-headers', 'headers', 'value', 'custom', 'headers')])
        built, events = await run(spec, graphs=LIBRARY, inputs={'search_endpoint': f'{base}/search'})
    assert failures(events) == []
    assert seen == [{'q': 'cats', 'lang': None, 'key': 'key-from-env'}]
    assert 'key-from-env' not in json.dumps(wire.requests)


# ── serp_search (loopback HTTP) ──────────────────────────────────────────

SERP_INPUTS = {'query': 'TEXT', 'max_results': 'JSON', 'provider': 'TEXT', 'serper_endpoint': 'TEXT',
               'serper_headers': 'JSON', 'tavily_endpoint': 'TEXT', 'tavily_headers': 'JSON', 'exa_endpoint': 'TEXT',
               'exa_headers': 'JSON'}
SERP_HEADERS = {'serper': {'X-API-KEY': 'k', 'Content-Type': 'application/json'},
                'tavily': {'Content-Type': 'application/json', 'api-key': 'k'},
                'exa': {'Content-Type': 'application/json', 'x-api-key': 'k'}}
# The provider's JSON body, as the search provider receives it.
SERP_BODIES = {'serper': '{"q": "Fox   news", "num": 4}',
               'tavily': '{"query": "Fox   news", "max_results": 4, "search_depth": "advanced"}',
               'exa': '{"query": "Fox   news", "num_results": 4, "use_autoprompt": true}'}


def serp_inputs(base, provider, answer=None, **extra):
    inputs = {'query': '  Fox   news  ', 'max_results': 4, 'provider': provider}
    for name in SERP_HEADERS:
        inputs[f'{name}_endpoint'] = f'{base}/serp?as={answer or name}'
        inputs[f'{name}_headers'] = SERP_HEADERS[name]
    return {**inputs, **extra}


def serp_result(rank, url, canonical, title, domain, snippet, kind='organic', published=None, result_id=None):
    digest = hashlib.sha256(canonical.encode()).hexdigest() if canonical else None
    return {'result_id': result_id or f'r{rank}-{hashlib.sha256((canonical or url).encode()).hexdigest()[:12]}',
            'title': title, 'url': url, 'canonical_url_hash': digest, 'display_url': domain or url,
            'source_domain': domain, 'snippet': snippet, 'result_type': kind, 'published_at': published}


SERP_EXPECTED = {
    'serper': {'ok': True, 'warnings': ['result_2_missing_url'], 'results': [
        {**serp_result(1, 'https://Example.COM.:443/a?x=1#frag', 'https://example.com/a?x=1', 'Alpha', 'example.com',
                       'first', published='2 days ago'), 'rank': 1},
        {**serp_result(3, 'http://ex.org:8080', 'http://ex.org:8080/', 'ex.org', 'ex.org', 'ünïcode <b>', 'news'),
         'rank': 2},
        {**serp_result(4, 'https://news.site/b', 'https://news.site/b', 'Named', 'news.site', 'c',
                       result_id='custom-id'), 'rank': 3}]},
    'tavily': {'ok': True, 'warnings': [], 'results': [
        {**serp_result(1, 'https://t.example/1', 'https://t.example/1', 'T1', 't.example', 'tavily one'), 'rank': 1},
        {**serp_result(2, 'ftp://files.example/x', None, 'files.example', 'files.example', 'ftp result'),
         'rank': 2}]},
    'exa': {'ok': False, 'error_code': 'BROWSING_QUOTA_EXCEEDED', 'warnings': [], 'results': [
        {**serp_result(1, 'https://e.example/1', 'https://e.example/1', 'E1', 'e.example', 'exa text',
                       published='2025-05-05', result_id='exa-1'), 'rank': 1}]},
}


@pytest.mark.parametrize('provider', ['serper', 'tavily', 'exa'])
async def test_serp_search_sends_the_providers_request_and_normalizes_its_answer(provider):
    async with http_server() as (base, seen):
        built, events = await run(as_node('serp_search', SERP_INPUTS, ('results',)), graphs=LIBRARY,
                                  inputs=serp_inputs(base, provider))
    assert failures(events) == []
    assert seen == [{'method': 'POST', 'body': SERP_BODIES[provider], 'headers': SERP_HEADERS[provider]}]
    text = delivered(built, 'out-results')
    found = json.loads(text)
    assert re.fullmatch('[0-9a-f]{16}', found['search_id'])
    expected = {**SERP_EXPECTED[provider], 'search_id': found['search_id'], 'query': 'Fox   news',
                'normalized_query': 'Fox news'}
    # One JSON text with its keys sorted and its text unescaped.
    assert text == json.dumps(expected, sort_keys=True, ensure_ascii=False)


@pytest.mark.parametrize('answer', ['fail', 'html'])
async def test_serp_search_reports_a_failed_provider_as_a_provider_error(answer):
    async with http_server() as (base, seen):
        built, events = await run(as_node('serp_search', SERP_INPUTS, ('results',)), graphs=LIBRARY,
                                  inputs=serp_inputs(base, 'tavily', answer))
    assert len(seen) == 1
    assert json.loads(delivered(built, 'out-results')) == {
        'ok': False, 'error_code': 'BROWSING_PROVIDER_ERROR', 'message': 'The browsing provider failed.',
        'retryable': False, 'provider': 'tavily'}


@pytest.mark.parametrize('extra', [{'query': '   '}, {'query': 'x' * 501}, {'max_results': 0},
                                   {'max_results': 21}, {'max_results': 2.5}])
async def test_serp_search_refuses_a_request_outside_the_provider_limits_without_sending_it(extra):
    async with http_server() as (base, seen):
        built, events = await run(as_node('serp_search', SERP_INPUTS, ('results',)), graphs=LIBRARY,
                                  inputs=serp_inputs(base, 'serper', **extra))
    assert failures(events) == []
    assert seen == []
    assert delivered(built, 'out-results') == json.dumps({
        'error_code': 'BROWSING_INTERNAL_ERROR', 'message': 'Browsing failed with an internal error.', 'ok': False,
        'retryable': False})


async def test_serp_search_names_a_provider_it_does_not_know():
    async with http_server() as (base, seen):
        built, events = await run(as_node('serp_search', SERP_INPUTS, ('results',)), graphs=LIBRARY,
                                  inputs=serp_inputs(base, 'bing'))
    assert seen == []
    assert json.loads(delivered(built, 'out-results'))['error_code'] == 'BROWSING_PROVIDER_UNSUPPORTED'


async def test_serp_search_as_a_tool_takes_its_key_by_its_own_env_reference(monkeypatch):
    monkeypatch.setenv('SERPER_API_KEY', 'serper-key-from-env')
    parameters = {'type': 'object', 'required': ['query'], 'properties': {
        'query': {'type': 'string', 'description': 'What to look for.'},
        'max_results': {'type': 'integer', 'description': 'How many.'}}}
    async with http_server() as (base, seen):
        wire = OpenAIWire(reply(None, calls=[call('c1', 'search', {
            'query': 'cats', 'max_results': 1, 'serper_endpoint': 'http://elsewhere.invalid/'})]),
            reply('Found.')).install(monkeypatch)
        spec = as_tool('serp_search', extra_nodes=[
            node('endpoint', 'user_input', {'input': 'search_endpoint', 'port': 'TEXT'})],
            extra_edges=[edge('fix-endpoint', 'endpoint', 'value', 'custom', 'serper_endpoint')])
        tool = next(n for n in spec['nodes'] if n['id'] == 'custom')
        tool['data'].update(tool_name='search', tool_description='Search the web.', tool_parameters=parameters)
        built, events = await run(spec, graphs=LIBRARY, inputs={'search_endpoint': f'{base}/serp?as=serper'})
    assert failures(events) == []
    assert offered(wire.requests[0], 'search')['function'] == {
        'name': 'search', 'description': 'Search the web.', 'parameters': parameters}
    # The undeclared serper_endpoint argument changed nothing: the wired endpoint got the request.
    assert seen == [{'method': 'POST', 'body': '{"q": "cats", "num": 1}',
                     'headers': {'X-API-KEY': 'serper-key-from-env', 'Content-Type': 'application/json'}}]
    (result,) = tool_results(wire.requests[1])
    assert json.loads(result)['results'][0]['url'] == 'https://Example.COM.:443/a?x=1#frag'
    assert 'serper-key-from-env' not in json.dumps(wire.requests)


# ── image_generate, retrieve (loopback HTTP) ──────────────────────────────

IMAGE_INPUTS = {'prompt': 'TEXT', 'endpoint': 'TEXT', 'model': 'TEXT', 'parameters': 'JSON', 'headers': 'JSON'}


async def test_image_generate_as_a_node_sends_an_images_request_and_returns_the_image(monkeypatch):
    async with http_server() as (base, seen):
        built, events = await run(
            as_node('image_generate', IMAGE_INPUTS, ('image', 'response')), graphs=LIBRARY,
            inputs={'prompt': 'A "cat" on a mat', 'endpoint': f'{base}/v1/images/generations', 'model': 'img-1',
                    'parameters': {'size': '512x512', 'n': 1}, 'headers': {'Authorization': 'Bearer local'}})
    assert failures(events) == []
    assert seen == [{'images': {'prompt': 'A "cat" on a mat', 'model': 'img-1', 'size': '512x512', 'n': 1},
                     'auth': 'Bearer local'}]
    assert delivered(built, 'out-image') == 'https://images.example/cat.png'
    assert delivered(built, 'out-response')['data'][0]['revised_prompt'] == 'A "cat" on a mat'


@pytest.mark.parametrize(('endpoint', 'parameters', 'image'), [
    ('/v1/images/generations', {'response_format': 'b64_json'}, 'data:image/png;base64,aGVsbG8='),
    ('/v1/images/generations', {'response_format': 'b64_json', 'output_format': 'webp'},
     'data:image/webp;base64,aGVsbG8='),
    ('/fal/flux', {}, 'https://fal.example/cat.png'),
])
async def test_image_generate_reads_a_base64_answer_and_an_images_list(monkeypatch, endpoint, parameters, image):
    async with http_server() as (base, seen):
        built, events = await run(
            as_node('image_generate', {'prompt': 'TEXT', 'endpoint': 'TEXT', 'parameters': 'JSON'}, ('image',)),
            graphs=LIBRARY, inputs={'prompt': 'cat', 'endpoint': base + endpoint, 'parameters': parameters})
    assert failures(events) == []
    assert delivered(built, 'out-image') == image
    # No model input: the body has none.
    assert 'model' not in next(iter(seen[0].values()))


async def test_image_generate_as_a_tool_with_its_endpoint_wired_offers_the_prompt(monkeypatch):
    async with http_server() as (base, seen):
        wire = OpenAIWire(reply(None, calls=[call('c1', 'image_generate', {'prompt': 'a cat'})]),
                          reply('Here it is.')).install(monkeypatch)
        spec = as_tool('image_generate', extra_nodes=[
            node('endpoint', 'user_input', {'input': 'image_endpoint', 'port': 'TEXT'}),
            node('image-model', 'user_input', {'input': 'image_model', 'port': 'TEXT'}),
            node('headers', 'user_input', {'input': 'image_headers', 'port': 'JSON'}),
        ], extra_edges=[edge('fix-endpoint', 'endpoint', 'value', 'custom', 'endpoint'),
                        edge('fix-model', 'image-model', 'value', 'custom', 'model'),
                        edge('fix-headers', 'headers', 'value', 'custom', 'headers')])
        built, events = await run(spec, graphs=LIBRARY, inputs={
            'image_endpoint': f'{base}/v1/images/generations', 'image_model': 'img-1',
            'image_headers': {'Authorization': 'Bearer local'}})
    assert failures(events) == []
    assert offered(wire.requests[0], 'image_generate')['function']['parameters']['required'] == ['prompt']
    (result,) = tool_results(wire.requests[1])
    assert result['image'] == 'https://images.example/cat.png'
    assert seen == [{'images': {'prompt': 'a cat', 'model': 'img-1'}, 'auth': 'Bearer local'}]


QUEUE_INPUTS = {'prompt': 'TEXT', 'endpoint': 'TEXT', 'parameters': 'JSON', 'headers': 'JSON',
                'poll_interval': 'JSON', 'max_polls': 'JSON'}


async def test_image_generate_queue_submits_polls_until_completed_and_fetches_the_result(monkeypatch):
    async with http_server() as (base, seen):
        built, events = await run(
            as_node('image_generate_queue', QUEUE_INPUTS, ('image', 'response')), graphs=LIBRARY,
            inputs={'prompt': 'A "cat"', 'endpoint': f'{base}/queue/flux', 'parameters': {'num_images': 1},
                    'headers': {'Authorization': 'Key local'}, 'poll_interval': 0.01, 'max_polls': 10})
    assert failures(events) == []
    assert seen == [
        {'submit': {'prompt': 'A "cat"', 'num_images': 1}, 'auth': 'Key local'},
        {'status': 'job-1', 'auth': 'Key local'}, {'status': 'job-1', 'auth': 'Key local'},
        {'status': 'job-1', 'auth': 'Key local'},
        {'result': 'job-1', 'auth': 'Key local'}]
    assert delivered(built, 'out-image') == 'https://fal.example/job-1.png'
    assert delivered(built, 'out-response')['seed'] == 7


async def test_image_generate_queue_fails_when_the_job_is_not_done_after_max_polls(monkeypatch):
    async with http_server() as (base, seen):
        built, events = await run(
            as_node('image_generate_queue', {'prompt': 'TEXT', 'endpoint': 'TEXT', 'poll_interval': 'JSON',
                                             'max_polls': 'JSON'}, ('image',)), graphs=LIBRARY,
            inputs={'prompt': 'never', 'endpoint': f'{base}/queue/flux', 'poll_interval': 0, 'max_polls': 3})
    (failure,) = [failure for failure in failures(events) if failure['node_id'] == 'custom']
    assert failure['error_code'] == 'INNER_FLOW_FAILED' and 'LOOP_MAX_ITERATIONS_EXCEEDED' in failure['error_message']
    assert [item for item in seen if 'status' in item] == [{'status': 'never', 'auth': None}] * 3
    assert not any('result' in item for item in seen)
    assert delivered(built, 'out-image') is None


async def test_image_generate_queue_as_a_tool_takes_its_key_by_env_reference(monkeypatch):
    monkeypatch.setenv('FAL_TEST_KEY', 'fal-key-from-env')
    async with http_server() as (base, seen):
        wire = OpenAIWire(reply(None, calls=[call('c1', 'image_generate_queue', {'prompt': 'a cat'})]),
                          reply('Here it is.')).install(monkeypatch)
        spec = as_tool('image_generate_queue', extra_nodes=[
            node('endpoint', 'user_input', {'input': 'image_endpoint', 'port': 'TEXT'}),
            node('headers', 'user_input', {'input': 'image_headers', 'port': 'JSON',
                                           'default': {'Authorization': 'Key {{env.FAL_TEST_KEY}}'}}),
            node('interval', 'user_input', {'input': 'interval', 'port': 'JSON', 'default': 0.01}),
        ], extra_edges=[edge('fix-endpoint', 'endpoint', 'value', 'custom', 'endpoint'),
                        edge('fix-headers', 'headers', 'value', 'custom', 'headers'),
                        edge('fix-interval', 'interval', 'value', 'custom', 'poll_interval')])
        built, events = await run(spec, graphs=LIBRARY, inputs={'image_endpoint': f'{base}/queue/flux'})
    assert failures(events) == []
    parameters = offered(wire.requests[0], 'image_generate_queue')['function']['parameters']
    assert parameters['required'] == ['prompt']
    assert set(parameters['properties']) == {'prompt', 'parameters', 'max_polls'}
    (result,) = tool_results(wire.requests[1])
    assert result['image'] == 'https://fal.example/job-1.png'
    assert {item['auth'] for item in seen} == {'Key fal-key-from-env'} and len(seen) == 5
    assert 'fal-key-from-env' not in json.dumps(wire.requests)


async def test_file_upload_sends_a_downloaded_file_as_a_multipart_part(monkeypatch):
    spec = as_node('file_upload', {'endpoint': 'TEXT', 'fields': 'JSON', 'filename': 'TEXT'}, ('response',),
                   extra_nodes=[node('download', 'inner', {'ref': 'http_request'}),
                                node('in-source', 'user_input', {'input': 'source', 'port': 'TEXT'})],
                   extra_edges=[edge('get', 'in-source', 'value', 'download', 'url'),
                                edge('file', 'download', 'response', 'custom', 'file')])
    async with http_server() as (base, seen):
        built, events = await run(spec, graphs=LIBRARY, inputs={
            'source': f'{base}/files/cat.png', 'endpoint': f'{base}/upload', 'filename': 'img.png',
            'fields': {'expires_in': '4320', 'max_downloads': 0}})
    assert failures(events) == []
    assert seen == [{'upload': {'expires_in': '4320', 'max_downloads': '0',
                                'file': {'filename': 'img.png', 'content_type': 'image/png', 'bytes': PNG}},
                     'auth': None}]
    assert delivered(built, 'out-response') == {'url': 'https://files.example/u1'}


async def test_file_upload_takes_a_data_uri_such_as_a_base64_image_answer(monkeypatch):
    uri = 'data:image/webp;base64,' + base64.b64encode(PNG).decode()
    async with http_server() as (base, seen):
        built, events = await run(
            as_node('file_upload', {'file': 'JSON', 'endpoint': 'TEXT', 'field': 'TEXT', 'headers': 'JSON'},
                    ('response',)), graphs=LIBRARY,
            inputs={'file': uri, 'endpoint': f'{base}/upload', 'field': 'image',
                    'headers': {'Authorization': 'Bearer local'}})
    assert failures(events) == []
    assert seen == [{'upload': {'image': {'filename': 'image', 'content_type': 'image/webp', 'bytes': PNG}},
                     'auth': 'Bearer local'}]


RETRIEVE_INPUTS = {'query': 'TEXT', 'embedding_endpoint': 'TEXT', 'embedding_model': 'TEXT',
                   'embedding_headers': 'JSON', 'search_endpoint': 'TEXT', 'search_headers': 'JSON',
                   'limit': 'JSON', 'vector_name': 'TEXT', 'filter': 'JSON'}
STORE_FILTER = {'must': [{'key': 'lang', 'match': {'value': 'en'}}]}


async def test_retrieve_embeds_the_query_and_searches_the_collection(monkeypatch):
    async with http_server() as (base, seen):
        built, events = await run(
            as_node('retrieve', RETRIEVE_INPUTS, ('results',)), graphs=LIBRARY, inputs={
                'query': 'Do "cats" sleep?', 'embedding_endpoint': f'{base}/v1/embeddings',
                'embedding_model': 'embed-1', 'embedding_headers': {'Authorization': 'Bearer local'},
                'search_endpoint': f'{base}/collections/docs/points/query', 'search_headers': {'api-key': 'k'},
                'limit': 3, 'vector_name': 'text', 'filter': STORE_FILTER})
    assert failures(events) == []
    assert seen == [
        {'embed': {'model': 'embed-1', 'input': 'Do "cats" sleep?'}, 'auth': 'Bearer local'},
        {'query': {'query': [0.1, 0.2, 0.3], 'limit': 3, 'with_payload': True, 'using': 'text',
                   'filter': STORE_FILTER}, 'collection': 'docs', 'key': 'k'}]
    assert delivered(built, 'out-results')['result']['points'][0]['payload'] == {'text': 'Cats sleep a lot.'}


async def test_retrieve_without_its_optional_inputs_searches_the_default_vector(monkeypatch):
    inputs = {'query': 'TEXT', 'embedding_endpoint': 'TEXT', 'embedding_model': 'TEXT', 'search_endpoint': 'TEXT'}
    async with http_server() as (base, seen):
        built, events = await run(as_node('retrieve', inputs, ('results',)), graphs=LIBRARY, inputs={
            'query': 'cats', 'embedding_endpoint': f'{base}/v1/embeddings', 'embedding_model': 'embed-1',
            'search_endpoint': f'{base}/collections/docs/points/query'})
    assert failures(events) == []
    assert seen[1]['query'] == {'query': [0.1, 0.2, 0.3], 'limit': 5, 'with_payload': True}


async def test_http_request_as_a_node_sends_the_method_and_body(monkeypatch):
    async with http_server() as (base, seen):
        built, events = await run(
            as_node('http_request', {'url': 'TEXT', 'method': 'TEXT', 'body': 'JSON'}, ('response',)),
            graphs=LIBRARY, inputs={'url': f'{base}/echo', 'method': 'PUT', 'body': {'name': 'Tom'}})
    assert failures(events) == []
    assert delivered(built, 'out-response') == {'method': 'PUT', 'body': {'name': 'Tom'}}
    assert seen == [{'method': 'PUT', 'body': {'name': 'Tom'}}]


async def test_http_request_without_a_body_is_sent_with_its_method(monkeypatch):
    async with http_server() as (base, seen):
        built, events = await run(as_node('http_request', {'url': 'TEXT', 'method': 'TEXT'}, ('response',)),
                                  graphs=LIBRARY, inputs={'url': f'{base}/echo', 'method': 'DELETE'})
    assert failures(events) == []
    assert delivered(built, 'out-response') == {'method': 'DELETE', 'body': None}
    assert seen == [{'method': 'DELETE', 'body': None}]


async def test_http_request_as_a_tool_defaults_to_get(monkeypatch):
    async with http_server() as (base, seen):
        wire = OpenAIWire(reply(None, calls=[call('c1', 'http_request', {'url': f'{base}/echo'})]),
                          reply('Sent.')).install(monkeypatch)
        built, events = await run(as_tool('http_request'), graphs=LIBRARY)
    assert failures(events) == []
    assert tool_results(wire.requests[1]) == [{'method': 'GET', 'body': None}]
    assert seen == [{'method': 'GET', 'body': None}]


# ── a2a_call (a loopback A2A agent) ─────────────────────────────────────


def _uuid4(value):
    import uuid
    parsed = uuid.UUID(value)
    return parsed.version == 4 and str(parsed) == value


async def test_a2a_call_as_a_node_sends_a_send_message_request():
    async with http_server() as (base, seen):
        built, events = await run(
            as_node('a2a_call', {'url': 'TEXT', 'message': 'TEXT', 'context_id': 'TEXT', 'headers': 'JSON'},
                    ('response',)),
            graphs=LIBRARY, inputs={'url': f'{base}/a2a', 'message': 'Say "hi" & wave', 'context_id': 'ctx-7',
                                    'headers': {'A2A-Version': '1.0', 'Authorization': 'Bearer local'}})
    assert failures(events) == []
    (sent,) = seen
    body = sent['a2a']
    message_id = body['params']['message']['messageId']
    assert _uuid4(message_id) and body['id'] == message_id
    assert body == {'jsonrpc': '2.0', 'id': message_id, 'method': 'SendMessage', 'params': {'message': {
        'messageId': message_id, 'role': 'ROLE_USER', 'parts': [{'text': 'Say "hi" & wave'}], 'contextId': 'ctx-7'}}}
    assert (sent['version'], sent['auth']) == ('1.0', 'Bearer local')
    assert delivered(built, 'out-response') == {'jsonrpc': '2.0', 'id': message_id, 'result': {'message': {
        'messageId': 'reply-1', 'contextId': 'ctx-7', 'role': 'ROLE_AGENT',
        'parts': [{'text': 'echo: Say "hi" & wave'}]}}}


async def test_a2a_call_as_a_tool_gives_every_call_its_own_message_id(monkeypatch):
    async with http_server() as (base, seen):
        wire = OpenAIWire(reply(None, calls=[call('c1', 'a2a_call', {'url': f'{base}/a2a', 'message': 'one'}),
                                             call('c2', 'a2a_call', {'url': f'{base}/a2a', 'message': 'two'})]),
                          reply('Asked twice.')).install(monkeypatch)
        built, events = await run(as_tool('a2a_call'), graphs=LIBRARY)
    assert failures(events) == []
    assert offered(wire.requests[0], 'a2a_call')['function']['parameters']['required'] == ['url', 'message']
    sent = sorted((item['a2a']['params']['message'] for item in seen), key=lambda message: message['parts'][0]['text'])
    assert [message['parts'] for message in sent] == [[{'text': 'one'}], [{'text': 'two'}]]
    assert all(set(message) == {'messageId', 'role', 'parts'} for message in sent)
    assert len({message['messageId'] for message in sent}) == 2 and all(_uuid4(m['messageId']) for m in sent)
    assert [item['version'] for item in seen] == ['1.0', '1.0']
    assert [result['result']['message']['parts'] for result in tool_results(wire.requests[1])] == [
        [{'text': 'echo: one'}], [{'text': 'echo: two'}]]
