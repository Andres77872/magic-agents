"""The custom-node examples in ``library/examples`` run as shipped: their
custom nodes resolve by reference from ``library/nodes``, the models are a
real MagicLLM ``openai`` client with a scripted HTTP client and the web is a
loopback server.
"""
from __future__ import annotations

import json

import pytest

from magic_agents.spec import graph_interface, validate_spec
from tests.library.helpers import (EXAMPLES, LIBRARY, PAGE_TEXT, ROLES, contents, delivered, http_server, offered,
                                   tool_results)
from tests.support.openai_wire import OpenAIWire, call, chunks, failures, reply, run, stream_call

pytestmark = pytest.mark.asyncio

NAMES = sorted(path.stem for path in EXAMPLES.glob('*.json'))
ALLOWED = {'allowed': True, 'violations': [], 'reason': 'A general question.'}
BLOCKED = {'allowed': False, 'violations': ['personal data'], 'reason': 'It asks for a home address.'}
VERDICT = {'pass': True, 'score': 0.9, 'reason': 'Direct and short.'}


def example(name: str) -> dict:
    return json.loads((EXAMPLES / f'{name}.json').read_text(encoding='utf-8'))


async def test_the_examples_are_the_documented_ones():
    assert NAMES == ['approved_tool_call', 'ask_for_missing_input', 'draft_and_judge', 'guarded_agent',
                     'handoff_continuation', 'image_studio', 'nested_researcher', 'provider_search_and_read',
                     'queued_image', 'research_tools', 'scrape_and_read']


@pytest.mark.parametrize('name', NAMES)
async def test_an_example_is_a_valid_version_2_graph_that_uses_custom_nodes(name):
    spec = example(name)
    assert validate_spec(spec, graphs=LIBRARY) == []
    assert spec['metadata']['title'] and spec['metadata']['description']
    assert graph_interface(spec, graphs=LIBRARY)['refs']


async def test_guarded_agent_answers_an_allowed_message_with_the_agent(monkeypatch):
    wire = OpenAIWire(reply(json.dumps(ALLOWED)), chunks({'content': 'Cats purr.'})).install(monkeypatch)
    built, events = await run(example('guarded_agent'), message='Why do cats purr?', graphs=LIBRARY, clients=ROLES)

    assert failures(events) == []
    assert delivered(built, 'reply') == 'Cats purr.'
    assert delivered(built, 'decision') == ALLOWED
    guard, agent = wire.requests
    assert guard['model'] == 'guardrail-model' and agent['model'] == 'agent-model'
    assert guard['messages'][-1]['content'].endswith('Text to check:\nWhy do cats purr?')
    assert agent['messages'][-1] == {'role': 'user', 'content': 'Why do cats purr?'}
    # Neither custom node's stream output is connected: the caller gets the outputs, not their streams.
    assert contents(events) == []


async def test_guarded_agent_gives_the_agent_the_conversation(monkeypatch):
    history = [{'role': 'user', 'content': 'I have a cat.'}, {'role': 'assistant', 'content': 'Nice.'}]
    wire = OpenAIWire(reply(json.dumps(ALLOWED)), chunks({'content': 'Cats purr.'})).install(monkeypatch)
    built, events = await run(example('guarded_agent'), message='Why does it purr?', history_messages=history,
                              graphs=LIBRARY, clients=ROLES)

    assert failures(events) == []
    assert [(m['role'], m['content']) for m in wire.requests[1]['messages'] if m['role'] != 'system'] == [
        ('user', 'I have a cat.'), ('assistant', 'Nice.'), ('user', 'Why does it purr?')]


async def test_guarded_agent_refuses_a_blocked_message_without_running_the_agent(monkeypatch):
    wire = OpenAIWire(reply(json.dumps(BLOCKED))).install(monkeypatch)
    # The conversation is wired to the agent too: a context input never makes it run on its own.
    built, events = await run(example('guarded_agent'), message="What is Ann's home address?", graphs=LIBRARY,
                              clients=ROLES, history_messages=[{'role': 'user', 'content': 'Hi.'},
                                                               {'role': 'assistant', 'content': 'Hello.'}])

    assert failures(events) == []
    assert delivered(built, 'reply') == "I can't help with that: It asks for a home address."
    assert delivered(built, 'decision') == BLOCKED
    assert len(wire.requests) == 1


async def test_research_tools_gives_the_model_search_and_reading_with_a_fixed_endpoint(monkeypatch):
    async with http_server() as (base, seen):
        wire = OpenAIWire(
            chunks({'tool_calls': [stream_call(0, 'c1', 'web_search', {'query': 'cats'})]}),
            chunks({'tool_calls': [stream_call(0, 'c2', 'web_read', {'url': f'{base}/page'})]}),
            chunks({'content': 'Cats sleep a lot (source: the page).'}),
        ).install(monkeypatch)
        built, events = await run(example('research_tools'), message='What do cats do?', graphs=LIBRARY,
                                  clients=ROLES, inputs={'search_endpoint': f'{base}/search',
                                                         'search_headers': {'X-Key': 'local'}})

    assert failures(events) == []
    first, second, third = wire.requests
    assert list(offered(first, 'web_search')['function']['parameters']['properties']) == ['query']
    assert list(offered(first, 'web_read')['function']['parameters']['properties']) == ['url']
    assert seen == [{'q': 'cats', 'lang': None, 'key': 'local'}]
    assert tool_results(third) == [{'results': [{'title': 'About cats'}]}, PAGE_TEXT]
    assert delivered(built, 'reply').endswith('Cats sleep a lot (source: the page).')


async def test_provider_search_and_read_searches_the_wired_provider_and_reads_a_result(monkeypatch):
    monkeypatch.setenv('SERPER_API_KEY', 'serper-key-from-env')
    async with http_server() as (base, seen):
        wire = OpenAIWire(
            chunks({'tool_calls': [stream_call(0, 'c1', 'search', {'query': 'cats', 'max_results': 2})]}),
            chunks({'tool_calls': [stream_call(0, 'c2', 'read', {'url': f'{base}/page'})]}),
            chunks({'content': 'Cats sleep a lot (source: the page).'}),
        ).install(monkeypatch)
        built, events = await run(example('provider_search_and_read'), message='What do cats do?', graphs=LIBRARY,
                                  clients=ROLES, inputs={'serper_endpoint': f'{base}/serp?as=serper'})

    assert failures(events) == []
    first, second, third = wire.requests
    assert list(offered(first, 'search')['function']['parameters']['properties']) == ['query', 'max_results']
    assert list(offered(first, 'read')['function']['parameters']['properties']) == ['url']
    assert seen == [{'method': 'POST', 'body': '{"q": "cats", "num": 2}',
                     'headers': {'X-API-KEY': 'serper-key-from-env', 'Content-Type': 'application/json'}}]
    found, page = tool_results(third)
    assert [result['title'] for result in json.loads(found)['results']] == ['Alpha']
    assert page == PAGE_TEXT
    assert 'serper-key-from-env' not in json.dumps(wire.requests)
    assert delivered(built, 'reply').endswith('Cats sleep a lot (source: the page).')


async def test_provider_search_and_read_gives_the_model_the_error_of_an_unknown_provider(monkeypatch):
    async with http_server() as (base, seen):
        wire = OpenAIWire(
            chunks({'tool_calls': [stream_call(0, 'c1', 'search', {'query': 'cats'})]}),
            chunks({'content': 'The search failed.'}),
        ).install(monkeypatch)
        built, events = await run(example('provider_search_and_read'), message='What do cats do?', graphs=LIBRARY,
                                  clients=ROLES, inputs={'search_provider': 'bing',
                                                         'serper_endpoint': f'{base}/serp?as=serper'})

    assert failures(events) == [] and seen == []
    (found,) = tool_results(wire.requests[1])
    assert json.loads(found)['error_code'] == 'BROWSING_PROVIDER_UNSUPPORTED'
    assert delivered(built, 'reply').endswith('The search failed.')


async def test_queued_image_turns_the_message_into_a_queued_job_and_returns_its_image(monkeypatch):
    monkeypatch.setenv('FAL_AI_API_KEY', 'fal-key-from-env')
    async with http_server() as (base, seen):
        built, events = await run(example('queued_image'), message='A cat on a sofa', graphs=LIBRARY,
                                  inputs={'endpoint': f'{base}/queue/flux', 'poll_interval': 0.01})

    assert failures(events) == []
    assert seen == [
        {'submit': {'prompt': 'A cat on a sofa', 'image_size': {'width': 1024, 'height': 1024}, 'num_images': 1},
         'auth': 'Key fal-key-from-env'},
        *[{'status': 'job-1', 'auth': 'Key fal-key-from-env'}] * 3,
        {'result': 'job-1', 'auth': 'Key fal-key-from-env'}]
    assert delivered(built, 'image') == 'https://fal.example/job-1.png'


async def test_nested_researcher_runs_three_levels_of_custom_nodes(monkeypatch):
    async with http_server() as (base, seen):
        wire = OpenAIWire(
            reply(None, calls=[call('c1', 'research', {'question': 'What do cats do?'})]),
            chunks({'tool_calls': [stream_call(0, 'c2', 'web_search', {'query': 'cats'})]}),
            chunks({'content': 'Cats nap (search: About cats).'}),
            reply('Cats nap a lot.'),
        ).install(monkeypatch)
        built, events = await run(example('nested_researcher'), message='Tell me about cats.', graphs=LIBRARY,
                                  clients=ROLES, inputs={'search_endpoint': f'{base}/search'})

    assert failures(events) == []
    assistant, agent_first, agent_second, assistant_final = wire.requests
    assert [request['model'] for request in wire.requests] == [
        'assistant-model', 'agent-model', 'agent-model', 'assistant-model']
    assert offered(assistant, 'research')['function'] == {
        'name': 'research',
        'description': 'Research a question on the web and return findings with their sources.',
        'parameters': {'type': 'object', 'additionalProperties': False, 'required': ['question'],
                       'properties': {'question': {'type': 'string', 'description': 'The question to research.'}}}}
    assert {'web_search', 'web_read'} <= {tool['function']['name'] for tool in agent_first['tools']}
    assert agent_first['messages'][-1] == {'role': 'user', 'content': 'What do cats do?'}
    assert seen == [{'q': 'cats', 'lang': None, 'key': None}]
    assert tool_results(agent_second) == [{'results': [{'title': 'About cats'}]}]
    assert tool_results(assistant_final) == ['Cats nap (search: About cats).']
    assert delivered(built, 'reply') == 'Cats nap a lot.'


async def test_draft_and_judge_returns_the_reply_and_its_verdict(monkeypatch):
    wire = OpenAIWire(chunks({'content': 'Cats sleep about 15 hours a day.'}),
                      reply(json.dumps(VERDICT))).install(monkeypatch)
    built, events = await run(example('draft_and_judge'), message='How long do cats sleep?', graphs=LIBRARY,
                              clients=ROLES)

    assert failures(events) == []
    assert delivered(built, 'reply') == 'Cats sleep about 15 hours a day.'
    assert delivered(built, 'verdict') == VERDICT
    judge = wire.requests[1]
    assert judge['model'] == 'judge-model'
    assert judge['messages'][-1]['content'] == (
        'Criteria:\nAnswers the question directly, in at most three sentences.\n\n'
        'Candidate:\nCats sleep about 15 hours a day.')


async def test_handoff_continuation_returns_the_caller_run_call_and_continues_with_its_result(monkeypatch):
    async with http_server() as (base, _):
        OpenAIWire(
            reply(None, calls=[call('c1', 'web_read', {'url': f'{base}/page'})]),
            reply('Which pet?', calls=[call('c2', 'ask_user', {'question': 'Cats or dogs?'})]),
        ).install(monkeypatch)
        first, events = await run(example('handoff_continuation'), message='Tell me about my pet.',
                                  graphs=LIBRARY, clients=ROLES)

    assert failures(events) == []
    pending = delivered(first, 'pending')
    assert [item['function']['name'] for item in pending['tool_calls']] == ['ask_user']
    assert [(m['role'], m.get('tool_call_id')) for m in pending['messages']] == [
        ('assistant', None), ('tool', 'c1'), ('assistant', None)]
    assert json.loads(pending['messages'][1]['content']) == PAGE_TEXT

    history = [{'role': 'user', 'content': 'Tell me about my pet.'}, *pending['messages'],
               {'role': 'tool', 'tool_call_id': 'c2', 'content': 'Cats.'}]
    wire = OpenAIWire(reply('Cats sleep a lot.')).install(monkeypatch)
    second, events = await run(example('handoff_continuation'), message=None, history_messages=history,
                               graphs=LIBRARY, clients=ROLES)

    assert failures(events) == []
    assert [(m['role'], m.get('tool_call_id')) for m in wire.requests[0]['messages'] if m['role'] != 'system'] == [
        ('user', None), ('assistant', None), ('tool', 'c1'), ('assistant', None), ('tool', 'c2')]
    assert delivered(second, 'reply') == 'Cats sleep a lot.'
    assert delivered(second, 'pending')['tool_calls'] == []


# ── examples that wait for a person (interrupts; the run is recorded) ─────


async def test_ask_for_missing_input_asks_only_when_the_city_is_blank():
    from tests.execution.interrupts.support import requests, resume, start

    spec = example('ask_for_missing_input')
    built, events, kept = await start(spec, message='tomorrow?', graphs=LIBRARY, inputs={'city': 'Lima'})
    assert failures(events) == [] and kept['state']['status'] == 'completed'
    assert delivered(built, 'reply') == 'Forecast for Lima: tomorrow?'

    built, events, kept = await start(spec, message='tomorrow?', graphs=LIBRARY, inputs={'city': '  '})
    [request] = requests(events)
    assert (request['node_path'], request['kind'], request['message']) == (
        ['need-city', 'ask'], 'input', 'Which city is the forecast for?')
    built, events, done = await resume(spec, kept, {request['interrupt_id']: 'Cusco'}, message='tomorrow?',
                                       graphs=LIBRARY, inputs={'city': '  '})
    assert failures(events) == [] and done['state']['status'] == 'completed'
    assert delivered(built, 'reply') == 'Forecast for Cusco: tomorrow?'


@pytest.mark.parametrize('approved', [True, False])
async def test_approved_tool_call_reads_the_page_only_when_the_person_approves(monkeypatch, approved):
    from tests.execution.interrupts.support import requests, resume, start

    spec = example('approved_tool_call')
    async with http_server() as (base, _):
        url = f'{base}/page'
        wire = OpenAIWire(chunks({'tool_calls': [stream_call(0, 'c1', 'web_read', {'url': url})]}),
                          chunks({'content': 'Done.'})).install(monkeypatch)
        _, events, kept = await start(spec, message='Read it', graphs=LIBRARY, clients=ROLES)
        [request] = requests(events)
        assert request['payload'] == {'tool': 'web_read', 'tool_call_id': 'c1', 'arguments': {'url': url}}
        assert request['message'] == 'Read this page?' and len(wire.requests) == 1
        built, events, done = await resume(spec, kept, {request['interrupt_id']: {'approved': approved}},
                                           message='Read it', graphs=LIBRARY, clients=ROLES)
    assert failures(events) == [] and done['state']['status'] == 'completed'
    assert len(wire.requests) == 2
    tool_messages = [m['content'] for m in wire.requests[1]['messages'] if m['role'] == 'tool']
    assert tool_messages == ([json.dumps(PAGE_TEXT)] if approved else
                             ['The user did not allow reading this page. Answer without it.'])


# ── scrape_and_read: the conversation's store across turns ───────────────


async def run_in_conversation(spec, store, chat, **build_kwargs):
    import copy

    from magic_agents import run_agent
    from magic_agents.agt_flow import build
    built = build(copy.deepcopy(spec), graphs=LIBRARY, clients=ROLES, store=store, **build_kwargs)
    return built, [event async for event in run_agent(built, id_chat=chat)]


async def test_scrape_and_read_downloads_a_page_once_and_reads_it_in_a_later_turn(monkeypatch):
    from magic_agents.kv_store import MemoryKeyValueStore
    from tests.library.test_browsing_nodes import PAGE, URL, providers

    monkeypatch.setenv('SERPER_API_KEY', 'serper-key-from-env')
    store = MemoryKeyValueStore()
    async with providers() as (endpoints, seen):
        inputs = {'serper_endpoint': endpoints['serper_endpoint'], 'jina_endpoint': endpoints['jina_endpoint']}
        wire = OpenAIWire(
            chunks({'tool_calls': [stream_call(0, 'c1', 'scrape', {'url': URL})]}),
            chunks({'content': 'Saved.'}),
            chunks({'tool_calls': [stream_call(0, 'c2', 'read', {'url': URL, 'query': 'needle'})]}),
            chunks({'content': 'The needle is in the intro.'}),
            chunks({'tool_calls': [stream_call(0, 'c3', 'read', {'url': URL})]}),
            chunks({'content': 'Nothing here.'}),
        ).install(monkeypatch)
        first, first_events = await run_in_conversation(example('scrape_and_read'), store, 'chat-1',
                                                        message='Save the article.', inputs=inputs)
        later, later_events = await run_in_conversation(example('scrape_and_read'), store, 'chat-1',
                                                        message='Where is the needle?', inputs=inputs)
        other, other_events = await run_in_conversation(example('scrape_and_read'), store, 'chat-2',
                                                        message='Read the article.', inputs=inputs)

    assert failures(first_events) == failures(later_events) == failures(other_events) == []
    # One download, in the first turn; the later turn reads the saved page.
    assert [(item['to'], item['body']['url']) for item in seen] == [('serper', URL)]
    assert seen[0]['headers']['X-API-KEY'] == 'serper-key-from-env'
    (scraped,) = tool_results(wire.requests[1])
    assert json.loads(scraped)['status'] == 'ready'
    (found,) = tool_results(wire.requests[3])
    (snippet,) = json.loads(found)['snippets']
    assert 'The needle is here.' in snippet['text'] and snippet['url'] == URL
    # Another conversation has its own store: the page is not there.
    (missing,) = tool_results(wire.requests[5])
    assert json.loads(missing)['error_code'] == 'resource_not_scraped_in_session'
    assert delivered(later, 'reply').endswith('The needle is in the intro.')
    assert json.loads(scraped)['char_length'] == len(f'Content from {URL}:\n{PAGE}')


# ── image_studio: generate, then edit the result ─────────────────────────


async def test_image_studio_makes_an_image_and_edits_the_one_it_made(monkeypatch):
    from tests.library.test_image_nodes import HOSTED, image_services

    monkeypatch.setenv('FAL_AI_API_KEY', 'fal-key-from-env')
    async with image_services() as (base, seen):
        wire = OpenAIWire(
            chunks({'tool_calls': [stream_call(0, 'c1', 'generate_image', {'prompt': 'a red fox'})]}),
            chunks({'tool_calls': [stream_call(0, 'c2', 'edit_image', {'prompt': 'make it blue',
                                                                       'image_url': HOSTED})]}),
            chunks({'content': 'A blue fox.'}),
        ).install(monkeypatch)
        built, events = await run(example('image_studio'), message='Draw a fox, then make it blue.',
                                  graphs=LIBRARY, clients=ROLES,
                                  inputs={'models': {'general': 'm/general'}, 'edit_model': 'm/edit',
                                          'queue_endpoint': f'{base}/queue', 'upload_endpoint': f'{base}/file'})

    assert failures(events) == []
    submits = [item for item in seen if item['to'] == 'submit']
    assert [(item['model'], item['body'].get('image_urls')) for item in submits] == [
        ('m/general', None), ('m/edit', [HOSTED])]
    assert {item['auth'] for item in submits} == {'Key fal-key-from-env'}
    # Each result is the object the node returns (tool_results reads the JSON the model got).
    made, edited = tool_results(wire.requests[2])
    assert (made['url'], made['prompt']) == (HOSTED, 'a red fox')
    assert (edited['url'], edited['source_image_url']) == (HOSTED, HOSTED)
    assert 'fal-key-from-env' not in json.dumps(wire.requests)
    assert delivered(built, 'reply').endswith('A blue fox.')
