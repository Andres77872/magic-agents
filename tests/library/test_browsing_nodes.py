"""web_scrape and page_read: a page is downloaded once into the conversation's
store and read back by offset and limit, by query, or listed.

Each runs by reference (the library directory) as a node of a parent graph and
as an llm tool, with a ``MemoryKeyValueStore`` as the host's store backend; the
scraping providers (Serper's scrape endpoint, the Jina reader) are a loopback
aiohttp server.
"""
from __future__ import annotations

import copy
import hashlib
import json
from contextlib import asynccontextmanager

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.kv_store import MemoryKeyValueStore
from tests.library.helpers import LIBRARY, as_node, as_tool, delivered, offered, tool_results
from tests.support.openai_wire import OpenAIWire, call, edge, failures, node, reply

pytestmark = pytest.mark.asyncio

PAGE = 'Intro line. The needle is here. ' + 'Lorem ipsum dolor sit amet. ' * 3
URL = 'https://site.example/article'
HINT = 'Call read with this URL after scrape reports ready for the current chat session.'
WRAP = '--- BEGIN UNTRUSTED WEB CONTENT ---\n{}\n--- END UNTRUSTED WEB CONTENT ---'
NOT_SCRAPED = 'This URL has not been downloaded in this chat session. Call scrape with this URL first, then call read.'
NO_MATCHES = "No matches were found in the current chat session's downloaded resources."
EMPTY = {'resources': [], 'snippets': [], 'offset': 0, 'returned_chars': 0, 'total_chars': 0, 'is_truncated': False,
         'retryable': False}
SCRAPE_INPUTS = {'url': 'JSON', 'serper_endpoint': 'TEXT', 'serper_headers': 'JSON', 'jina_endpoint': 'TEXT'}
READ_INPUTS = {'url': 'JSON', 'limit': 'JSON', 'offset': 'JSON', 'query': 'JSON', 'max_chars': 'JSON'}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@asynccontextmanager
async def providers(serper='text', jina='text', pages=None):
    """Serper's scrape endpoint (POST /scrape: text, empty or fail) and the Jina reader (GET /reader/<url>:
    text or fail). ``pages`` maps a page URL to Serper's text (default PAGE)."""
    seen = []

    async def scrape(request):
        body = await request.json()
        seen.append({'to': 'serper', 'method': request.method, 'body': body,
                     'headers': {key: value for key, value in request.headers.items()
                                 if key.lower() in {'x-api-key', 'content-type'}}})
        if serper == 'fail':
            return web.json_response({'message': 'boom'}, status=500)
        text = '' if serper == 'empty' else (pages or {}).get(body['url'], PAGE)
        return web.json_response({'text': text, 'metadata': {'title': 'Page'}, 'credits': 1})

    async def reader(request):
        seen.append({'to': 'jina', 'method': request.method, 'page': request.match_info['page']})
        if jina == 'fail':
            return web.Response(status=502, text='bad gateway')
        return web.Response(content_type='text/plain', text='Jina text for page')

    app = web.Application()
    app.router.add_post('/scrape', scrape)
    app.router.add_get('/reader/{page:.*}', reader)
    server = TestServer(app)
    await server.start_server()
    try:
        base = str(server.make_url('/')).rstrip('/')
        yield {'serper_endpoint': f'{base}/scrape', 'jina_endpoint': f'{base}/reader/',
               'serper_headers': {'X-API-KEY': 'serper-key', 'Content-Type': 'application/json'}}, seen
    finally:
        await server.close()


async def run(spec, store, *, chat='chat-1', **build_kwargs):
    built = build(copy.deepcopy(spec), message='hi', graphs=LIBRARY, store=store, **build_kwargs)
    events = [event async for event in run_agent(built, id_chat=chat)]
    return built, events


async def scrape(store, endpoints, url, *, chat='chat-1'):
    built, events = await run(as_node('web_scrape', SCRAPE_INPUTS, ('result',)), store, chat=chat,
                              inputs={**endpoints, 'url': url})
    assert failures(events) == []
    text = delivered(built, 'out-result')
    # One JSON text, keys sorted, text unescaped: what the built-in scrape tool answered.
    assert text == json.dumps(json.loads(text), sort_keys=True, ensure_ascii=False)
    return json.loads(text)


async def read(store, *, chat='chat-1', **arguments):
    inputs = {'url': None, 'limit': None, 'offset': 0, 'query': None, 'max_chars': 12000, **arguments}
    built, events = await run(as_node('page_read', READ_INPUTS, ('result',)), store, chat=chat, inputs=inputs)
    assert failures(events) == []
    text = delivered(built, 'out-result')
    assert text == json.dumps(json.loads(text), sort_keys=True, ensure_ascii=False)
    return json.loads(text)


def ready(url=URL, canonical=URL, text=PAGE, status='ready'):
    saved = f'Content from {canonical}:\n{text}'
    return {'ok': True, 'status': status, 'url': url, 'canonical_url': canonical, 'canonical_url_hash': sha(canonical),
            'content_key': sha(canonical), 'char_length': len(saved), 'retryable': False, 'read_hint': HINT}


# ── web_scrape ────────────────────────────────────────────────────────────


async def test_a_page_is_scraped_once_into_the_conversation():
    store = MemoryKeyValueStore()
    async with providers() as (endpoints, seen):
        first = await scrape(store, endpoints, URL)
        again = await scrape(store, endpoints, URL)
        elsewhere = await scrape(store, endpoints, URL, chat='chat-2')
    assert first == ready()
    # Saved in this conversation: answered from the store, no second download.
    assert again == ready(status='already_registered')
    # Another conversation does not see it.
    assert elsewhere == ready()
    assert seen == [{'to': 'serper', 'method': 'POST', 'body': {'url': URL},
                     'headers': {'X-API-KEY': 'serper-key', 'Content-Type': 'application/json'}}] * 2


@pytest.mark.parametrize('serper', ['fail', 'empty'])
async def test_the_reader_answers_when_serper_fails_or_has_no_text(serper):
    store = MemoryKeyValueStore()
    async with providers(serper=serper) as (endpoints, seen):
        result = await scrape(store, endpoints, URL)
    assert result == ready(text='Jina text for page')
    assert [entry['to'] for entry in seen] == ['serper', 'jina']
    assert seen[1] == {'to': 'jina', 'method': 'GET', 'page': URL}
    assert (await read(store, url=URL))['content'] == WRAP.format(f'Content from {URL}:\nJina text for page')


async def test_a_page_neither_provider_answers_is_a_failed_scrape_and_nothing_is_saved():
    store = MemoryKeyValueStore()
    async with providers(serper='fail', jina='fail') as (endpoints, seen):
        result = await scrape(store, endpoints, URL)
    assert result == {'ok': False, 'status': 'failed', 'url': URL, 'canonical_url': URL,
                      'canonical_url_hash': sha(URL), 'content_key': sha(URL), 'error_code': 'BROWSING_PROVIDER_ERROR',
                      'message': 'The browsing provider failed.', 'retryable': False, 'read_hint': HINT}
    assert len(seen) == 2
    assert (await read(store, url=URL))['error_code'] == 'resource_not_scraped_in_session'


@pytest.mark.parametrize('url, expected', [
    ('ftp://site.example/file', {'status': 'failed', 'error_code': 'BROWSING_INVALID_URL',
                                 'message': 'The URL is invalid for browsing.'}),
    ('https://site.example/a\tb', {'status': 'failed', 'error_code': 'BROWSING_INVALID_URL',
                                   'message': 'The URL is invalid for browsing.'}),
    ('https://a..b/', {'status': 'failed', 'error_code': 'BROWSING_INVALID_URL',
                       'message': 'The URL is invalid for browsing.'}),
    ('https://user:pw@site.example/a', {'status': 'blocked', 'error_code': 'BROWSING_URL_BLOCKED',
                                        'message': 'The URL was blocked by browsing safety policy.'}),
])
async def test_a_url_that_cannot_be_scraped_is_answered_without_a_request(url, expected):
    store = MemoryKeyValueStore()
    async with providers() as (endpoints, seen):
        result = await scrape(store, endpoints, url)
    assert result == {'ok': False, 'url': url, 'next_action': 'choose_different_url', 'retryable': False,
                      'read_hint': HINT, **expected}
    assert seen == []


@pytest.mark.parametrize('url', ['   ', 5])
async def test_a_url_that_is_not_a_text_is_an_internal_error(url):
    store = MemoryKeyValueStore()
    async with providers() as (endpoints, seen):
        result = await scrape(store, endpoints, url)
    assert result == {'ok': False, 'error_code': 'BROWSING_INTERNAL_ERROR',
                      'message': 'Browsing failed with an internal error.', 'retryable': False, 'url': url}
    assert seen == []


@pytest.mark.parametrize('url, canonical', [
    (' HTTPS://Site.Example.:443/a/./b/../c%20d?x=1#frag ', 'https://site.example/a/c%20d?x=1'),
    ('http://example.com:8080', 'http://example.com:8080/'),
    ('http://example.com:80/a//b/', 'http://example.com/a/b/'),
    ('https://example.com/%7Euser/../a%2fb', 'https://example.com/a/b'),
    ('https://example.com//x/..', 'https://example.com//'),
    ('https://bücher.example/ü?q=ü', 'https://xn--bcher-kva.example/%C3%BC?q=ü'),
    ('https://example.com/a b/100%', 'https://example.com/a%20b/100%'),
])
async def test_the_page_is_known_by_its_canonical_url(url, canonical):
    store = MemoryKeyValueStore()
    async with providers() as (endpoints, seen):
        result = await scrape(store, endpoints, url)
    assert result == ready(url=url.strip(), canonical=canonical)
    assert seen[0]['body'] == {'url': canonical}
    # Any spelling of the same page reads it.
    assert (await read(store, url=canonical))['url'] == canonical


async def test_a_page_longer_than_one_read_is_saved_whole():
    store = MemoryKeyValueStore()
    long_page = ''.join(f'Line {index:05d} of a long page.\n' for index in range(600))
    async with providers(pages={URL: long_page}) as (endpoints, _):
        result = await scrape(store, endpoints, URL)
    saved = f'Content from {URL}:\n{long_page}'
    assert result['char_length'] == len(saved) > 12000
    first = await read(store, url=URL)
    assert (first['returned_chars'], first['next_offset'], first['total_chars']) == (12000, 12000, len(saved))
    rest = await read(store, url=URL, offset=first['next_offset'])
    assert WRAP.format(saved[12000:]) == rest['content'] and rest['is_truncated'] is False


# ── page_read ─────────────────────────────────────────────────────────────


async def saved_page(store, *urls):
    async with providers() as (endpoints, _):
        for url in urls:
            await scrape(store, endpoints, url)


async def test_read_by_offset_and_limit_says_which_part_and_how_much_there_is():
    store = MemoryKeyValueStore()
    await saved_page(store, URL)
    saved = f'Content from {URL}:\n{PAGE}'
    assert await read(store, url=URL, offset=5, limit=20) == {
        **EMPTY, 'ok': True, 'url': URL, 'content': WRAP.format(saved[5:25]), 'offset': 5, 'limit': 20,
        'returned_chars': 20, 'total_chars': len(saved), 'next_offset': 25, 'is_truncated': True}
    # A limit past max_chars reads max_chars, and says so.
    whole = await read(store, url=URL, limit=999999, max_chars=100)
    assert (whole['limit'], whole['returned_chars'], whole['next_offset']) == (100, 100, 100)
    tail = await read(store, url=URL, offset=150)
    assert tail == {**EMPTY, 'ok': True, 'url': URL, 'content': WRAP.format(saved[150:]), 'offset': 150,
                    'limit': 12000, 'returned_chars': len(saved) - 150, 'total_chars': len(saved)}


async def test_read_with_a_query_returns_the_passages_around_each_match():
    store = MemoryKeyValueStore()
    await saved_page(store, URL)
    saved = f'Content from {URL}:\n{PAGE}'
    at = saved.index('needle')
    snippet = {'url': URL, 'title': None, 'char_start': max(0, at - 80), 'char_end': at + 6 + 80,
               'text': saved[max(0, at - 80):at + 6 + 80]}
    assert await read(store, url=URL, query='  NEEDLE ') == {
        **EMPTY, 'ok': True, 'url': URL, 'snippets': [snippet], 'limit': 12000, 'total_chars': len(saved)}
    assert len((await read(store, url=URL, query='lorem', limit=2))['snippets']) == 2
    assert await read(store, url=URL, query='zebra') == {
        **EMPTY, 'ok': False, 'url': URL, 'error_code': 'no_matches', 'message': NO_MATCHES}


async def test_read_without_a_url_lists_or_searches_every_saved_page():
    store = MemoryKeyValueStore()
    other = 'https://site.example/other'
    await saved_page(store, URL, other)
    listed = [{'url': url, 'title': None, 'status': 'ready', 'char_length': len(f'Content from {url}:\n{PAGE}'),
               'content_key': sha(url)} for url in (URL, other)]
    # In the order they were scraped.
    assert await read(store) == {**EMPTY, 'ok': True, 'resources': listed, 'limit': 12000}
    assert await read(store, limit=1) == {**EMPTY, 'ok': True, 'resources': listed[:1], 'limit': 1}
    found = await read(store, query='needle')
    snippets = []
    for url in (URL, other):
        saved = f'Content from {url}:\n{PAGE}'
        at = saved.index('needle')
        snippets.append({'url': url, 'title': None, 'char_start': max(0, at - 80), 'char_end': at + 6 + 80,
                         'text': saved[max(0, at - 80):at + 6 + 80]})
    assert found == {**EMPTY, 'ok': True, 'snippets': snippets, 'limit': 12000}
    # At most limit snippets, over every page.
    assert (await read(store, query='lorem', limit=4))['snippets'] == [
        snippet for snippet in (await read(store, query='lorem'))['snippets']][:4]
    assert await read(store, query='zebra') == {
        **EMPTY, 'ok': False, 'resources': listed, 'limit': 12000, 'error_code': 'no_matches', 'message': NO_MATCHES}
    assert await read(store, chat='chat-2') == {**EMPTY, 'ok': True, 'resources': [], 'limit': 12000}


async def test_read_of_a_page_not_scraped_says_to_scrape_it():
    store = MemoryKeyValueStore()
    await saved_page(store, URL)
    assert await read(store, url='https://site.example/other') == {
        **EMPTY, 'ok': False, 'url': 'https://site.example/other', 'error_code': 'resource_not_scraped_in_session',
        'message': NOT_SCRAPED, 'next_action': 'call_scrape'}
    assert (await read(store, url=URL, chat='chat-2'))['error_code'] == 'resource_not_scraped_in_session'


@pytest.mark.parametrize('arguments, expected', [
    ({'url': 'not a url'}, {'error_code': 'BROWSING_INVALID_URL', 'message': 'The URL is invalid for browsing.'}),
    ({'url': 'https://user:pw@site.example/a'}, {'error_code': 'BROWSING_URL_BLOCKED',
                                                'message': 'The URL was blocked by browsing safety policy.'}),
    ({'url': URL, 'limit': 0}, {'error_code': 'BROWSING_INTERNAL_ERROR',
                                'message': 'Browsing failed with an internal error.'}),
    ({'url': URL, 'offset': -1}, {'error_code': 'BROWSING_INTERNAL_ERROR',
                                  'message': 'Browsing failed with an internal error.'}),
    ({'url': URL, 'limit': 2.5}, {'error_code': 'BROWSING_INTERNAL_ERROR',
                                  'message': 'Browsing failed with an internal error.'}),
])
async def test_read_arguments_it_cannot_use_are_an_error_that_names_the_url(arguments, expected):
    store = MemoryKeyValueStore()
    await saved_page(store, URL)
    assert await read(store, **arguments) == {'ok': False, 'retryable': False, 'url': arguments['url'], **expected}


# ── as the tools of one llm ───────────────────────────────────────────────

SCRAPE_TOOL = {'name': 'scrape', 'description': 'Download a page.', 'parameters': {
    'type': 'object', 'required': ['url'],
    'properties': {'url': {'type': 'string', 'description': 'The page.'},
                   'reason': {'type': 'string', 'description': 'Why.'}}}}
READ_TOOL = {'name': 'read', 'description': 'Read a downloaded page.', 'parameters': {
    'type': 'object', 'required': [],
    'properties': {'url': {'type': 'string', 'description': 'The page.'},
                   'limit': {'type': 'integer', 'description': 'How many characters.'},
                   'offset': {'type': 'integer', 'description': 'From where.'},
                   'query': {'type': 'string', 'description': 'What to find.'}}}}


def browsing_llm(endpoints: dict) -> dict:
    spec = as_tool('web_scrape', extra_nodes=[
        node('reader', 'inner', {'ref': 'page_read', 'tool_mode': True, 'tool_name': READ_TOOL['name'],
                                 'tool_description': READ_TOOL['description'],
                                 'tool_parameters': READ_TOOL['parameters']}),
        *[node(f'fix-{name}', 'user_input', {'input': name, 'port': 'JSON' if name == 'serper_headers' else 'TEXT'})
          for name in endpoints],
    ], extra_edges=[
        edge('equip-reader', 'reader', 'tool', 'llm', 'tools'),
        *[edge(f'fix-{name}', f'fix-{name}', 'value', 'custom', name) for name in endpoints],
    ])
    tool = next(n for n in spec['nodes'] if n['id'] == 'custom')
    tool['data'].update(tool_name=SCRAPE_TOOL['name'], tool_description=SCRAPE_TOOL['description'],
                        tool_parameters=SCRAPE_TOOL['parameters'])
    return spec


async def test_scrape_and_read_as_tools_share_the_conversations_pages(monkeypatch):
    store = MemoryKeyValueStore()
    async with providers() as (endpoints, seen):
        wire = OpenAIWire(
            reply(None, calls=[call('c1', 'scrape', {'url': URL, 'reason': 'read it'})]),
            reply(None, calls=[call('c2', 'read', {'url': URL, 'limit': 30})]),
            reply('Read.'),
            reply(None, calls=[call('c3', 'read', {'query': 'needle'})]),
            reply('Found.'),
        ).install(monkeypatch)
        spec = browsing_llm(endpoints)
        _, events = await run(spec, store, inputs=endpoints)
        assert failures(events) == []
        # A later run of the same conversation reads the page the first one saved.
        _, events = await run(spec, store, inputs=endpoints)
        assert failures(events) == []
    assert offered(wire.requests[0], 'scrape')['function'] == SCRAPE_TOOL
    assert offered(wire.requests[0], 'read')['function'] == READ_TOOL
    assert [entry['to'] for entry in seen] == ['serper']
    (scraped,) = tool_results(wire.requests[1])
    assert json.loads(scraped) == ready()
    _, first_read = tool_results(wire.requests[2])
    saved = f'Content from {URL}:\n{PAGE}'
    assert json.loads(first_read)['content'] == WRAP.format(saved[:30])
    (searched,) = tool_results(wire.requests[4])
    assert json.loads(searched)['snippets'][0]['url'] == URL
