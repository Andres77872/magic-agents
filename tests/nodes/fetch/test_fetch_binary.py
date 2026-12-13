"""Bytes through a fetch node: binary responses and binary request bodies.

A response whose content type is not JSON or text is the binary value
``{"content_type": ..., "base64": ...}``: the exact bytes, never decoded as
text. A request sends bytes from such a value or a ``data:`` URI, as the raw
body (``binary``) or as multipart/form-data file parts (``files``, with the
text fields of ``data``); a file part may also be a chat file descriptor
(``{"name", "mime_type", "data": <data: URI>}``). Graphs are built with build() and run with
run_agent() against a loopback aiohttp server.
"""
import asyncio
import base64
import json
from contextlib import asynccontextmanager

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from tests.support.openai_wire import OpenAIWire, call, edge, failures, node, reply, run

pytestmark = pytest.mark.asyncio

PNG = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\xff\xfe\x00\x01'
B64 = base64.b64encode(PNG).decode()


@asynccontextmanager
async def server():
    """/image (PNG bytes), /octet (application/octet-stream), /text (text/plain), /json,
    /upload (records the raw body or the multipart parts)."""
    seen = []

    async def image(request):
        return web.Response(body=PNG, content_type='image/png')

    async def octet(request):
        return web.Response(body='plain words'.encode())  # aiohttp declares application/octet-stream

    async def text(request):
        return web.Response(text='plain text', content_type='text/plain')

    async def as_json(request):
        return web.json_response({'ok': True})

    async def upload(request):
        if request.content_type.startswith('multipart/'):
            parts = {}
            reader = await request.multipart()
            async for part in reader:
                data = await part.read()
                parts[part.name] = ({'filename': part.filename, 'content_type': part.headers.get('Content-Type'),
                                     'bytes': data} if part.filename else data.decode())
            seen.append({'multipart': parts})
        else:
            seen.append({'content_type': request.headers.get('Content-Type'), 'bytes': await request.read()})
        return web.json_response({'url': 'https://files.example/f1'}, status=201)

    app = web.Application()
    app.router.add_get('/image', image)
    app.router.add_get('/octet', octet)
    app.router.add_get('/text', text)
    app.router.add_get('/json', as_json)
    app.router.add_post('/upload', upload)
    test_server = TestServer(app)
    await test_server.start_server()
    try:
        yield str(test_server.make_url('/')).rstrip('/'), seen
    finally:
        await test_server.close()


def get(url_input=True):
    """A fetch GET of the named input ``url``, its response on the output ``body``."""
    return {'schema_version': 2, 'nodes': [
        node('url', 'user_input', {'input': 'url', 'port': 'TEXT'}),
        node('get', 'fetch', {'method': 'GET'}),
        node('out', 'end', {'output': 'body'}),
    ], 'edges': [edge('a', 'url', 'value', 'get', 'url'), edge('b', 'get', 'response', 'out', 'input')]}


def body(built):
    return built.nodes['out'].inputs.get('handle_flow_input')


# ── receiving ─────────────────────────────────────────────────────────────


async def test_a_binary_response_is_its_bytes_in_base64_with_its_content_type():
    async with server() as (base, _):
        built, events = await run(get(), inputs={'url': f'{base}/image'})
    assert failures(events) == []
    assert body(built) == {'content_type': 'image/png', 'base64': B64}
    assert base64.b64decode(body(built)['base64']) == PNG


async def test_a_declared_binary_type_is_binary_even_when_its_bytes_are_text():
    async with server() as (base, _):
        built, events = await run(get(), inputs={'url': f'{base}/octet'})
    assert failures(events) == []
    assert body(built) == {'content_type': 'application/octet-stream',
                           'base64': base64.b64encode(b'plain words').decode()}


@asynccontextmanager
async def no_content_type(payload: bytes):
    """A raw HTTP server whose 200 answer has no Content-Type header."""
    async def answer(reader, writer):
        await reader.readuntil(b'\r\n\r\n')
        writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: %d\r\nConnection: close\r\n\r\n' % len(payload)
                     + payload)
        await writer.drain()
        writer.close()

    raw = await asyncio.start_server(answer, '127.0.0.1', 0)
    try:
        yield f"http://127.0.0.1:{raw.sockets[0].getsockname()[1]}/"
    finally:
        raw.close()
        await raw.wait_closed()


@pytest.mark.parametrize(('payload', 'expected'), [
    ('héllo'.encode(), 'héllo'),
    (PNG, {'content_type': 'application/octet-stream', 'base64': B64}),
])
async def test_a_response_without_content_type_is_text_only_when_it_is_utf8(payload, expected):
    async with no_content_type(payload) as url:
        built, events = await run(get(), inputs={'url': url})
    assert failures(events) == []
    assert body(built) == expected


@pytest.mark.parametrize(('path', 'expected'), [('/text', 'plain text'), ('/json', {'ok': True})])
async def test_text_and_json_responses_are_unchanged(path, expected):
    async with server() as (base, _):
        built, events = await run(get(), inputs={'url': base + path})
    assert failures(events) == []
    assert body(built) == expected


async def test_a_fetch_tool_gives_the_model_a_binary_response_as_the_binary_value(monkeypatch):
    async with server() as (base, _):
        wire = OpenAIWire(reply(None, calls=[call('c1', 'download', {'path': 'image'})]),
                          reply('Got it.')).install(monkeypatch)
        spec = {'schema_version': 2, 'nodes': [
            node('in', 'user_input'),
            node('model', 'client', {'engine': 'openai', 'model': 'm', 'api_info': {'api_key': 'test-only'}}),
            node('llm', 'llm', {}),
            node('download', 'fetch', {'tool_mode': True, 'tool_name': 'download', 'method': 'GET',
                                       'url': base + '/{{path}}'}),
            node('out', 'end'),
        ], 'edges': [
            edge('a', 'in', 'message', 'llm', 'message'), edge('b', 'model', 'client', 'llm', 'client'),
            edge('c', 'download', 'tool', 'llm', 'tools'), edge('d', 'llm', 'content', 'out', 'input'),
        ]}
        built, events = await run(spec)
    assert failures(events) == []
    (result,) = [message['content'] for message in wire.requests[1]['messages'] if message['role'] == 'tool']
    # A fetch tool returns JSON text (as for a JSON body), which the agent loop sends as a JSON string.
    assert json.loads(json.loads(result)) == {'content_type': 'image/png', 'base64': B64}


# ── sending ───────────────────────────────────────────────────────────────


def post(extra_nodes=(), extra_edges=(), **fetch):
    return {'schema_version': 2, 'nodes': [
        node('url', 'user_input', {'input': 'url', 'port': 'TEXT'}),
        node('send', 'fetch', {'method': 'POST', **fetch}),
        node('out', 'end', {'output': 'body'}),
        *extra_nodes,
    ], 'edges': [edge('a', 'url', 'value', 'send', 'url'), edge('b', 'send', 'response', 'out', 'input'),
                 *extra_edges]}


def given(name, port='JSON'):
    return node(name, 'user_input', {'input': name, 'port': port})


@pytest.mark.parametrize('value', [{'content_type': 'image/png', 'base64': B64}, f'data:image/png;base64,{B64}'])
async def test_a_binary_body_sends_the_exact_bytes_with_their_content_type(value):
    spec = post([given('payload')], [edge('c', 'payload', 'value', 'send', 'binary')])
    async with server() as (base, seen):
        built, events = await run(spec, inputs={'url': f'{base}/upload', 'payload': value})
    assert failures(events) == []
    assert seen == [{'content_type': 'image/png', 'bytes': PNG}]
    assert body(built) == {'url': 'https://files.example/f1'}


async def test_a_content_type_header_wins_over_the_binary_value_and_a_text_data_uri_is_its_bytes():
    spec = post([given('payload')], [edge('c', 'payload', 'value', 'send', 'binary')],
                headers={'Content-Type': 'application/x-custom'})
    async with server() as (base, seen):
        built, events = await run(spec, inputs={'url': f'{base}/upload', 'payload': 'data:,a%20b'})
    assert failures(events) == []
    assert seen == [{'content_type': 'application/x-custom', 'bytes': b'a b'}]


async def test_a_static_binary_field_is_a_template_over_the_inputs():
    spec = post([given('b64', 'TEXT')], [edge('c', 'b64', 'value', 'send', 'input')],
                binary='data:image/png;base64,{{ handle_fetch_input }}')
    async with server() as (base, seen):
        built, events = await run(spec, inputs={'url': f'{base}/upload', 'b64': B64})
    assert failures(events) == []
    assert seen == [{'content_type': 'image/png', 'bytes': PNG}]


async def test_files_send_multipart_form_data_with_the_text_fields_of_data():
    spec = post([given('files')], [edge('c', 'files', 'value', 'send', 'files')],
                data={'expires_in': '3600', 'max_downloads': 0})
    files = {'file': {'content_type': 'image/png', 'base64': B64, 'filename': 'cat.png'},
             'thumb': f'data:image/png;base64,{B64}',
             'notes': {'name': 'notes.md', 'mime_type': 'text/markdown', 'data': 'data:text/markdown;base64,IyBIaQ=='}}
    async with server() as (base, seen):
        built, events = await run(spec, inputs={'url': f'{base}/upload', 'files': files})
    assert failures(events) == []
    assert seen == [{'multipart': {
        'expires_in': '3600', 'max_downloads': '0',
        'file': {'filename': 'cat.png', 'content_type': 'image/png', 'bytes': PNG},
        'thumb': {'filename': 'thumb', 'content_type': 'image/png', 'bytes': PNG},
        'notes': {'filename': 'notes.md', 'content_type': 'text/markdown', 'bytes': b'# Hi'}}}]
    assert body(built) == {'url': 'https://files.example/f1'}


async def test_a_downloaded_file_uploads_as_received():
    spec = {'schema_version': 2, 'nodes': [
        given('source', 'TEXT'), given('target', 'TEXT'),
        node('download', 'fetch', {'method': 'GET'}),
        node('wrap', 'parser', {'text': '{"file": {{ got | tojson }}}'}),
        node('upload', 'fetch', {'method': 'POST'}),
        node('out', 'end', {'output': 'body'}),
    ], 'edges': [
        edge('a', 'source', 'value', 'download', 'url'), edge('b', 'download', 'response', 'wrap', 'got'),
        edge('c', 'wrap', 'text', 'upload', 'files'), edge('d', 'target', 'value', 'upload', 'url'),
        edge('e', 'upload', 'response', 'out', 'input'),
    ]}
    async with server() as (base, seen):
        built, events = await run(spec, inputs={'source': f'{base}/image', 'target': f'{base}/upload'})
    assert failures(events) == []
    assert seen == [{'multipart': {'file': {'filename': 'file', 'content_type': 'image/png', 'bytes': PNG}}}]


async def test_form_fields_from_an_input_may_be_json_object_text_as_a_parser_renders_them():
    spec = {'schema_version': 2, 'nodes': [
        given('target', 'TEXT'), given('fields'),
        node('wrap', 'parser', {'text': '{{ given | tojson }}'}),
        node('file', 'parser', {'text': '{"file": "data:image/png;base64,%s"}' % B64}),
        node('upload', 'fetch', {'method': 'POST'}),
        node('out', 'end', {'output': 'body'}),
    ], 'edges': [
        edge('a', 'fields', 'value', 'wrap', 'given'), edge('b', 'wrap', 'text', 'upload', 'data'),
        edge('c', 'wrap', 'text', 'file', 'go'), edge('d', 'file', 'text', 'upload', 'files'),
        edge('e', 'target', 'value', 'upload', 'url'), edge('f', 'upload', 'response', 'out', 'input'),
    ]}
    async with server() as (base, seen):
        built, events = await run(spec, inputs={'target': f'{base}/upload',
                                                'fields': {'expires_in': '4320', 'max_downloads': 0}})
    assert failures(events) == []
    assert seen == [{'multipart': {'expires_in': '4320', 'max_downloads': '0',
                                   'file': {'filename': 'file', 'content_type': 'image/png', 'bytes': PNG}}}]

    async with server() as (base, seen):
        built, events = await run(spec, inputs={'target': f'{base}/upload', 'fields': ['not', 'fields']})
    (failure,) = failures(events)
    assert failure['error_type'] == 'TemplateError' and 'form fields' in failure['error_message']
    assert seen == []


@pytest.mark.parametrize(('fields', 'message'), [
    ({'binary': 'aGVsbG8='}, 'binary value'),                                # bare base64: not a binary value
    ({'binary': {'content_type': 'image/png', 'base64': 'not base64!'}}, 'base64'),
    ({'files': {'f': f'data:image/png;base64,{B64}'}, 'data': 'raw text'}, 'form fields'),
])
async def test_a_malformed_binary_body_fails_before_sending(fields, message):
    async with server() as (base, seen):
        built, events = await run(post(**fields), inputs={'url': f'{base}/upload'})
    (failure,) = failures(events)
    assert failure['error_type'] == 'TemplateError' and message in failure['error_message']
    assert seen == []


async def test_files_from_an_input_must_be_an_object_of_parts():
    spec = post([given('files')], [edge('c', 'files', 'value', 'send', 'files')])
    async with server() as (base, seen):
        built, events = await run(spec, inputs={'url': f'{base}/upload', 'files': ['data:,x']})
    (failure,) = failures(events)
    assert failure['error_type'] == 'TemplateError' and 'object' in failure['error_message']
    assert seen == []


async def test_static_conflicting_bodies_fail_during_validation():
    from magic_agents.spec import validate_spec
    errors = validate_spec(post(binary=f'data:image/png;base64,{B64}', json_data={'a': 1}))
    assert any(e['code'] == 'INVALID_DATA' and e.get('field') == 'binary' for e in errors)


async def test_conflicting_body_from_input_still_fails_before_sending():
    spec = post([given('binary')], [edge('c', 'binary', 'value', 'send', 'binary')], json_data={'a': 1})
    async with server() as (base, seen):
        _, events = await run(spec, inputs={'url': f'{base}/upload', 'binary': f'data:image/png;base64,{B64}'})
    (failure,) = failures(events)
    assert failure['error_type'] == 'TemplateError' and 'one body' in failure['error_message']
    assert seen == []
