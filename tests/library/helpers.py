"""Shared helpers of the library tests: the directory resolver over
``library/nodes``, model bindings, and a loopback HTTP server.
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestServer

from magic_agents.spec import DirectoryGraphResolver
from tests.support.openai_wire import edge, node

ROOT = Path(__file__).resolve().parents[2] / 'library'

NODES = ROOT / 'nodes'
EXAMPLES = ROOT / 'examples'
LIBRARY = DirectoryGraphResolver(NODES)
ENTRIES = sorted(path.stem for path in NODES.glob('*.json'))


def client(model: str) -> dict:
    return {'engine': 'openai', 'model': model, 'api_info': {'api_key': 'test-only'}}


ROLES = {role: client(f'{role}-model') for role in ('agent', 'judge', 'guardrail', 'summarizer', 'assistant')}


def as_node(ref: str, inputs: dict, outputs: tuple, extra_nodes=(), extra_edges=()) -> dict:
    """A parent graph: one named input per custom node input, the custom node, one end per output."""
    nodes = [node('custom', 'inner', {'ref': ref}), *extra_nodes]
    edges = list(extra_edges)
    for name, port in inputs.items():
        nodes.append(node(f'in-{name}', 'user_input', {'input': name, 'port': port}))
        edges.append(edge(f'feed-{name}', f'in-{name}', 'value', 'custom', name))
    for name in outputs:
        nodes.append(node(f'out-{name}', 'end', {'output': name}))
        edges.append(edge(f'take-{name}', 'custom', name, f'out-{name}', 'input'))
    return {'schema_version': 2, 'nodes': nodes, 'edges': edges}


def as_tool(ref: str, extra_nodes=(), extra_edges=()) -> dict:
    """A parent llm (model ``parent``) with the custom node as its tool."""
    return {'schema_version': 2, 'nodes': [
        node('in', 'user_input'), node('model', 'client', client('parent')), node('llm', 'llm', {}),
        node('custom', 'inner', {'ref': ref, 'tool_mode': True}), node('out', 'end', {'output': 'answer'}),
        *extra_nodes,
    ], 'edges': [
        edge('ask', 'in', 'message', 'llm', 'message'), edge('use', 'model', 'client', 'llm', 'client'),
        edge('equip', 'custom', 'tool', 'llm', 'tools'), edge('answer', 'llm', 'content', 'out', 'input'),
        *extra_edges,
    ]}


def delivered(built, end_id: str):
    return built.nodes[end_id].inputs.get('handle_flow_input')


def offered(request, name):
    return next(tool for tool in request['tools'] if tool['function']['name'] == name)


def tool_results(request) -> list:
    return [json.loads(message['content']) for message in request['messages'] if message['role'] == 'tool']


def contents(events) -> list:
    return [event for event in events if event['type'] == 'content']


@asynccontextmanager
async def http_server():
    """A loopback server: /page (HTML), /search (JSON echo of q and X-Key), /echo (method and JSON body),
    /a2a (an A2A agent answering SendMessage), /v1/images/generations (OpenAI Images API), /fal/flux (a fal.ai
    synchronous endpoint), /queue/flux (a fal.ai queue: submit, status, result), /files/cat.png (PNG bytes),
    /upload (a multipart file host), /v1/embeddings (OpenAI embeddings) and /collections/<name>/points/query
    (Qdrant)."""
    seen = []
    polls: dict = {}

    async def page(request):
        return web.Response(content_type='text/html', text=(
            '<html><head><style>p { color: red }</style><script>var x = "<b>";</script></head>'
            '<body><h1>Cats &amp; dogs</h1>\r\n<p>Cats   sleep a lot.</p><!-- note --><p>Dogs<br>bark.</p></body></html>'))

    async def search(request):
        seen.append({'q': request.query.get('q'), 'lang': request.query.get('lang'),
                     'key': request.headers.get('X-Key')})
        return web.json_response({'results': [{'title': f"About {request.query.get('q')}"}]})

    async def serp(request):
        # A search provider (?as=serper|tavily|exa), or one that fails (?as=fail) or answers HTML (?as=html).
        kind = request.query.get('as')
        seen.append({'method': request.method, 'body': await request.text(),
                     'headers': {key: value for key, value in request.headers.items()
                                 if key.lower() in {'x-api-key', 'api-key', 'content-type'}}})
        if kind == 'fail':
            return web.json_response({'message': 'boom'}, status=500)
        if kind == 'html':
            return web.Response(content_type='text/html', text='<html>no</html>')
        return web.json_response(SERP_ANSWERS[kind])

    async def echo(request):
        body = await request.json() if request.can_read_body else None
        seen.append({'method': request.method, 'body': body})
        return web.json_response({'method': request.method, 'body': body})

    async def a2a(request):
        # An A2A agent (JSON-RPC binding): it answers SendMessage with a message.
        body = await request.json()
        seen.append({'a2a': body, 'version': request.headers.get('A2A-Version'),
                     'auth': request.headers.get('Authorization')})
        sent = body['params']['message']
        return web.json_response({'jsonrpc': '2.0', 'id': body['id'], 'result': {'message': {
            'messageId': 'reply-1', 'contextId': sent.get('contextId', 'ctx-1'), 'role': 'ROLE_AGENT',
            'parts': [{'text': f"echo: {sent['parts'][0]['text']}"}]}}})

    async def images(request):
        # An OpenAI Images API endpoint: a hosted URL, or base64 when asked.
        body = await request.json()
        seen.append({'images': body, 'auth': request.headers.get('Authorization')})
        if body.get('response_format') == 'b64_json':
            return web.json_response({'created': 1, 'data': [{'b64_json': 'aGVsbG8='}]})
        return web.json_response({'created': 1, 'data': [{'url': 'https://images.example/cat.png',
                                                          'revised_prompt': body['prompt']}]})

    async def fal_images(request):
        # A fal.ai synchronous endpoint (https://fal.run/<model>): its own answer shape.
        body = await request.json()
        seen.append({'fal': body, 'auth': request.headers.get('Authorization')})
        return web.json_response({'images': [{'url': 'https://fal.example/cat.png', 'content_type': 'image/png'}],
                                  'seed': 7})

    async def queue_submit(request):
        # A fal.ai queue endpoint (https://queue.fal.run/<model>): the job is queued.
        body = await request.json()
        seen.append({'submit': body, 'auth': request.headers.get('Authorization')})
        job = 'never' if body['prompt'] == 'never' else f'job-{len(polls) + 1}'
        polls[job] = 0
        origin = str(request.url.origin())
        return web.json_response({'status': 'IN_QUEUE', 'request_id': job, 'queue_position': 0,
                                  'status_url': f'{origin}/queue/flux/requests/{job}/status',
                                  'response_url': f'{origin}/queue/flux/requests/{job}'})

    async def queue_status(request):
        # IN_QUEUE, IN_PROGRESS, then COMPLETED (the job 'never' stays IN_PROGRESS).
        job = request.match_info['job']
        polls[job] += 1
        seen.append({'status': job, 'auth': request.headers.get('Authorization')})
        status = 'IN_PROGRESS' if job == 'never' else ['IN_QUEUE', 'IN_PROGRESS', 'COMPLETED'][min(polls[job], 3) - 1]
        origin = str(request.url.origin())
        return web.json_response({'status': status, 'request_id': job,
                                  'response_url': f'{origin}/queue/flux/requests/{job}'},
                                 status=200 if status == 'COMPLETED' else 202)

    async def queue_result(request):
        job = request.match_info['job']
        seen.append({'result': job, 'auth': request.headers.get('Authorization')})
        return web.json_response({'images': [{'url': f'https://fal.example/{job}.png', 'width': 1024,
                                              'height': 1024, 'content_type': 'image/png'}], 'seed': 7})

    async def cat_png(request):
        return web.Response(body=PNG, content_type='image/png')

    async def upload(request):
        # A file host: multipart/form-data in, the file's URL out.
        parts = {}
        async for part in await request.multipart():
            data = await part.read()
            parts[part.name] = ({'filename': part.filename, 'content_type': part.headers.get('Content-Type'),
                                 'bytes': data} if part.filename else data.decode())
        seen.append({'upload': parts, 'auth': request.headers.get('Authorization')})
        return web.json_response({'url': 'https://files.example/u1'}, status=201)

    async def embeddings(request):
        # An OpenAI embeddings endpoint.
        body = await request.json()
        seen.append({'embed': body, 'auth': request.headers.get('Authorization')})
        return web.json_response({'object': 'list', 'model': body['model'],
                                  'data': [{'object': 'embedding', 'index': 0, 'embedding': [0.1, 0.2, 0.3]}]})

    async def points_query(request):
        # A Qdrant collection's points query endpoint.
        body = await request.json()
        seen.append({'query': body, 'collection': request.match_info['collection'],
                     'key': request.headers.get('api-key')})
        return web.json_response({'status': 'ok', 'time': 0.001, 'result': {'points': [
            {'id': 1, 'version': 0, 'score': 0.91, 'payload': {'text': 'Cats sleep a lot.'}}]}})

    app = web.Application()
    app.router.add_post('/v1/images/generations', images)
    app.router.add_post('/fal/flux', fal_images)
    app.router.add_post('/queue/flux', queue_submit)
    app.router.add_get('/queue/flux/requests/{job}/status', queue_status)
    app.router.add_get('/queue/flux/requests/{job}', queue_result)
    app.router.add_get('/files/cat.png', cat_png)
    app.router.add_post('/upload', upload)
    app.router.add_post('/v1/embeddings', embeddings)
    app.router.add_post('/collections/{collection}/points/query', points_query)
    app.router.add_post('/a2a', a2a)
    app.router.add_get('/page', page)
    app.router.add_get('/search', search)
    app.router.add_route('*', '/echo', echo)
    app.router.add_post('/serp', serp)
    server = TestServer(app)
    await server.start_server()
    try:
        yield str(server.make_url('/')).rstrip('/'), seen
    finally:
        await server.close()


PAGE_TEXT = 'Cats & dogs\nCats sleep a lot.\nDogs\nbark.'
PNG = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\xff\xfe\x00\x01'


# What each search provider answers on /serp (the shapes of Serper, Tavily and Exa).
SERP_ANSWERS = {
    'serper': {'organic': [
        {'title': ' Alpha ', 'link': 'https://Example.COM.:443/a?x=1#frag', 'snippet': ' first ', 'date': '2 days ago'},
        {'title': 'No link', 'snippet': 'missing'},
        {'title': '', 'link': 'http://ex.org:8080', 'snippet': 'ünïcode <b>', 'type': 'news'},
        {'id': 'custom-id', 'link': 'https://news.site/b', 'name': 'Named', 'content': 'c', 'type': 'weird'},
        {'title': 'Over', 'link': 'https://over.example/'},
    ]},
    'tavily': {'results': [{'title': 'T1', 'url': 'https://t.example/1', 'content': 'tavily one', 'score': 0.9},
                           {'url': 'ftp://files.example/x', 'content': 'ftp result'}],
               'organic': [{'title': 'ignored', 'link': 'https://ignored/'}]},
    'exa': {'results': [{'id': 'exa-1', 'title': 'E1', 'url': 'https://e.example/1', 'text': 'exa text',
                         'publishedDate': '2025-05-05'}], 'error_code': 'BROWSING_QUOTA_EXCEEDED'},
}
