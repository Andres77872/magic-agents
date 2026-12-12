"""image_generate_hosted and image_edit_hosted: a model makes or edits an image
through a queued job, and the image is published to a file host (the provider's
URL when that fails). The edit may name only allowed images, and an image named
by an address that is not a web one is the source, published first.

It runs by reference (the library directory) as a node of a parent graph and as
an llm tool. The queue (fal.ai's protocol: submit, status, result, cancel), the
provider's image and the file host are one loopback aiohttp server whose answers
each test scripts.
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from tests.library.helpers import LIBRARY, as_node, as_tool, delivered, offered
from tests.support.openai_wire import OpenAIWire, call, edge, failures, node, reply, run

pytestmark = pytest.mark.asyncio

WEBP = b'RIFF\x1a\x00\x00\x00WEBPVP8 fake image'
MODELS = {'anime': 'm/anime', 'realistic': 'm/real', 'general': 'm/general'}
PARAMETERS = {'quality': 'low', 'image_size': {'width': 1024, 'height': 1024}, 'output_format': 'webp',
              'output_compression': 85, 'num_images': 1, 'enable_safety_checker': False}
GENERATE_INPUTS = {'prompt': 'JSON', 'model': 'JSON', 'models': 'JSON', 'default_model': 'JSON',
                   'queue_endpoint': 'TEXT', 'upload_endpoint': 'TEXT', 'poll_interval': 'JSON', 'timeout': 'JSON'}
HOSTED = 'https://files.example/f/abc.webp'
SOURCE_HOSTED = 'https://files.example/f/source.png'
EDIT_INPUTS = {'prompt': 'JSON', 'image_url': 'JSON', 'model': 'TEXT', 'allowed': 'JSON', 'source': 'JSON',
               'source_filename': 'TEXT', 'queue_endpoint': 'TEXT', 'upload_endpoint': 'TEXT',
               'poll_interval': 'JSON', 'timeout': 'JSON'}
PNG_SOURCE = b'\x89PNG\r\n\x1a\nsource'
SOURCE_URI = 'data:image/png;base64,iVBORw0KGgpzb3VyY2U='


@asynccontextmanager
async def image_services(*, statuses=('IN_QUEUE', 'COMPLETED'), completed_error=None, immediate=False,
                         submit_failures=(), status_failures=(), result=None, media_status=200,
                         host='ok', foreign_queue=False):
    """The queue, the provider's media and the file host.

    ``statuses`` are the job's answers to its status polls (the last one repeats); ``submit_failures`` and
    ``status_failures`` are HTTP statuses answered before the real answer; ``host`` is ``ok``, ``down``
    (500) or ``no-url`` (an answer without a URL).
    """
    seen = []
    polls = list(statuses)
    submit_fail, status_fail = list(submit_failures), list(status_failures)

    def media_url(request):
        return f'{request.url.origin()}/media/img.webp'

    async def submit(request):
        model = request.match_info['model']
        body = await request.json()
        seen.append({'to': 'submit', 'model': model, 'body': body,
                     'auth': request.headers.get('Authorization'), 'type': request.headers.get('Content-Type')})
        if submit_fail:
            return web.json_response({'detail': 'try later'}, status=submit_fail.pop(0))
        if immediate:
            return web.json_response({'images': [{'url': media_url(request), 'width': 512, 'height': 512}]})
        origin = 'https://elsewhere.example' if foreign_queue else str(request.url.origin())
        job = f'{origin}/queue/{model}/requests/r1'
        return web.json_response({'request_id': 'r1', 'status_url': f'{job}/status', 'response_url': job,
                                  'cancel_url': f'{job}/cancel'})

    async def status(request):
        seen.append({'to': 'status', 'auth': request.headers.get('Authorization')})
        if status_fail:
            return web.json_response({'detail': 'busy'}, status=status_fail.pop(0))
        state = polls.pop(0) if len(polls) > 1 else polls[0]
        body = {'status': state}
        if state == 'COMPLETED':
            body['response_url'] = str(request.url).removesuffix('/status')
            if completed_error:
                body['error'] = completed_error
        return web.json_response(body)

    async def answer(request):
        seen.append({'to': 'result', 'auth': request.headers.get('Authorization')})
        if result is not None:
            return web.json_response(result)
        return web.json_response({'images': [{'url': media_url(request), 'width': 1024, 'height': 768}],
                                  'seed': 7})

    async def cancel(request):
        seen.append({'to': 'cancel', 'method': request.method, 'auth': request.headers.get('Authorization')})
        return web.json_response({'status': 'CANCELLATION_REQUESTED'})

    async def media(request):
        seen.append({'to': 'media', 'auth': request.headers.get('Authorization')})
        if media_status != 200:
            return web.json_response({'detail': 'gone'}, status=media_status)
        return web.Response(body=WEBP, content_type='image/webp')

    async def upload(request):
        parts = []
        async for part in await request.multipart():
            data = await part.read()
            parts.append({'name': part.name, 'filename': part.filename,
                          'content_type': part.headers.get('Content-Type') if part.filename else None,
                          'data': data if part.filename else data.decode()})
        seen.append({'to': 'host', 'parts': parts, 'accept': request.headers.get('Accept')})
        if host == 'down':
            return web.json_response({'error': 'down'}, status=500)
        if host == 'no-url':
            return web.json_response({'id': 'abc'}, status=201)
        image = next(part for part in parts if part['filename'])
        return web.json_response({'url': HOSTED if image['filename'].startswith('img.') else SOURCE_HOSTED,
                                  'delete_token': 'secret'}, status=201)

    app = web.Application()
    app.router.add_get('/queue/{model:.+}/requests/{job}/status', status)
    app.router.add_put('/queue/{model:.+}/requests/{job}/cancel', cancel)
    app.router.add_get('/queue/{model:.+}/requests/{job}', answer)
    app.router.add_post('/queue/{model:.+}', submit)
    app.router.add_get('/media/img.webp', media)
    app.router.add_post('/file', upload)
    server = TestServer(app)
    await server.start_server()
    try:
        yield str(server.make_url('')).rstrip('/'), seen
    finally:
        await server.close()


def inputs(base, **extra):
    return {'models': MODELS, 'queue_endpoint': f'{base}/queue', 'upload_endpoint': f'{base}/file',
            'poll_interval': 0.01, **extra}


async def generated(monkeypatch, base, **given):
    monkeypatch.setenv('FAL_AI_API_KEY', 'fal-test')
    values = inputs(base, **given)
    spec = as_node('image_generate_hosted', {name: GENERATE_INPUTS[name] for name in values}, ('result',))
    built, events = await run(spec, graphs=LIBRARY, inputs=values)
    return delivered(built, 'out-result'), events


def failure_of(events):
    (failure,) = [event for event in failures(events) if event['node_id'] == 'custom']
    return failure['error_code'], failure['error_message']


async def test_each_model_name_submits_to_its_model_and_publishes_the_image(monkeypatch):
    for name, model in MODELS.items():
        async with image_services() as (base, seen):
            result, events = await generated(monkeypatch, base, prompt='  a red fox ', model=name)
        assert failures(events) == []
        assert [item['to'] for item in seen] == ['submit', 'status', 'status', 'result', 'media', 'host']
        submit = seen[0]
        assert submit['model'] == model
        assert list(submit['body'].items()) == [('prompt', 'a red fox'), *PARAMETERS.items()]
        assert submit['auth'] == 'Key fal-test' and submit['type'] == 'application/json'
        assert {item['auth'] for item in seen[1:4]} == {'Key fal-test'} and seen[4]['auth'] is None
        assert seen[5] == {'to': 'host', 'accept': 'application/json', 'parts': [
            {'name': 'expires_in', 'filename': None, 'content_type': None, 'data': '4320'},
            {'name': 'max_downloads', 'filename': None, 'content_type': None, 'data': '0'},
            {'name': 'file', 'filename': 'img.webp', 'content_type': 'image/webp', 'data': WEBP}]}
        assert list(result) == ['url', 'prompt', 'width', 'height', 'media_type', 'duration_ms']
        assert result | {'duration_ms': 0} == {'url': HOSTED, 'prompt': 'a red fox', 'width': 1024, 'height': 768,
                                               'media_type': 'image/webp', 'duration_ms': 0}
        assert isinstance(result['duration_ms'], int) and result['duration_ms'] >= 0


async def test_without_a_model_name_the_default_model_makes_the_image(monkeypatch):
    async with image_services() as (base, seen):
        await generated(monkeypatch, base, prompt='a fox')
        await generated(monkeypatch, base, prompt='a fox', default_model='anime')
        await generated(monkeypatch, base, prompt='a fox', model=' Realistic ', default_model='anime')
    assert [item['model'] for item in seen if item['to'] == 'submit'] == ['m/general', 'm/anime', 'm/real']


async def test_an_empty_prompt_or_an_unknown_model_name_fails_before_any_request(monkeypatch):
    async with image_services() as (base, seen):
        _, empty = await generated(monkeypatch, base, prompt='   ')
        _, unknown = await generated(monkeypatch, base, prompt='a fox', model='cartoon')
    assert seen == []
    assert failure_of(empty) == ('IMAGEGEN_INTERNAL_ERROR', 'prompt must be non-empty')
    assert failure_of(unknown) == ('IMAGEGEN_INTERNAL_ERROR',
                                   "Invalid model: 'cartoon'. Must be one of: anime, realistic, general")


async def test_a_job_the_provider_completes_at_once_is_not_polled(monkeypatch):
    async with image_services(immediate=True) as (base, seen):
        result, events = await generated(monkeypatch, base, prompt='a fox')
    assert failures(events) == []
    assert [item['to'] for item in seen] == ['submit', 'media', 'host']
    assert result | {'duration_ms': 0} == {'url': HOSTED, 'prompt': 'a fox', 'width': 512,
                                                        'height': 512, 'media_type': 'image/webp', 'duration_ms': 0}


@pytest.mark.parametrize('host', ['down', 'no-url'])
async def test_an_image_the_file_host_does_not_take_is_the_providers_url(monkeypatch, host):
    async with image_services(host=host) as (base, seen):
        result, events = await generated(monkeypatch, base, prompt='a fox')
    assert failures(events) == []
    assert [item['to'] for item in seen] == ['submit', 'status', 'status', 'result', 'media', 'host']
    assert result['url'] == f'{base}/media/img.webp'
    assert result['media_type'] == 'image/webp'


async def test_an_image_that_cannot_be_downloaded_is_the_providers_url_and_is_not_uploaded(monkeypatch):
    async with image_services(media_status=404) as (base, seen):
        result, events = await generated(monkeypatch, base, prompt='a fox')
    assert failures(events) == []
    assert [item['to'] for item in seen] == ['submit', 'status', 'status', 'result', 'media']
    assert result['url'] == f'{base}/media/img.webp'


async def test_a_completed_job_with_an_error_is_a_failed_job(monkeypatch):
    async with image_services(completed_error='NSFW content') as (base, seen):
        _, events = await generated(monkeypatch, base, prompt='a fox')
    assert [item['to'] for item in seen] == ['submit', 'status', 'status']
    assert failure_of(events) == ('IMAGEGEN_PROVIDER_ERROR', 'The image provider failed to process the queued request.')


async def test_a_status_the_queue_does_not_define_fails_the_job(monkeypatch):
    async with image_services(statuses=('IN_QUEUE', 'FAILED')) as (base, seen):
        _, events = await generated(monkeypatch, base, prompt='a fox')
    assert [item['to'] for item in seen] == ['submit', 'status', 'status']
    assert failure_of(events) == ('IMAGEGEN_PROVIDER_ERROR', 'Unexpected image provider queue status.')


async def test_a_job_past_its_timeout_is_cancelled(monkeypatch):
    async with image_services(statuses=('IN_PROGRESS',)) as (base, seen):
        _, events = await generated(monkeypatch, base, prompt='a slow fox', poll_interval=0.2, timeout=0.5)
    assert [item['to'] for item in seen] == ['submit', 'status', 'status', 'status', 'cancel']
    assert seen[-1] == {'to': 'cancel', 'method': 'PUT', 'auth': 'Key fal-test'}
    assert failure_of(events) == ('IMAGEGEN_TIMEOUT', 'The image generation request timed out.')


async def test_a_rate_limited_submission_is_sent_again_and_a_busy_status_is_asked_again(monkeypatch):
    async with image_services(submit_failures=[429], status_failures=[503]) as (base, seen):
        result, events = await generated(monkeypatch, base, prompt='a fox')
    assert failures(events) == []
    assert [item['to'] for item in seen] == ['submit', 'submit', 'status', 'status', 'status', 'result',
                                             'media', 'host']
    assert result['url'] == HOSTED


async def test_a_submission_rejected_with_an_error_the_queue_explains_fails_with_its_detail(monkeypatch):
    async with image_services(submit_failures=[422]) as (base, seen):
        _, invalid = await generated(monkeypatch, base, prompt='a fox')
    async with image_services(submit_failures=[401]) as (base, seen):
        _, refused = await generated(monkeypatch, base, prompt='a fox')
    async with image_services(submit_failures=[500]) as (base, seen):
        _, broken = await generated(monkeypatch, base, prompt='a fox')
    assert failure_of(invalid) == ('IMAGEGEN_INVALID_PROMPT', 'try later')
    assert failure_of(refused) == ('IMAGEGEN_PROVIDER_INVALID', 'The image provider returned an authentication error.')
    assert failure_of(broken) == ('IMAGEGEN_PROVIDER_ERROR', 'The image provider returned status 500.')
    assert [item['to'] for item in seen] == ['submit']


async def test_a_queue_url_on_another_origin_is_not_followed(monkeypatch):
    async with image_services(foreign_queue=True) as (base, seen):
        _, events = await generated(monkeypatch, base, prompt='a fox')
    assert [item['to'] for item in seen] == ['submit']
    assert failure_of(events) == ('IMAGEGEN_PROVIDER_ERROR', 'Invalid queue URL from image provider.')


async def test_a_result_without_images_fails(monkeypatch):
    async with image_services(result={'images': []}) as (base, seen):
        _, events = await generated(monkeypatch, base, prompt='a fox')
    assert failure_of(events) == ('IMAGEGEN_PROVIDER_ERROR', 'No images returned by the image generation provider.')


GENERATE_TOOL = {
    'tool_name': 'generate_image', 'tool_description': 'Generates an image.',
    'tool_parameters': {'type': 'object', 'properties': {
        'prompt': {'type': 'string', 'description': 'What the image shows.'},
        'model': {'enum': ['anime', 'realistic', 'general'], 'description': 'Visual style.'}},
        'required': ['prompt']}}


def as_image_tool(base):
    fixed = {'models': MODELS, 'queue_endpoint': f'{base}/queue', 'upload_endpoint': f'{base}/file',
             'poll_interval': 0.01, 'default_model': 'realistic'}
    nodes = [node(f'in-{name}', 'user_input', {'input': name, 'port': 'TEXT' if isinstance(value, str) and
                                               name.endswith('endpoint') else 'JSON'})
             for name, value in fixed.items()]
    edges = [edge(f'fix-{name}', f'in-{name}', 'value', 'custom', name) for name in fixed]
    spec = as_tool('image_generate_hosted', extra_nodes=nodes, extra_edges=edges)
    next(n for n in spec['nodes'] if n['id'] == 'custom')['data'].update(GENERATE_TOOL)
    return spec, fixed


async def test_as_a_tool_the_model_reads_the_published_image_or_the_failure(monkeypatch):
    monkeypatch.setenv('FAL_AI_API_KEY', 'fal-test')
    async with image_services() as (base, seen):
        wire = OpenAIWire(reply(None, calls=[call('c1', 'generate_image', {'prompt': 'a fox'}),
                                             call('c2', 'generate_image', {'prompt': '  '}),
                                             call('c3', 'generate_image', {'prompt': 'a fox', 'model': 'cartoon'})]),
                          reply('Here it is.')).install(monkeypatch)
        spec, fixed = as_image_tool(base)
        built, events = await run(spec, graphs=LIBRARY, inputs=fixed)
    tool = offered(wire.requests[0], 'generate_image')['function']
    assert tool['parameters'] == GENERATE_TOOL['tool_parameters']
    assert [item['model'] for item in seen if item['to'] == 'submit'] == ['m/real']
    first, second, third = [message['content'] for message in wire.requests[1]['messages']
                            if message['role'] == 'tool']
    # The result is the object, serialized as a tool's object result is (keys in their order).
    image = json.loads(first)
    assert first == json.dumps(image) and list(image) == ['url', 'prompt', 'width', 'height', 'media_type',
                                                          'duration_ms']
    assert image['url'] == HOSTED and image['prompt'] == 'a fox' and image['media_type'] == 'image/webp'
    assert second == json.dumps({'error': 'prompt must be non-empty', 'type': 'ImageGenError'})
    # A model name outside the tool's enum is refused by the tool's parameters, before the graph runs.
    assert json.loads(third)['type'] == 'ValueError' and 'cartoon' in json.loads(third)['error']
    assert delivered(built, 'out') == 'Here it is.'


# ── image_edit_hosted ────────────────────────────────────────────────────


async def edited(monkeypatch, base, **given):
    monkeypatch.setenv('FAL_AI_API_KEY', 'fal-test')
    values = {'model': 'm/edit', 'queue_endpoint': f'{base}/queue', 'upload_endpoint': f'{base}/file',
              'poll_interval': 0.01, **given}
    spec = as_node('image_edit_hosted', {name: EDIT_INPUTS[name] for name in values}, ('result',))
    built, events = await run(spec, graphs=LIBRARY, inputs=values)
    return delivered(built, 'out-result'), events


async def test_an_edit_submits_the_prompt_and_the_image_and_publishes_the_result(monkeypatch):
    async with image_services() as (base, seen):
        result, events = await edited(monkeypatch, base, prompt=' make it blue ',
                                      image_url='HTTPS://Example.COM:443/a cat.png')
    assert failures(events) == []
    assert [item['to'] for item in seen] == ['submit', 'status', 'status', 'result', 'media', 'host']
    # The image's address as a URL parser writes it: lowercase scheme and host, no default port, escapes.
    image_url = 'https://example.com/a%20cat.png'
    assert seen[0]['model'] == 'm/edit'
    assert list(seen[0]['body'].items()) == [('prompt', 'make it blue'), *PARAMETERS.items(),
                                             ('image_urls', [image_url])]
    assert list(result) == ['url', 'prompt', 'width', 'height', 'media_type', 'duration_ms', 'source_image_url',
                            'provider_url']
    assert result | {'duration_ms': 0} == {
        'url': HOSTED, 'prompt': 'make it blue', 'width': 1024, 'height': 768, 'media_type': 'image/webp',
        'duration_ms': 0, 'source_image_url': image_url, 'provider_url': f'{base}/media/img.webp'}


async def test_an_edit_names_only_an_allowed_image(monkeypatch):
    allowed = ['https://files.example/f/fox.webp']
    async with image_services() as (base, seen):
        _, refused = await edited(monkeypatch, base, prompt='blue', image_url='https://elsewhere.example/x.png',
                                  allowed=allowed)
        assert seen == []
        result, events = await edited(monkeypatch, base, prompt='blue', image_url=allowed[0], allowed=allowed)
    assert failure_of(refused) == ('image_edit_source_unauthorized',
                                   'Use an image from the original input or an earlier turn.')
    assert failures(events) == [] and seen[0]['body']['image_urls'] == allowed
    assert result['source_image_url'] == allowed[0]


@pytest.mark.parametrize('name', ['/resources/r1', SOURCE_URI])
async def test_an_image_named_by_an_address_that_is_not_a_web_one_is_the_source_published_first(monkeypatch,
                                                                                                name):
    async with image_services() as (base, seen):
        result, events = await edited(monkeypatch, base, prompt='blue', image_url=name, allowed=['/resources/r1'],
                                      source=SOURCE_URI, source_filename='thread-edit-source-m1.png')
    assert failures(events) == []
    assert [item['to'] for item in seen] == ['host', 'submit', 'status', 'status', 'result', 'media', 'host']
    assert seen[0] == {'to': 'host', 'accept': 'application/json', 'parts': [
        {'name': 'expires_in', 'filename': None, 'content_type': None, 'data': '4320'},
        {'name': 'max_downloads', 'filename': None, 'content_type': None, 'data': '0'},
        {'name': 'file', 'filename': 'thread-edit-source-m1.png', 'content_type': 'image/png', 'data': PNG_SOURCE}]}
    assert seen[1]['body']['image_urls'] == [SOURCE_HOSTED]
    assert (result['url'], result['source_image_url']) == (HOSTED, SOURCE_HOSTED)


@pytest.mark.parametrize('host, message', [
    ('down', 'Image publish failed with status 500.'),
    ('no-url', 'Invalid response from image publish service.'),
])
async def test_a_source_the_file_host_does_not_take_fails_the_edit(monkeypatch, host, message):
    async with image_services(host=host) as (base, seen):
        _, events = await edited(monkeypatch, base, prompt='blue', image_url='/resources/r1', source=SOURCE_URI)
    assert [item['to'] for item in seen] == ['host']
    assert failure_of(events) == ('IMAGEGEN_PUBLISH_ERROR', message)


async def test_an_edit_without_a_prompt_or_a_web_address_fails_and_the_source_is_published_before_the_check(
        monkeypatch):
    async with image_services() as (base, seen):
        _, no_prompt = await edited(monkeypatch, base, prompt='  ', image_url='https://example.com/cat.png')
        _, no_address = await edited(monkeypatch, base, prompt='blue', image_url='/resources/r1')
        assert seen == []
        _, published_first = await edited(monkeypatch, base, prompt='  ', image_url='/resources/r1',
                                          source=SOURCE_URI)
    assert failure_of(no_prompt) == ('IMAGEGEN_INTERNAL_ERROR', 'prompt must be non-empty')
    assert failure_of(no_address) == ('IMAGEGEN_INTERNAL_ERROR', 'image_url must be an http or https URL')
    assert [item['to'] for item in seen] == ['host']
    assert failure_of(published_first) == ('IMAGEGEN_INTERNAL_ERROR', 'prompt must be non-empty')


async def test_an_edit_job_fails_as_a_generation_job_does_with_the_editing_providers_words(monkeypatch):
    async with image_services(result={'images': []}) as (base, seen):
        _, empty = await edited(monkeypatch, base, prompt='blue', image_url='https://example.com/cat.png')
    async with image_services(statuses=('IN_PROGRESS',)) as (base, seen):
        _, slow = await edited(monkeypatch, base, prompt='blue', image_url='https://example.com/cat.png',
                               poll_interval=0.2, timeout=0.5)
    assert failure_of(empty) == ('IMAGEGEN_PROVIDER_ERROR', 'No images returned by the image editing provider.')
    assert [item['to'] for item in seen][-1] == 'cancel'
    assert failure_of(slow) == ('IMAGEGEN_TIMEOUT', 'The image generation request timed out.')
