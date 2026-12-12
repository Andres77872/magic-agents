"""structured_output.on_unsupported: what an llm does when its provider path has
no structured-output mechanism (magic-llm refuses before sending,
PROVIDER_FEATURE_UNSUPPORTED). ``fail`` (the default) fails the node;
``json_output`` asks once more without the option, the schema stated in a system
message, and validates the reply against the same schema. The content event's
extras record the path.

The DeepSeek path (an OpenAI-compatible base URL on api.deepseek.com) has no
schema mechanism; the HTTP client is scripted, nothing leaves the process.
"""
from __future__ import annotations

import json

import pytest

from magic_agents.node_system.NodeLLM import STRUCTURED_OUTPUT_JSON_INSTRUCTION
from tests.support.openai_wire import OpenAIWire, chunks, edge, failures, node, of_type, out, reply, run

pytestmark = pytest.mark.asyncio

SCHEMA = {'type': 'object', 'properties': {'n': {'type': 'integer'}}, 'required': ['n'], 'additionalProperties': False}
DEEPSEEK = 'https://api.deepseek.com/v1'


def graph(structured_output, *, stream=False, base_url=DEEPSEEK, system=None):
    nodes = [node('in', 'user_input'),
             node('model', 'client', {'engine': 'openai', 'model': 'm',
                                      'api_info': {'api_key': 'test-only', 'base_url': base_url}}),
             node('llm', 'llm', {'stream': stream, 'structured_output': structured_output}),
             node('out', 'end', {'output': 'structured'})]
    edges = [edge('a', 'in', 'message', 'llm', 'message'), edge('b', 'model', 'client', 'llm', 'client'),
             edge('c', 'llm', 'structured', 'out', 'input')]
    if system is not None:
        nodes.append(node('rules', 'text', {'text': system}))
        edges.append(edge('d', 'rules', 'text', 'llm', 'system'))
    return {'schema_version': 2, 'nodes': nodes, 'edges': edges}


def answer(text, stream):
    return chunks({'content': text}) if stream else reply(text)


def extras(events):
    return [event['content'].extras for event in of_type(events, 'content') if event['content'].extras]


async def test_by_default_the_node_fails_before_any_request(monkeypatch):
    wire = OpenAIWire().install(monkeypatch)
    _, events = await run(graph({'schema': SCHEMA}))
    assert [(f['error_type'], f.get('error_code')) for f in failures(events)] == [
        ('UnsupportedFeatureError', 'PROVIDER_FEATURE_UNSUPPORTED')]
    assert wire.requests == []


@pytest.mark.parametrize('stream', [False, True])
async def test_json_output_states_the_schema_and_validates_the_reply(monkeypatch, stream):
    wire = OpenAIWire(answer('```json\n{"n": 3}\n```', stream)).install(monkeypatch)
    built, events = await run(graph({'schema': SCHEMA, 'on_unsupported': 'json_output'}, stream=stream,
                                    system='Count things.'))
    assert failures(events) == []
    [request] = wire.requests
    assert 'response_format' not in request
    assert [(m['role'], m['content']) for m in request['messages']] == [
        ('system', 'Count things.'),
        ('system', f'{STRUCTURED_OUTPUT_JSON_INSTRUCTION}\n{json.dumps(SCHEMA)}'),
        ('user', 'hi')]
    assert out(built, 'handle_structured_output') == {'n': 3}
    assert extras(events) == [{'structured_output': {
        'path': 'json_output', 'unsupported': {'provider': 'deepseek', 'feature': 'structured_output'}}}]


async def test_the_instruction_written_on_the_node_replaces_the_default(monkeypatch):
    wire = OpenAIWire(reply('{"n": 1}')).install(monkeypatch)
    await run(graph({'schema': SCHEMA, 'on_unsupported': 'json_output', 'instruction': 'Answer as JSON:'}))
    assert wire.requests[0]['messages'][0]['content'] == f'Answer as JSON:\n{json.dumps(SCHEMA)}'


async def test_a_reply_that_breaks_the_schema_fails_like_a_native_one(monkeypatch):
    OpenAIWire(reply('{"n": "three"}')).install(monkeypatch)
    built, events = await run(graph({'schema': SCHEMA, 'on_unsupported': 'json_output'}))
    assert [f.get('error_code') for f in failures(events)] == ['STRUCTURED_OUTPUT_INVALID']
    assert out(built, 'handle_structured_output') is None


async def test_a_provider_with_the_mechanism_uses_it_and_records_the_native_path(monkeypatch):
    wire = OpenAIWire(reply('{"n": 2}')).install(monkeypatch)
    built, events = await run(graph({'schema': SCHEMA, 'on_unsupported': 'json_output'},
                                    base_url='https://api.openai.com/v1'))
    assert failures(events) == []
    assert wire.requests[0]['response_format']['type'] == 'json_schema'
    assert out(built, 'handle_structured_output') == {'n': 2}
    assert extras(events) == [{'structured_output': {'path': 'native'}}]
