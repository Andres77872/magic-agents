"""The ``store`` node: a key-value store scoped to the run's conversation.

The host gives build() the backend (``store=``); the node reads the scope
(the conversation id) from the run. Values outlive the run: a later run of
the same conversation reads them, another conversation does not.
"""
from __future__ import annotations

import copy
import json

import pytest

from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.kv_store import MemoryKeyValueStore
from magic_agents.spec import GraphValidationError
from tests.support.openai_wire import OpenAIWire, call, edge, failures, llm_graph, node, reply

pytestmark = pytest.mark.asyncio


async def run(spec: dict, store, *, chat='chat-1', message='hi', **build_kwargs):
    built = build(copy.deepcopy(spec), message=message, store=store, **build_kwargs)
    events = [event async for event in run_agent(built, id_chat=chat, lifecycle_events=True)]
    return built, events


def ended(built, end_id: str):
    return built.nodes[end_id].inputs.get('handle_flow_input')


def put_then_get(key: str = 'page', value=None, ttl=None) -> dict:
    """A named input ``value`` is saved under ``key``, then read back."""
    put = {'operation': 'put'} if ttl is None else {'operation': 'put', 'ttl': ttl}
    return {'schema_version': 2, 'nodes': [
        node('value', 'user_input', {'input': 'value', 'port': 'JSON', 'default': value}),
        node('key', 'constant', {'value': key}),
        node('save', 'store', put), node('load', 'store'),
        node('out', 'end', {'output': 'value'}), node('gone', 'end', {'output': 'missing'}),
    ], 'edges': [
        edge('k', 'key', 'value', 'save', 'key'), edge('v', 'value', 'value', 'save', 'value'),
        edge('then', 'save', 'key', 'load', 'key'),
        edge('o', 'load', 'value', 'out', 'input'), edge('m', 'load', 'missing', 'gone', 'input'),
    ]}


def get_only(key: str = 'page') -> dict:
    return {'schema_version': 2, 'nodes': [
        node('in', 'user_input'), node('key', 'parser', {'text': key}), node('load', 'store'),
        node('out', 'end', {'output': 'value'}), node('gone', 'end', {'output': 'missing'}),
    ], 'edges': [
        edge('t', 'in', 'message', 'key', 'trigger'), edge('k', 'key', 'text', 'load', 'key'),
        edge('o', 'load', 'value', 'out', 'input'), edge('m', 'load', 'missing', 'gone', 'input'),
    ]}


def completed(events) -> bool:
    return events[-1]['type'] == 'run.completed'


async def test_a_value_put_is_read_back_in_the_same_run():
    store = MemoryKeyValueStore()
    built, events = await run(put_then_get(value={'url': 'https://example.test', 'lines': ['a', 'b']}), store)
    assert completed(events), failures(events)
    assert ended(built, 'out') == {'url': 'https://example.test', 'lines': ['a', 'b']}
    assert ended(built, 'gone') is None


async def test_a_later_run_of_the_same_conversation_reads_it_and_another_conversation_does_not():
    store = MemoryKeyValueStore()
    await run(put_then_get(value='saved text'), store, chat='chat-1')
    later, events = await run(get_only(), store, chat='chat-1')
    assert completed(events), failures(events)
    assert ended(later, 'out') == 'saved text'
    other, events = await run(get_only(), store, chat='chat-2')
    assert completed(events), failures(events)
    assert ended(other, 'out') is None
    assert ended(other, 'gone') == 'page'


async def test_a_missing_key_takes_the_missing_route_and_the_run_completes():
    built, events = await run(get_only('never-saved'), MemoryKeyValueStore())
    assert completed(events), failures(events)
    assert failures(events) == []
    assert ended(built, 'gone') == 'never-saved'
    assert ended(built, 'out') is None


async def test_a_value_past_its_ttl_is_missing():
    now = [1000.0]
    store = MemoryKeyValueStore(clock=lambda: now[0])
    await run(put_then_get(value='short-lived', ttl=60), store)
    now[0] += 59
    before, _ = await run(get_only(), store)
    assert ended(before, 'out') == 'short-lived'
    now[0] += 2
    after, events = await run(get_only(), store)
    assert completed(events)
    assert ended(after, 'gone') == 'page'


async def test_delete_and_list_keys():
    store = MemoryKeyValueStore()
    for key in ('page:b', 'page:a', 'note'):
        await run(put_then_get(key=key, value=key.upper()), store)
    spec = {'schema_version': 2, 'nodes': [
        node('in', 'user_input'), node('prefix', 'parser', {'text': 'page:'}),
        node('key', 'parser', {'text': 'page:a'}),
        node('drop', 'store', {'operation': 'delete'}), node('list', 'store', {'operation': 'list'}),
        node('deleted', 'end', {'output': 'deleted'}), node('keys', 'end', {'output': 'keys'}),
    ], 'edges': [
        edge('t1', 'in', 'message', 'key', 'trigger'), edge('k', 'key', 'text', 'drop', 'key'),
        edge('d', 'drop', 'deleted', 'deleted', 'input'),
        edge('t2', 'drop', 'deleted', 'prefix', 'trigger'), edge('p', 'prefix', 'text', 'list', 'prefix'),
        edge('l', 'list', 'keys', 'keys', 'input'),
    ]}
    built, events = await run(spec, store)
    assert completed(events), failures(events)
    assert ended(built, 'deleted') is True
    assert ended(built, 'keys') == ['page:b']
    again, _ = await run(spec, store)
    assert ended(again, 'deleted') is False


async def test_entries_gives_every_value_under_a_prefix():
    clock = [0.0]
    store = MemoryKeyValueStore(clock=lambda: clock[0])
    for key, value, ttl in (('page:b', {'n': 2}, None), ('page:a', 'one', None), ('note', 3, None),
                            ('page:old', 'expired', 5)):
        await run(put_then_get(key=key, value=value, ttl=ttl), store)
    clock[0] = 10.0
    spec = {'schema_version': 2, 'nodes': [
        node('in', 'user_input'), node('prefix', 'parser', {'text': 'page:'}),
        node('all', 'store', {'operation': 'entries'}), node('out', 'end', {'output': 'entries'}),
    ], 'edges': [
        edge('t', 'in', 'message', 'prefix', 'trigger'), edge('p', 'prefix', 'text', 'all', 'prefix'),
        edge('e', 'all', 'entries', 'out', 'input'),
    ]}
    built, events = await run(spec, store)
    assert completed(events), failures(events)
    # Sorted by key; an expired value is not there.
    assert list(ended(built, 'out').items()) == [('page:a', 'one'), ('page:b', {'n': 2})]
    other, _ = await run(spec, store, chat='chat-2')
    assert ended(other, 'out') == {}


async def test_tool_calls_of_one_run_share_the_store(monkeypatch):
    def tool(name: str, description: str, body: list, edges: list, properties: dict) -> dict:
        return node(name, 'inner', {
            'tool_mode': True, 'tool_name': name, 'tool_description': description,
            'tool_parameters': {'type': 'object', 'properties': properties, 'required': sorted(properties)},
            'flow': {'schema_version': 2, 'nodes': [node('args', 'user_input'), *body], 'edges': edges}})

    remember = tool('remember', 'Save a note.', [
        node('key', 'parser', {'text': 'note:{{ a.name }}'}), node('value', 'parser', {'text': '{{ a.text }}'}),
        node('save', 'store', {'operation': 'put'}), node('done', 'parser', {'text': 'saved {{ k }}'}),
        node('end', 'end')], [
        edge('a1', 'args', 'message', 'key', 'a'), edge('a2', 'args', 'message', 'value', 'a'),
        edge('k', 'key', 'text', 'save', 'key'), edge('v', 'value', 'text', 'save', 'value'),
        edge('s', 'save', 'key', 'done', 'k'), edge('e', 'done', 'text', 'end', 'input')],
        {'name': {'type': 'string'}, 'text': {'type': 'string'}})
    recall = tool('recall', 'Read a note.', [
        node('key', 'parser', {'text': 'note:{{ a.name }}'}), node('load', 'store'),
        node('found', 'end'), node('nothing', 'parser', {'text': 'no note {{ k }}'}), node('none', 'end')], [
        edge('a1', 'args', 'message', 'key', 'a'), edge('k', 'key', 'text', 'load', 'key'),
        edge('f', 'load', 'value', 'found', 'input'), edge('m', 'load', 'missing', 'nothing', 'k'),
        edge('n', 'nothing', 'text', 'none', 'input')],
        {'name': {'type': 'string'}})
    wire = OpenAIWire(
        reply(calls=[call('c1', 'remember', {'name': 'x', 'text': 'the note'})]),
        reply(calls=[call('c2', 'recall', {'name': 'x'}), call('c3', 'recall', {'name': 'y'})]),
        reply('done'),
    ).install(monkeypatch)
    spec = llm_graph({'stream': False}, tools=[remember, recall])
    built, events = await run(spec, MemoryKeyValueStore())
    assert completed(events), failures(events)
    results = {message['tool_call_id']: json.loads(message['content']) for message in wire.requests[2]['messages']
               if message['role'] == 'tool'}
    assert results == {'c1': 'saved note:x', 'c2': 'the note', 'c3': 'no note note:y'}


async def test_a_value_larger_than_the_backend_takes_is_a_typed_failure():
    store = MemoryKeyValueStore(max_value_bytes=8)
    spec = put_then_get(value='0123456789')
    save = next(item for item in spec['nodes'] if item['id'] == 'save')
    save['data']['policy'] = {'on_error': 'route'}
    spec['nodes'].append(node('why', 'end', {'output': 'error'}))
    spec['edges'].append(edge('err', 'save', 'error', 'why', 'input'))
    built, events = await run(spec, store)
    error = ended(built, 'why')
    assert error['code'] == 'STORE_VALUE_TOO_LARGE'
    assert error['details'] == {'bytes': 12, 'max_value_bytes': 8}
    assert await store.get('chat-1', 'page') is None


async def test_a_run_without_a_conversation_fails_with_a_code():
    built = build(copy.deepcopy(get_only()), message='hi', store=MemoryKeyValueStore())
    events = [event async for event in run_agent(built, lifecycle_events=True)]
    assert events[-1]['type'] == 'run.failed'
    assert [failure.get('error_code') for failure in failures(events)] == ['STORE_NO_CONVERSATION']


async def test_build_refuses_a_store_node_without_a_backend():
    with pytest.raises(GraphValidationError) as refused:
        build(copy.deepcopy(get_only()), message='hi')
    assert [error['code'] for error in refused.value.errors] == ['STORE_UNBOUND']


async def test_a_store_node_in_a_subgraph_needs_the_backend_too():
    spec = {'schema_version': 2, 'nodes': [
        node('in', 'user_input'), node('sub', 'inner', {'flow': get_only()}), node('out', 'end')],
        'edges': [edge('a', 'in', 'message', 'sub', 'input'), edge('b', 'sub', 'value', 'out', 'input')]}
    with pytest.raises(GraphValidationError) as refused:
        build(copy.deepcopy(spec), message='hi')
    assert [error['code'] for error in refused.value.errors] == ['STORE_UNBOUND']
