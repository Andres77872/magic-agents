"""The run's conversation reaches an llm only by a wire.

The chat input (the user_input node without ``data.input``) emits the history
build() got on its ``history`` port (MESSAGES). An llm takes a conversation on
its ``chat`` input: a chat node's output, or that list. A subgraph gets one only
through its inner node's ``history`` input. A version 1 graph gets these edges
from migrate_v1_to_v2. Graphs run on a real MagicLLM ``openai`` client whose
HTTP client is scripted; the assertions read the requests it sent.
"""
from __future__ import annotations

import copy
import json

import pytest

from magic_agents.spec import GraphValidationError, migrate_v1_to_v2
from magic_agents.util.aio import wait_for
from tests.support.openai_wire import (OpenAIWire, call, chunks, edge, failures, llm_graph, node, out, reply, run,
                                       stream_call)

pytestmark = pytest.mark.asyncio

HISTORY = [{'role': 'user', 'content': 'u1'}, {'role': 'assistant', 'content': 'a1'}]
ASK = {'type': 'function', 'function': {'name': 'ask_user', 'description': 'Ask the person a question.',
                                         'parameters': {'type': 'object', 'properties': {'q': {'type': 'string'}}}}}


def sent(request):
    return [(message['role'], message.get('content')) for message in request['messages']]


def wired(spec):
    """``spec`` with the chat input's history wired to the llm's chat input."""
    spec = copy.deepcopy(spec)
    spec['edges'].append(edge('e-history', 'in', 'history', 'llm', 'chat'))
    return spec


def codes(error):
    return [item['code'] for item in error.value.errors]


async def test_the_chat_inputs_history_wired_to_the_llm_gives_it_the_conversation(monkeypatch):
    wire = OpenAIWire(reply('a2')).install(monkeypatch)
    built, events = await run(wired(llm_graph({'stream': False})), message='now', history_messages=HISTORY)
    assert failures(events) == []
    assert sent(wire.requests[0]) == [('user', 'u1'), ('assistant', 'a1'), ('user', 'now')]
    assert out(built, 'handle_generated_content') == 'a2'


async def test_without_the_wire_the_llm_has_no_conversation(monkeypatch):
    wire = OpenAIWire(reply('a2')).install(monkeypatch)
    _, events = await run(llm_graph({'stream': False}), message='now', history_messages=HISTORY)
    assert failures(events) == []
    assert sent(wire.requests[0]) == [('user', 'now')]


async def test_there_is_no_default_window_and_max_messages_counts_the_message_and_keeps_whole_turns(monkeypatch):
    history = [{'role': 'user' if index % 2 == 0 else 'assistant', 'content': f'm{index}'} for index in range(60)]
    wire = OpenAIWire(reply('all'), reply('five'), reply('four')).install(monkeypatch)
    await run(wired(llm_graph({'stream': False})), message='now', history_messages=history)
    assert len(wire.requests[0]['messages']) == 61
    await run(wired(llm_graph({'stream': False, 'max_messages': 5})), message='now', history_messages=history)
    assert sent(wire.requests[1]) == [('user', 'm56'), ('assistant', 'm57'), ('user', 'm58'), ('assistant', 'm59'),
                                      ('user', 'now')]
    # Four: the m56 turn does not fit whole, so it is left out whole.
    await run(wired(llm_graph({'stream': False, 'max_messages': 4})), message='now', history_messages=history)
    assert sent(wire.requests[2]) == [('user', 'm58'), ('assistant', 'm59'), ('user', 'now')]


async def test_a_messages_input_can_carry_the_conversation_too(monkeypatch):
    spec = llm_graph({'stream': False})
    spec['nodes'].append(node('earlier', 'user_input', {'input': 'earlier', 'port': 'MESSAGES'}))
    spec['edges'].append(edge('e-earlier', 'earlier', 'value', 'llm', 'chat'))
    wire = OpenAIWire(reply('a2')).install(monkeypatch)
    _, events = await run(spec, message='now', inputs={'earlier': HISTORY})
    assert failures(events) == []
    assert sent(wire.requests[0]) == [('user', 'u1'), ('assistant', 'a1'), ('user', 'now')]


async def test_a_chat_input_that_is_not_a_conversation_fails_at_once(monkeypatch):
    spec = llm_graph({'stream': False})
    spec['nodes'].append(node('earlier', 'user_input', {'input': 'earlier', 'port': 'ANY'}))
    spec['edges'].append(edge('e-earlier', 'earlier', 'value', 'llm', 'chat'))
    wire = OpenAIWire().install(monkeypatch)
    _, events = await wait_for(run(spec, message='now', inputs={'earlier': ['not a message']}), 10)
    assert [(item['node_id'], item['error_code']) for item in failures(events)] == [('llm', 'LLM_CHAT_INVALID')]
    assert wire.requests == []


async def test_an_llm_with_nothing_to_answer_fails_at_once(monkeypatch):
    """A system prompt and a conversation that ends with the model's turn: no user message, no tool results."""
    spec = {'schema_version': 2, 'nodes': [
        node('in', 'user_input'), node('model', 'client', {'engine': 'openai', 'model': 'fake',
                                                           'api_info': {'api_key': 'test-only'}}),
        node('rules', 'parser', {'text': 'Be brief.'}), node('llm', 'llm', {'stream': False}),
        node('out', 'end', {'output': 'reply'})],
        'edges': [edge('a', 'in', 'history', 'llm', 'chat'), edge('b', 'model', 'client', 'llm', 'client'),
                  edge('c', 'in', 'message', 'rules', 'ignored'), edge('d', 'rules', 'text', 'llm', 'system'),
                  edge('e', 'llm', 'content', 'out', 'input')]}
    wire = OpenAIWire().install(monkeypatch)
    _, events = await wait_for(run(spec, message='', history_messages=HISTORY), 10)
    [failure] = failures(events)
    assert (failure['node_id'], failure['error_code']) == ('llm', 'LLM_INPUT_MISSING')
    assert wire.requests == []


@pytest.mark.parametrize('stream', [False, True])
async def test_a_caller_run_tool_continues_without_a_chat_node(monkeypatch, stream):
    spec = wired(llm_graph({'stream': stream}, outputs=('content', 'tool_calls'),
                           tools=[node('ask', 'node_tool', {'tool': ASK})]))
    first = (chunks({'tool_calls': [stream_call(0, 'c1', 'ask_user', {'q': 'Which?'})]}) if stream
             else reply(None, calls=[call('c1', 'ask_user', {'q': 'Which?'})]))
    OpenAIWire(first).install(monkeypatch)
    built, _ = await run(spec, message='hello')
    envelope = out(built, 'handle-tool-calls')
    history = [{'role': 'user', 'content': 'hello'}, *envelope['messages'],
               {'role': 'tool', 'tool_call_id': 'c1', 'content': 'The second one.'}]
    wire = OpenAIWire(chunks({'content': 'Done.'}) if stream else reply('Done.')).install(monkeypatch)
    built, events = await wait_for(run(spec, message=None, history_messages=history), 10)
    assert failures(events) == []
    assert [(m['role'], m.get('tool_call_id')) for m in wire.requests[0]['messages']] == [
        ('user', None), ('assistant', None), ('tool', 'c1')]
    assert out(built, 'handle_generated_content') == 'Done.'
    assert out(built, 'handle-tool-calls')['tool_calls'] == []


async def test_a_continuation_on_a_graph_that_takes_no_conversation_fails_at_build(monkeypatch):
    spec = llm_graph({'stream': False}, outputs=('content', 'tool_calls'), tools=[node('ask', 'node_tool', {'tool': ASK})])
    history = [{'role': 'user', 'content': 'hello'},
               {'role': 'assistant', 'content': None, 'tool_calls': [call('c1', 'ask_user')]},
               {'role': 'tool', 'tool_call_id': 'c1', 'content': 'x'}]
    wire = OpenAIWire().install(monkeypatch)
    with pytest.raises(GraphValidationError) as error:
        await run(spec, message=None, history_messages=history)
    assert codes(error) == ['HISTORY_NOT_CONNECTED']
    assert wire.requests == []


async def test_no_message_for_an_llm_that_takes_the_chat_message_fails_at_build(monkeypatch):
    wire = OpenAIWire().install(monkeypatch)
    with pytest.raises(GraphValidationError) as error:
        await run(wired(llm_graph({'stream': False})), message=None, history_messages=HISTORY)
    assert codes(error) == ['MESSAGE_NOT_GIVEN']
    assert wire.requests == []


# ── version 1 graphs ─────────────────────────────────────────────────────


V1 = {'nodes': [{'id': 'input', 'type': 'user_input'},
                {'id': 'client', 'type': 'client', 'data': {'engine': 'openai', 'model': 'fake',
                                                            'api_info': {'api_key': 'test-only'}}},
                {'id': 'llm', 'type': 'llm', 'data': {'stream': False}},
                {'id': 'end', 'type': 'end'}],
      'edges': [{'id': 'e1', 'source': 'input', 'target': 'llm', 'sourceHandle': 'handle_user_message',
                 'targetHandle': 'handle_user_message'},
                {'id': 'e2', 'source': 'client', 'target': 'llm', 'sourceHandle': 'handle-client-provider',
                 'targetHandle': 'handle-client-provider'},
                {'id': 'e3', 'source': 'llm', 'target': 'end', 'sourceHandle': 'handle_generated_content',
                 'targetHandle': 'handle_flow_input'}]}


async def test_the_v1_bridge_wires_the_history_of_an_llm_without_a_chat_and_runs_like_the_v2_graph(monkeypatch):
    migrated = migrate_v1_to_v2(copy.deepcopy(V1))
    assert [item for item in migrated['edges'] if item['target'] == 'llm' and item['targetHandle'] == 'chat'] == [
        {'id': 'history-llm', 'source': 'input', 'sourceHandle': 'history', 'target': 'llm', 'targetHandle': 'chat'}]
    wire = OpenAIWire(reply('a2'), reply('a2')).install(monkeypatch)
    _, v1_events = await run(V1, message='now', history_messages=HISTORY)
    _, v2_events = await run(migrated, message='now', history_messages=HISTORY)
    assert failures(v1_events) == failures(v2_events) == []
    assert wire.requests[0] == wire.requests[1]
    assert sent(wire.requests[0]) == [('user', 'u1'), ('assistant', 'a1'), ('user', 'now')]


async def test_the_v1_bridge_adds_nothing_where_a_chat_is_wired(monkeypatch):
    v1 = copy.deepcopy(V1)
    v1['nodes'].append({'id': 'chat', 'type': 'chat'})
    v1['edges'][0] = {'id': 'e1', 'source': 'input', 'target': 'chat', 'sourceHandle': 'handle_user_message',
                      'targetHandle': 'handle_user_message'}
    v1['edges'].append({'id': 'e4', 'source': 'chat', 'target': 'llm', 'sourceHandle': 'handle_chat_output',
                        'targetHandle': 'handle-chat'})
    migrated = migrate_v1_to_v2(v1)
    assert [item['id'] for item in migrated['edges']] == ['e1', 'e2', 'e3', 'e4']
    wire = OpenAIWire(reply('a2')).install(monkeypatch)
    _, events = await wait_for(run(v1, message='now', history_messages=HISTORY), 10)
    assert failures(events) == []
    assert sent(wire.requests[0]) == [('user', 'u1'), ('assistant', 'a1'), ('user', 'now')]


async def test_a_v1_continuation_reaches_the_llm_through_the_bridge(monkeypatch):
    v1 = copy.deepcopy(V1)
    v1['nodes'].append({'id': 'ask', 'type': 'node_tool', 'data': {'tool': ASK}})
    v1['edges'].append({'id': 'e5', 'source': 'ask', 'target': 'llm', 'sourceHandle': 'handle-tool-definition',
                        'targetHandle': 'handle-tool-definition-1'})
    history = [{'role': 'user', 'content': 'hello'},
               {'role': 'assistant', 'content': None, 'tool_calls': [call('c1', 'ask_user')]},
               {'role': 'tool', 'tool_call_id': 'c1', 'content': 'x'}]
    wire = OpenAIWire(reply('Done.')).install(monkeypatch)
    built, events = await wait_for(run(v1, message=None, history_messages=history), 10)
    assert failures(events) == []
    assert [m['role'] for m in wire.requests[0]['messages']] == ['user', 'assistant', 'tool']
    assert out(built, 'handle_generated_content') == 'Done.'


# ── subgraphs ────────────────────────────────────────────────────────────


def _child_llm():
    """A subgraph whose chat input's history is wired to its llm."""
    return {'schema_version': 2, 'nodes': [
        node('args', 'user_input'),
        node('model', 'client', {'engine': 'openai', 'model': 'fake', 'api_info': {'api_key': 'test-only'}}),
        node('llm', 'llm', {'stream': False}), node('done', 'end')],
        'edges': [edge('c1', 'args', 'message', 'llm', 'message'), edge('c2', 'args', 'history', 'llm', 'chat'),
                  edge('c3', 'model', 'client', 'llm', 'client'), edge('c4', 'llm', 'content', 'done', 'input')]}


@pytest.mark.parametrize('connect', [True, False])
async def test_a_subgraph_has_the_conversation_its_inner_node_is_given(monkeypatch, connect):
    spec = {'schema_version': 2, 'nodes': [node('in', 'user_input'), node('sub', 'inner', {'flow': _child_llm()}),
                                           node('out', 'end', {'output': 'reply'})],
            'edges': [edge('x', 'in', 'message', 'sub', 'input'), edge('y', 'sub', 'content', 'out', 'input')]}
    if connect:
        spec['edges'].append(edge('h', 'in', 'history', 'sub', 'history'))
    wire = OpenAIWire(reply('child')).install(monkeypatch)
    _, events = await run(spec, message='now', history_messages=HISTORY)
    assert failures(events) == []
    assert sent(wire.requests[0]) == ([('user', 'u1'), ('assistant', 'a1')] if connect else []) + [('user', 'now')]


async def test_a_tool_graph_has_the_conversation_wired_to_its_inner_node(monkeypatch):
    recall = node('recall', 'inner', {
        'tool_mode': True, 'tool_name': 'recall', 'tool_description': 'Answer from the conversation.',
        'tool_parameters': {'type': 'object', 'properties': {'q': {'type': 'string'}}}, 'flow': _child_llm()})
    spec = llm_graph({'stream': False}, tools=[recall])
    spec['edges'].append(edge('h', 'in', 'history', 'recall', 'history'))
    wire = OpenAIWire(reply(None, calls=[call('c1', 'recall', {'q': 'what?'})]), reply('remembered'),
                      reply('done')).install(monkeypatch)
    built, events = await run(spec, message='now', history_messages=HISTORY)
    assert failures(events) == []
    child_request = wire.requests[1]
    assert sent(child_request)[:2] == [('user', 'u1'), ('assistant', 'a1')]
    assert child_request['messages'][-1]['role'] == 'user' and json.loads(
        child_request['messages'][-1]['content']) == {'q': 'what?'}
    # The parent llm itself takes no conversation: its history is not wired.
    assert sent(wire.requests[0]) == [('user', 'now')]
    assert out(built, 'handle_generated_content') == 'done'


@pytest.mark.parametrize('route', ['a', 'b'])
async def test_the_history_input_never_makes_an_inner_node_run_on_its_own(monkeypatch, route):
    """The history is a context input: when the route to the inner node is not taken, it is skipped."""
    child = {'schema_version': 2, 'nodes': [node('args', 'user_input'),
                                           node('count', 'parser', {'text': '{{ h | length }} earlier'}),
                                           node('done', 'end')],
             'edges': [edge('c1', 'args', 'history', 'count', 'h'), edge('c2', 'count', 'text', 'done', 'input')]}
    spec = {'schema_version': 2, 'nodes': [
        node('in', 'user_input'), node('gate', 'conditional', {'condition': "{{ '%s' }}" % route}),
        node('sub', 'inner', {'flow': child}), node('other', 'parser', {'text': 'skipped'}),
        node('out_a', 'end', {'output': 'from_a'}), node('out_b', 'end', {'output': 'from_b'})],
        'edges': [edge('x', 'in', 'message', 'gate', 'input'), edge('ga', 'gate', 'a', 'sub', 'input'),
                  edge('gb', 'gate', 'b', 'other', 'v'), edge('h', 'in', 'history', 'sub', 'history'),
                  edge('ya', 'sub', 'content', 'out_a', 'input'), edge('yb', 'other', 'text', 'out_b', 'input')]}
    built, events = await wait_for(run(spec, message='now', history_messages=HISTORY), 10)
    assert failures(events) == []
    if route == 'a':
        assert built.nodes['out_a'].inputs == {'handle_flow_input': '2 earlier'}
    else:
        assert built.nodes['sub'].outputs == {}
        assert built.nodes['out_b'].inputs == {'handle_flow_input': 'skipped'}
