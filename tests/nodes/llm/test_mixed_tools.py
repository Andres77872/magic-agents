"""One llm with executed tools and schema-only (caller-run) tools.

The executed tools run in the agent loop. When the model calls a schema-only
tool the run ends that turn and returns the pending calls on ``tool_calls``
(the OpenAI function-calling contract), with ``messages``: what the caller adds
to the history before its own ``role: tool`` results. Graphs run on a real
MagicLLM ``openai`` client with a scripted HTTP client.
"""
from __future__ import annotations

import json

import pytest

from tests.support.openai_wire import (OpenAIWire, call, chunks, edge, failures, llm_graph, lookup_tool, node, of_type,
                                       out, reply, run, stream_call)

pytestmark = pytest.mark.asyncio

# The lookup tool's result as magic-llm's executor serializes it.
FOUND_X = json.dumps('found x')
ASK = {'type': 'function', 'function': {'name': 'ask_user', 'description': 'Ask the person a question.',
                                         'parameters': {'type': 'object', 'properties': {'question': {'type': 'string'}},
                                                        'required': ['question']}}}


def mixed_graph(stream):
    return llm_graph({'stream': stream}, outputs=('content', 'tool_calls'),
                     tools=[lookup_tool(), node('ask', 'node_tool', {'tool': ASK})])


def conversation_graph(stream):
    """The mixed graph with a chat node: the history the caller passes reaches the llm through it."""
    spec = mixed_graph(stream)
    spec['nodes'].append(node('chat', 'chat'))
    spec['edges'] = [item for item in spec['edges'] if item['id'] != 'e-message'] + [
        edge('e-message', 'in', 'message', 'chat', 'message'), edge('e-chat', 'chat', 'chat', 'llm', 'chat')]
    return spec


def replies(stream, *turns):
    """Each turn is (text, [calls]); streamed turns send text then call deltas."""
    scripted = []
    for index, (text, calls) in enumerate(turns):
        rid = f'r{index + 1}'
        if stream:
            items = ([{'content': text}] if text else []) + (
                [{'tool_calls': [stream_call(i, *c) for i, c in enumerate(calls)]}] if calls else [])
            scripted.append(chunks(*items, response_id=rid))
        else:
            scripted.append(reply(text, calls=[call(*c) for c in calls], response_id=rid))
    return scripted


def assistant(text, *calls):
    return {'role': 'assistant', 'content': text,
            'tool_calls': [{'id': i, 'type': 'function', 'function': {'name': n, 'arguments': json.dumps(a)}}
                           for i, n, a in calls]}


@pytest.mark.parametrize('stream', [False, True])
async def test_a_schema_only_call_after_executed_tools_returns_the_pending_call(monkeypatch, stream):
    wire = OpenAIWire(*replies(stream,
                               (None, [('c1', 'lookup', {'q': 'x'})]),
                               ('One question.', [('c2', 'ask_user', {'question': 'Which?'})]))).install(monkeypatch)
    built, events = await run(mixed_graph(stream))
    assert failures(events) == []
    assert len(wire.requests) == 2
    assert {'lookup', 'ask_user'} <= {tool['function']['name'] for tool in wire.requests[0]['tools']}
    envelope = out(built, 'handle-tool-calls')
    assert envelope['execution'] == 'client' and envelope['node_id'] == 'llm'
    assert envelope['tool_calls'] == assistant(None, ('c2', 'ask_user', {'question': 'Which?'}))['tool_calls']
    assert envelope['messages'] == [
        assistant(None, ('c1', 'lookup', {'q': 'x'})),
        {'role': 'tool', 'tool_call_id': 'c1', 'content': FOUND_X},
        assistant('One question.', ('c2', 'ask_user', {'question': 'Which?'})),
    ]
    tool_events = [event['content'] for event in of_type(events, 'debug') if event['content'].get('event_type') == 'TOOL_CALL']
    # The executed call is reported as a runtime call; the pending one only in the client envelope.
    assert [data['data'].get('execution') or data['data']['tool_calls'][0]['function']['name']
            for data in tool_events] == ['lookup', 'client']


@pytest.mark.parametrize('stream', [False, True])
async def test_one_turn_with_both_kinds_runs_the_executed_ones_and_returns_the_rest(monkeypatch, stream):
    OpenAIWire(*replies(stream, (None, [('c1', 'lookup', {'q': 'x'}), ('c2', 'ask_user', {'question': 'Which?'})]))
               ).install(monkeypatch)
    built, events = await run(mixed_graph(stream))
    assert failures(events) == []
    envelope = out(built, 'handle-tool-calls')
    assert [item['id'] for item in envelope['tool_calls']] == ['c2']
    assert envelope['messages'] == [
        assistant(None, ('c1', 'lookup', {'q': 'x'}), ('c2', 'ask_user', {'question': 'Which?'})),
        {'role': 'tool', 'tool_call_id': 'c1', 'content': FOUND_X},
    ]
    assert out(built, 'handle_generated_content') == ''


@pytest.mark.parametrize('stream', [False, True])
async def test_the_caller_continues_with_its_tool_results(monkeypatch, stream):
    OpenAIWire(*replies(stream, (None, [('c1', 'lookup', {'q': 'x'}), ('c2', 'ask_user', {'question': 'Which?'})]))
               ).install(monkeypatch)
    first, _ = await run(conversation_graph(stream))
    envelope = out(first, 'handle-tool-calls')
    history = [{'role': 'user', 'content': 'hi'}, *envelope['messages'],
               {'role': 'tool', 'tool_call_id': 'c2', 'content': 'The second one.'}]
    wire = OpenAIWire(*replies(stream, ('Done with the second one.', []))).install(monkeypatch)
    built, events = await run(conversation_graph(stream), message=None, history_messages=history)
    assert failures(events) == []
    assert [(m['role'], m.get('tool_call_id')) for m in wire.requests[0]['messages'] if m['role'] != 'system'] == [
        ('user', None), ('assistant', None), ('tool', 'c1'), ('tool', 'c2')]
    assert out(built, 'handle_generated_content') == 'Done with the second one.'
    assert out(built, 'handle-tool-calls') == {'execution': 'client', 'source': 'schema_only', 'node_id': 'llm',
                                               'tool_calls': [], 'messages': []}


@pytest.mark.parametrize('stream', [False, True])
async def test_a_loop_that_needs_no_caller_tool_finishes_normally(monkeypatch, stream):
    OpenAIWire(*replies(stream, (None, [('c1', 'lookup', {'q': 'x'})]), ('All found.', []))).install(monkeypatch)
    built, events = await run(mixed_graph(stream))
    assert failures(events) == []
    assert out(built, 'handle-tool-calls')['tool_calls'] == []
    assert out(built, 'handle-tool-calls')['messages'] == []
    assert out(built, 'handle_generated_content').endswith('All found.')


@pytest.mark.parametrize('stream', [False, True])
async def test_schema_only_tools_alone_also_return_the_messages_to_add(monkeypatch, stream):
    OpenAIWire(*replies(stream, ('Let me ask.', [('c9', 'ask_user', {'question': 'Which?'})]))).install(monkeypatch)
    spec = llm_graph({'stream': stream}, outputs=('content', 'tool_calls'), tools=[node('ask', 'node_tool', {'tool': ASK})])
    built, events = await run(spec)
    assert failures(events) == []
    envelope = out(built, 'handle-tool-calls')
    assert [item['id'] for item in envelope['tool_calls']] == ['c9']
    assert envelope['messages'] == [assistant('Let me ask.', ('c9', 'ask_user', {'question': 'Which?'}))]


@pytest.mark.parametrize('stream', [False, True])
async def test_tool_hooks_fire_for_the_executed_calls_only(monkeypatch, stream):
    from tests.support import RecordingHook

    OpenAIWire(*replies(stream, (None, [('c1', 'lookup', {'q': 'x'}), ('c2', 'ask_user', {'question': 'Which?'})]))
               ).install(monkeypatch)
    hook = RecordingHook()
    built, events = await run_with_hooks(mixed_graph(stream), hook)
    assert failures(events) == []
    for name in ('on_tool_start', 'on_tool_end'):
        assert [inv['context'].outputs.get('tool_name') or inv['context'].inputs.get('tool_name')
                for inv in hook.get_invocations(name)] == ['lookup']


async def run_with_hooks(spec, hook):
    from magic_agents import run_agent
    from magic_agents.agt_flow import build
    from magic_agents.hooks import RuntimeConfig

    built = build(spec, message='hi')
    return built, [event async for event in run_agent(built, hooks=RuntimeConfig(graph_hooks=[hook]))]


@pytest.mark.parametrize('stream', [False, True])
async def test_a_reply_schema_is_not_checked_while_calls_are_pending(monkeypatch, stream):
    OpenAIWire(*replies(stream, (None, [('c2', 'ask_user', {'question': 'Which?'})]))).install(monkeypatch)
    spec = llm_graph({'stream': stream, 'structured_output': {'schema': {'type': 'object'}}},
                     outputs=('structured', 'tool_calls'), tools=[lookup_tool(), node('ask', 'node_tool', {'tool': ASK})])
    built, events = await run(spec)
    assert failures(events) == []
    assert out(built, 'handle_structured_output') is None
    assert [item['id'] for item in out(built, 'handle-tool-calls')['tool_calls']] == ['c2']


async def test_a_schema_only_call_with_broken_arguments_goes_back_to_the_model(monkeypatch):
    broken = {'id': 'c2', 'type': 'function', 'function': {'name': 'ask_user', 'arguments': '{"question": '}}
    wire = OpenAIWire(reply(None, calls=[broken]), reply('Never mind.', response_id='r2')).install(monkeypatch)
    built, events = await run(mixed_graph(False))
    assert failures(events) == []
    error = wire.requests[1]['messages'][-1]
    assert (error['role'], error['tool_call_id']) == ('tool', 'c2')
    assert out(built, 'handle-tool-calls')['tool_calls'] == []
    assert out(built, 'handle_generated_content') == 'Never mind.'


class Inventory:
    alias = 'supply'

    def __init__(self):
        self.rounds, self.calls = [], []

    async def select(self, *, round_number, catalog):
        self.rounds.append((round_number, catalog))
        return {'tools': ['stock'] if round_number == 1 else ['ask_user']}

    async def invoke(self, **kwargs):
        self.calls.append(kwargs)
        return {'units': 42}


def remote_graph(stream):
    schema = {'type': 'function', 'function': {'name': 'stock', 'description': 'Check stock',
              'parameters': {'type': 'object', 'properties': {'sku': {'type': 'string'}}}}}
    return llm_graph({'stream': stream, 'agent_config': {
        'remote_tools': {'connection': 'supply', 'execute': ['stock']}}},
        outputs=('content', 'tool_calls'),
        tools=[node('stock', 'node_tool', {'tool': schema}), node('ask', 'node_tool', {'tool': ASK})])


@pytest.mark.parametrize('stream', [False, True])
async def test_remote_tool_selection_and_pending_output(monkeypatch, stream):
    service = Inventory()
    wire = OpenAIWire(*replies(stream, (None, [('c1', 'stock', {'sku': '101'})]),
                              (None, [('c2', 'ask_user', {'question': 'How many of 42?'})]))).install(monkeypatch)
    built, events = await run(remote_graph(stream), deps={('llm',): {'tool_service': service}})
    assert not failures(events), failures(events)
    assert [r['tools'][0]['function']['name'] for r in wire.requests] == ['stock', 'ask_user']
    assert all(len(r['tools']) == 1 for r in wire.requests)
    assert service.rounds == [(i, ['ask_user', 'stock']) for i in (1, 2)]
    assert service.calls == [dict(round_number=1, index=0, count=1, call_id='c1', name='stock',
                                  arguments={'sku': '101'})]
    assert json.loads(wire.requests[1]['messages'][-1]['content']) == {'units': 42}
    assert [item['id'] for item in out(built, 'handle-tool-calls')['tool_calls']] == ['c2']


async def test_remote_tool_graph_requires_a_bound_connection(monkeypatch):
    wire = OpenAIWire().install(monkeypatch)
    _, events = await run(remote_graph(True))
    assert failures(events)
    assert wire.requests == []
