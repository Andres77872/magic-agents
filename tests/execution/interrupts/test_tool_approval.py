"""data.approval on a tool: the agent loop stops before the calls, a continuation runs or rejects them."""
import copy
import json

import pytest

from magic_agents.agt_flow import build
from magic_agents.node_system.NodeParser import NodeParser
from magic_agents.spec import GraphValidationError
from tests.execution.interrupts.support import counting, last, requests, resume, start
from tests.support.openai_wire import (OpenAIWire, call, chunks, failures, llm_graph, lookup_tool, node, reply,
                                       stream_call)

APPROVAL = {'message': 'Look this up?', 'rejection': 'The user did not allow this lookup.'}


def gated(name: str = 'lookup', approval: dict | None = APPROVAL) -> dict:
    tool = lookup_tool()
    tool['id'] = name
    tool['data']['tool_name'] = name
    if approval is not None:
        tool['data']['approval'] = approval
    return tool


def turn(stream: bool, *calls_: tuple):
    """The model's turn calling ``calls_`` ((id, name, arguments) each), streamed or not."""
    if stream:
        return chunks({'tool_calls': [stream_call(index, *item) for index, item in enumerate(calls_)]})
    return reply(calls=[call(*item) for item in calls_])


def final(stream: bool, text: str):
    return chunks({'content': text}) if stream else reply(text)


def tool_messages(wire) -> list[dict]:
    return [message for message in wire.requests[-1]['messages'] if message['role'] == 'tool']


@pytest.mark.parametrize('stream', [False, True])
async def test_an_approved_call_runs_once_after_the_pause_and_the_model_is_not_asked_again(monkeypatch, stream):
    wire = OpenAIWire(turn(stream, ('c1', 'lookup', {'q': 'x'})), final(stream, 'done')).install(monkeypatch)
    spec = llm_graph({'stream': stream}, tools=[gated()])
    child_steps = counting(monkeypatch, NodeParser)

    _, events, kept = await start(spec)
    [request] = requests(events)
    assert kept['state']['status'] == 'blocked' and failures(events) == []
    assert request == {'interrupt_id': request['interrupt_id'], 'node_id': 'llm', 'node_path': ['llm'],
                       'kind': 'approval', 'message': 'Look this up?', 'schema': request['schema'],
                       'payload': {'tool': 'lookup', 'tool_call_id': 'c1', 'arguments': {'q': 'x'}}}
    assert child_steps == [] and len(wire.requests) == 1

    built, events, done = await resume(spec, kept, {request['interrupt_id']: {'approved': True}})
    assert failures(events) == [] and last(events)['type'] == 'run.completed'
    assert done['state']['status'] == 'completed'
    # The turn that called the tool was replayed; only the final answer was asked for.
    assert len(wire.requests) == 2 and child_steps == ['say']
    assert [message['content'] for message in tool_messages(wire)] == [json.dumps('found x')]


@pytest.mark.parametrize('answer, seen', [
    ({'approved': False}, 'The user did not allow this lookup.'),
    ({'approved': False, 'message': 'Not that one, ask me first.'}, 'Not that one, ask me first.'),
])
async def test_a_rejected_call_never_runs_and_the_model_reads_the_rejection(monkeypatch, answer, seen):
    wire = OpenAIWire(turn(False, ('c1', 'lookup', {'q': 'x'})), reply('ok')).install(monkeypatch)
    spec = llm_graph({}, tools=[gated()])
    child_steps = counting(monkeypatch, NodeParser)
    _, events, kept = await start(spec)
    [request] = requests(events)

    _, events, done = await resume(spec, kept, {request['interrupt_id']: answer})
    assert failures(events) == [] and done['state']['status'] == 'completed'
    assert child_steps == []
    assert [message['content'] for message in tool_messages(wire)] == [seen]
    results = [e['content']['data'] for e in events if e['type'] == 'debug'
               and e['content'].get('event_type') == 'TOOL_RESULT']
    assert [(item['status'], item['tool_error'], item['error_type']) for item in results] == [
        ('error', seen, 'ToolCallRejected')]


async def test_a_turn_with_a_gated_call_runs_none_of_its_calls_until_answered(monkeypatch):
    wire = OpenAIWire(turn(False, ('c1', 'lookup', {'q': 'x'}), ('c2', 'free', {'q': 'y'}), ('c3', 'lookup', {'q': 'z'})),
                      reply('done')).install(monkeypatch)
    spec = llm_graph({}, tools=[gated(), gated('free', approval=None)])
    child_steps = counting(monkeypatch, NodeParser)

    _, events, kept = await start(spec)
    pending = requests(events)
    assert [item['payload']['tool_call_id'] for item in pending] == ['c1', 'c3'] and child_steps == []

    # One answer: the turn still waits for the other call.
    _, events, kept = await resume(spec, kept, {pending[0]['interrupt_id']: {'approved': True}})
    assert [item['payload']['tool_call_id'] for item in requests(events)] == ['c3'] and child_steps == []

    _, events, done = await resume(spec, kept, {pending[1]['interrupt_id']: {'approved': False}})
    assert done['state']['status'] == 'completed' and len(wire.requests) == 2
    assert child_steps == ['say', 'say']
    assert [message['content'] for message in tool_messages(wire)] == [
        json.dumps('found x'), json.dumps('found y'), 'The user did not allow this lookup.']


async def test_a_python_tool_with_approval_is_rebuilt_on_the_continuation(monkeypatch):
    wire = OpenAIWire(reply(calls=[call('c1', 'double', {'n': 4})]), reply('eight')).install(monkeypatch)
    tool = node('double', 'python_exec', {
        'code': 'def run(handler):\n    return handler["n"] * 2\n', 'tool_mode': True, 'tool_name': 'double',
        'tool_description': 'Double a number.', 'approval': APPROVAL,
        'tool_parameters': {'type': 'object', 'properties': {'n': {'type': 'integer'}}, 'required': ['n']}})
    spec = llm_graph({}, tools=[tool])
    _, events, kept = await start(spec)
    [request] = requests(events)
    _, events, done = await resume(spec, kept, {request['interrupt_id']: {'approved': True}})
    assert failures(events) == [] and done['state']['status'] == 'completed'
    assert [json.loads(message['content']) for message in tool_messages(wire)] == ['8']


@pytest.mark.parametrize('tool, problem', [
    (node('step', 'python_exec', {'code': 'def run(handler):\n    return 1\n', 'approval': APPROVAL}),
     'approval is for tools'),
    (node('get', 'fetch', {'url': 'https://example.com', 'approval': APPROVAL}), 'approval is for tool_mode'),
    (gated(approval={'message': 'no rejection declared'}), 'rejection'),
])
def test_approval_needs_a_tool_and_a_declared_rejection(tool, problem):
    spec = llm_graph({}, tools=[tool])
    with pytest.raises(GraphValidationError) as refused:
        build(copy.deepcopy(spec), message='hi')
    assert 'INVALID_DATA' in [error['code'] for error in refused.value.errors]
    assert problem in ' '.join(error['message'] for error in refused.value.errors)
