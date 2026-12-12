"""An ``end`` with ``error: true``: the graph finishes as a failure with its own code, type and message.

The run fails with that code; an ``inner`` node running the graph fails with
it (``on_error: "route"`` gives it on ``error``); as a tool, the model gets an
error result of that type and message, and the run's TOOL_RESULT event names
the code.
"""
from __future__ import annotations

import copy
import json

import pytest

from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.spec import GraphValidationError
from tests.support.openai_wire import OpenAIWire, call, edge, failures, llm_graph, node, reply

pytestmark = pytest.mark.asyncio

TIMEOUT = {'code': 'IMAGEGEN_TIMEOUT', 'type': 'ImageGenError', 'message': 'The image generation request timed out.'}


def failing(error: dict | str, *, text: bool = False) -> dict:
    """A graph whose only path ends at an error end fed ``error`` (as JSON text from a parser with ``text``)."""
    value = (node('why', 'parser', {'text': json.dumps(error) if not isinstance(error, str) else error}) if text
             else node('why', 'user_input', {'input': 'why', 'port': 'JSON', 'default': error}))
    port = 'text' if text else 'value'
    trigger = [edge('t', 'in', 'message', 'why', 'trigger')] if text else []
    return {'schema_version': 2, 'nodes': [
        node('in', 'user_input'), value, node('fail', 'end', {'error': True})],
        'edges': [*trigger, edge('f', 'why', port, 'fail', 'input')]}


async def run(spec: dict, **kwargs):
    built = build(copy.deepcopy(spec), message=kwargs.pop('message', 'hi'), **kwargs)
    return built, [event async for event in run_agent(built, lifecycle_events=True)]


@pytest.mark.parametrize('text', [False, True])
async def test_the_run_fails_with_the_declared_code_and_message(text):
    _, events = await run(failing(TIMEOUT, text=text))
    assert events[-1]['type'] == 'run.failed'
    [failure] = failures(events)
    assert failure['error_code'] == 'IMAGEGEN_TIMEOUT'
    assert failure['error_message'] == 'The image generation request timed out.'
    assert failure['node_id'] == 'fail'


async def test_an_inner_node_fails_with_the_subgraph_code_and_routes_it():
    declared = {**TIMEOUT, 'retryable': True, 'details': {'request_id': 'r-1'}}
    spec = {'schema_version': 2, 'nodes': [
        node('in', 'user_input'),
        node('sub', 'inner', {'flow': failing(declared), 'policy': {'on_error': 'route'}}),
        node('ok', 'end', {'output': 'ok'}), node('why', 'end', {'output': 'why'})],
        'edges': [edge('a', 'in', 'message', 'sub', 'input'), edge('b', 'sub', 'content', 'ok', 'input'),
                  edge('c', 'sub', 'error', 'why', 'input')]}
    built, events = await run(spec)
    assert events[-1]['type'] == 'run.completed', failures(events)
    assert built.nodes['why'].inputs['handle_flow_input'] == {
        'code': 'IMAGEGEN_TIMEOUT', 'type': 'ImageGenError', 'message': 'The image generation request timed out.',
        'retryable': True, 'details': {'request_id': 'r-1'}}
    assert built.nodes['ok'].inputs.get('handle_flow_input') is None


async def test_a_nested_subgraph_failure_keeps_its_code_through_every_inner_node():
    middle = {'schema_version': 2, 'nodes': [
        node('in', 'user_input'), node('deeper', 'inner', {'flow': failing(TIMEOUT)}), node('out', 'end')],
        'edges': [edge('a', 'in', 'message', 'deeper', 'input'), edge('b', 'deeper', 'content', 'out', 'input')]}
    spec = {'schema_version': 2, 'nodes': [
        node('in', 'user_input'), node('sub', 'inner', {'flow': middle}), node('out', 'end')],
        'edges': [edge('a', 'in', 'message', 'sub', 'input'), edge('b', 'sub', 'content', 'out', 'input')]}
    _, events = await run(spec)
    assert events[-1]['type'] == 'run.failed'
    own = [failure for failure in failures(events) if failure['node_id'] == 'sub']
    assert [failure['error_code'] for failure in own] == ['IMAGEGEN_TIMEOUT']
    assert own[0]['error_message'] == 'The image generation request timed out.'


async def test_as_a_tool_the_model_gets_the_declared_type_and_message_and_the_event_names_the_code(monkeypatch):
    tool = node('make', 'inner', {
        'tool_mode': True, 'tool_name': 'make', 'tool_description': 'Make a picture.',
        'tool_parameters': {'type': 'object', 'properties': {'prompt': {'type': 'string'}}, 'required': ['prompt']},
        'flow': failing(TIMEOUT)})
    wire = OpenAIWire(reply(calls=[call('c1', 'make', {'prompt': 'a cat'})]), reply('sorry')).install(monkeypatch)
    _, events = await run(llm_graph({'stream': False}, tools=[tool]))
    assert events[-1]['type'] == 'run.completed', failures(events)
    [result] = [message for message in wire.requests[1]['messages'] if message['role'] == 'tool']
    assert json.loads(result['content']) == {'error': 'The image generation request timed out.',
                                             'type': 'ImageGenError'}
    [event] = [event['content'] for event in events if event.get('type') == 'debug'
               and isinstance(event.get('content'), dict) and event['content'].get('event_type') == 'TOOL_RESULT']
    assert event['error_code'] == 'IMAGEGEN_TIMEOUT'
    assert event['data']['status'] == 'error'
    assert event['data']['error_type'] == 'ImageGenError'
    assert event['data']['tool_error'] == 'The image generation request timed out.'
    assert 'error_code' not in event['data']


async def test_a_type_defaults_to_graph_error(monkeypatch):
    tool = node('make', 'inner', {
        'tool_mode': True, 'tool_name': 'make', 'tool_description': 'Make.',
        'tool_parameters': {'type': 'object', 'properties': {}},
        'flow': failing({'code': 'NOPE', 'message': 'Not today.'})})
    wire = OpenAIWire(reply(calls=[call('c1', 'make', {})]), reply('ok')).install(monkeypatch)
    await run(llm_graph({'stream': False}, tools=[tool]))
    [result] = [message for message in wire.requests[1]['messages'] if message['role'] == 'tool']
    assert json.loads(result['content']) == {'error': 'Not today.', 'type': 'GraphError'}


@pytest.mark.parametrize('error', [
    {'message': 'no code'}, {'code': 'X'}, {'code': '', 'message': 'm'}, {'code': 'X', 'message': 'm', 'type': 'not a name'},
    {'code': 'X', 'message': 'm', 'retryable': 'yes'}, {'code': 'X', 'message': 'm', 'other': 1}, 'not json', ['X']])
async def test_an_error_value_that_is_not_a_failure_is_its_own_typed_failure(error):
    _, events = await run(failing(error, text=isinstance(error, str)))
    assert events[-1]['type'] == 'run.failed'
    assert [failure['error_code'] for failure in failures(events)] == ['END_ERROR_INVALID']


async def test_an_error_end_does_not_name_an_output():
    spec = failing(TIMEOUT)
    spec['nodes'][-1]['data']['output'] = 'why'
    with pytest.raises(GraphValidationError) as refused:
        build(copy.deepcopy(spec), message='hi')
    assert [error['code'] for error in refused.value.errors] == ['INVALID_DATA']
