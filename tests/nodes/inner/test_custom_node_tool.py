"""A custom node as an llm tool: an ``inner`` node in tool mode whose tool is
derived from its subgraph (name and description from its metadata, parameters
from its named inputs) and whose result is the subgraph's named outputs.

Graphs run on a real MagicLLM ``openai`` client with a scripted HTTP client;
the tests check the tool definition the provider received and the tool
result the model got back.
"""
from __future__ import annotations

import copy
import json

import pytest

from magic_agents.spec import GraphValidationError, validate_spec
from tests.support.openai_wire import OpenAIWire, call, edge, failures, llm_graph, node, out, reply, run

pytestmark = pytest.mark.asyncio


def shout_graph(**extra_nodes):
    return {
        'schema_version': 2,
        'metadata': {'id': 'shout', 'title': 'Shout', 'description': 'Upper-case a text and add exclamation marks.'},
        'nodes': [
            node('text', 'user_input', {'input': 'text', 'port': 'TEXT', 'description': 'What to shout.'}),
            node('times', 'user_input', {'input': 'times', 'port': 'JSON', 'default': 2}),
            node('fmt', 'parser', {'text': '{{ t | upper }}{% for i in range(n) %}!{% endfor %}'}),
            node('out', 'end', {'output': 'shouted'}),
        ],
        'edges': [edge('a', 'text', 'value', 'fmt', 't'), edge('b', 'times', 'value', 'fmt', 'n'),
                  edge('c', 'fmt', 'text', 'out', 'input')],
    }


def saved(*graphs):
    by_id = {graph['metadata']['id']: graph for graph in graphs}
    return lambda ref, revision: copy.deepcopy(by_id[ref])


def tool_node(**data):
    return node('shout', 'inner', {'ref': 'shout', 'tool_mode': True, **data})


def tool_message(request):
    return [message for message in request['messages'] if message['role'] == 'tool']


def offered(request, name):
    """The definition of tool ``name`` in a provider request (the agent loop adds its own tools too)."""
    return next(tool for tool in request['tools'] if tool['function']['name'] == name)


def result(request):
    """The tool result the model got (the executor serializes it as JSON)."""
    return json.loads(tool_message(request)[0]['content'])


async def test_the_tool_is_derived_from_the_subgraph(monkeypatch):
    wire = OpenAIWire(reply(None, calls=[call('c1', 'shout', {'text': 'hi'})]), reply('Done.')).install(monkeypatch)
    built, events = await run(llm_graph({}, tools=[tool_node()]), graphs=saved(shout_graph()))
    assert failures(events) == []
    assert offered(wire.requests[0], 'shout') == {'type': 'function', 'function': {
        'name': 'shout',
        'description': 'Upper-case a text and add exclamation marks.',
        'parameters': {'type': 'object', 'additionalProperties': False, 'required': ['text'], 'properties': {
            'text': {'type': 'string', 'description': 'What to shout.'},
            'times': {'default': 2}}}}}
    assert tool_message(wire.requests[1]) == [{'role': 'tool', 'tool_call_id': 'c1', 'content': json.dumps('HI!!')}]
    assert out(built, 'handle_generated_content') == 'Done.'


async def test_a_wired_input_is_fixed_for_every_call_and_is_not_a_parameter(monkeypatch):
    wire = OpenAIWire(reply(None, calls=[call('c1', 'shout', {'text': 'hi'})]), reply('Done.')).install(monkeypatch)
    spec = llm_graph({}, tools=[tool_node()])
    spec['nodes'].append(node('three', 'constant', {'value': 3, 'value_type': 'int'}))
    spec['edges'].append(edge('e-three', 'three', 'value', 'shout', 'times'))
    _, events = await run(spec, graphs=saved(shout_graph()))
    assert failures(events) == []
    parameters = offered(wire.requests[0], 'shout')['function']['parameters']
    assert list(parameters['properties']) == ['text']
    assert result(wire.requests[1]) == 'HI!!!'


async def test_an_explicit_tool_definition_overrides_the_derived_one(monkeypatch):
    parameters = {'type': 'object', 'properties': {'text': {'type': 'string'}, 'times': {'type': 'integer'}},
                  'required': ['text', 'times']}
    wire = OpenAIWire(reply(None, calls=[call('c1', 'yell', {'text': 'ok', 'times': 1})]),
                      reply('Done.')).install(monkeypatch)
    tool = tool_node(tool_name='yell', tool_description='Yell it.', tool_parameters=parameters)
    _, events = await run(llm_graph({}, tools=[tool]), graphs=saved(shout_graph()))
    assert failures(events) == []
    assert offered(wire.requests[0], 'yell')['function'] == {'name': 'yell', 'description': 'Yell it.',
                                                             'parameters': parameters}
    # The arguments still reach the named inputs by name.
    assert result(wire.requests[1]) == 'OK!'


async def test_an_argument_the_explicit_definition_does_not_declare_leaves_its_input_alone(monkeypatch):
    # The written schema allows other keys, but only declared parameters fill named inputs:
    # an input the tool does not offer keeps its default.
    parameters = {'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text']}
    wire = OpenAIWire(reply(None, calls=[call('c1', 'yell', {'text': 'ok', 'times': 5})]),
                      reply('Done.')).install(monkeypatch)
    tool = tool_node(tool_name='yell', tool_description='Yell it.', tool_parameters=parameters)
    _, events = await run(llm_graph({}, tools=[tool]), graphs=saved(shout_graph()))
    assert failures(events) == []
    assert result(wire.requests[1]) == 'OK!!'


async def test_several_named_outputs_are_one_object_keyed_by_name(monkeypatch):
    graph = shout_graph()
    graph['nodes'].append(node('len', 'parser', {'text': '{{ t | length }}'}))
    graph['nodes'].append(node('length_out', 'end', {'output': 'length'}))
    graph['edges'] += [edge('d', 'text', 'value', 'len', 't'), edge('e', 'len', 'text', 'length_out', 'input')]
    wire = OpenAIWire(reply(None, calls=[call('c1', 'shout', {'text': 'abc'})]), reply('Done.')).install(monkeypatch)
    _, events = await run(llm_graph({}, tools=[tool_node()]), graphs=saved(graph))
    assert failures(events) == []
    assert result(wire.requests[1]) == {'shouted': 'ABC!!', 'length': '3'}


async def test_a_custom_node_with_a_chat_input_keeps_the_written_schema_and_gets_the_arguments(monkeypatch):
    # No named inputs: the tool's arguments are the child's chat message, as before.
    echo = {'schema_version': 2, 'metadata': {'id': 'echo', 'description': 'Echo the request.'},
            'nodes': [node('args', 'user_input'), node('say', 'parser', {'text': 'got {{ r.q }}'}), node('done', 'end')],
            'edges': [edge('a', 'args', 'message', 'say', 'r'), edge('b', 'say', 'text', 'done', 'input')]}
    wire = OpenAIWire(reply(None, calls=[call('c1', 'echo', {'q': 'x'})]), reply('Done.')).install(monkeypatch)
    tool = node('echo', 'inner', {'ref': 'echo', 'tool_mode': True})
    _, events = await run(llm_graph({}, tools=[tool]), graphs=saved(echo))
    assert failures(events) == []
    function = offered(wire.requests[0], 'echo')['function']
    assert function['description'] == 'Echo the request.'
    assert function['parameters'] == {'type': 'object', 'properties': {}, 'additionalProperties': True}
    assert result(wire.requests[1]) == 'got x'


async def test_roles_inside_a_custom_tool_bind_from_the_parents_clients(monkeypatch):
    helper = {'schema_version': 2, 'metadata': {'id': 'helper', 'description': 'Ask the helper model.'},
              'nodes': [node('question', 'user_input', {'input': 'question', 'port': 'TEXT'}),
                        node('model', 'client', {'ref': 'helper'}), node('llm', 'llm', {}),
                        node('out', 'end', {'output': 'answer'})],
              'edges': [edge('a', 'question', 'value', 'llm', 'message'), edge('b', 'model', 'client', 'llm', 'client'),
                        edge('c', 'llm', 'content', 'out', 'input')]}
    wire = OpenAIWire(reply(None, calls=[call('c1', 'helper', {'question': 'Capital of Peru?'})]),
                      reply('Lima', model='helper-model'), reply('It is Lima.')).install(monkeypatch)
    spec = llm_graph({}, tools=[node('helper', 'inner', {'ref': 'helper', 'tool_mode': True})])
    clients = {'helper': {'engine': 'openai', 'model': 'helper-model', 'api_info': {'api_key': 'k'},
                          'max_tokens': 77}}
    built, events = await run(spec, graphs=saved(helper), clients=clients)
    assert failures(events) == []
    assert [request['model'] for request in wire.requests] == ['fake', 'helper-model', 'fake']
    assert wire.requests[1].get('max_completion_tokens', wire.requests[1].get('max_tokens')) == 77
    assert wire.requests[1]['messages'][-1] == {'role': 'user', 'content': 'Capital of Peru?'}
    assert result(wire.requests[2]) == 'Lima'
    assert out(built, 'handle_generated_content') == 'It is Lima.'


async def test_the_parents_model_can_be_passed_to_a_custom_node(monkeypatch):
    # A MODEL named input: the custom node runs on the client the parent wires to it.
    ask = {'schema_version': 2, 'metadata': {'id': 'ask'},
           'nodes': [node('model', 'user_input', {'input': 'model', 'port': 'MODEL'}),
                     node('question', 'user_input', {'input': 'question', 'port': 'TEXT'}),
                     node('llm', 'llm', {}), node('out', 'end', {'output': 'answer'})],
           'edges': [edge('a', 'question', 'value', 'llm', 'message'), edge('b', 'model', 'value', 'llm', 'client'),
                     edge('c', 'llm', 'content', 'out', 'input')]}
    wire = OpenAIWire(reply(None, calls=[call('c1', 'ask', {'question': 'Why?'})]), reply('Because.'),
                      reply('Done.')).install(monkeypatch)
    spec = llm_graph({}, tools=[node('ask', 'inner', {'ref': 'ask', 'tool_mode': True})])
    spec['edges'].append(edge('e-model', 'model', 'client', 'ask', 'model'))
    _, events = await run(spec, graphs=saved(ask))
    assert failures(events) == []
    assert offered(wire.requests[0], 'ask')['function']['parameters']['properties'] == {
        'question': {'type': 'string'}}
    assert [request['model'] for request in wire.requests] == ['fake', 'fake', 'fake']
    assert result(wire.requests[2]) == 'Because.'

    # Unwired, the model input cannot come from the call: the tool is invalid.
    unwired = llm_graph({}, tools=[node('ask', 'inner', {'ref': 'ask', 'tool_mode': True})])
    [error] = validate_spec(unwired, graphs=saved(ask))
    assert (error['code'], error['port']) == ('REQUIRED_INPUT', 'model')
    # And a graph with a MODEL input cannot be built on its own: only a parent can feed it.
    with pytest.raises(GraphValidationError) as raised:
        await run(ask, inputs={'question': 'x'})
    assert raised.value.codes == ['INPUT_MISSING']
    assert "takes a client node's output" in raised.value.errors[0]['message']
