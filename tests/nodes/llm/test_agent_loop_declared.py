"""The agent loop sends what the graph declares and nothing else.

An llm with an executed tool runs magic-llm's agent loop. The request holds
the graph's own system text and the connected tools; the tool manifest
(``tool_manifest``) and magic-llm's todo tools
(``agent_config.builtin_todo_tools``) are added only when the llm declares
them. A version 1 graph keeps both through the migration.
"""
from __future__ import annotations

import pytest

from magic_agents.spec import migrate_v1_to_v2
from tests.support.openai_wire import (
    OpenAIWire, call, chunks, edge, failures, llm_graph, lookup_tool, node, reply, run, stream_call,
)

TODO_TOOLS = {'todowrite', 'todoread'}


def turns(stream):
    """The model calls ``lookup`` once, then answers."""
    if stream:
        return chunks({'tool_calls': [stream_call(0, 'c1', 'lookup', {'q': 'x'})]}), chunks({'content': 'done'})
    return reply(None, calls=[call('c1', 'lookup', {'q': 'x'})]), reply('done')


def with_system(spec, text):
    spec['nodes'].append(node('rules', 'text', {'text': text}))
    spec['edges'].append(edge('e-rules', 'rules', 'text', 'llm', 'system'))
    return spec


def systems(request):
    return [message['content'] for message in request['messages'] if message['role'] == 'system']


def tool_names(request):
    return {tool['function']['name'] for tool in request.get('tools') or []}


@pytest.mark.parametrize('stream', [False, True])
async def test_an_llm_that_declares_nothing_sends_only_its_tools_and_system_text(monkeypatch, stream):
    wire = OpenAIWire(*turns(stream)).install(monkeypatch)
    spec = with_system(llm_graph({'stream': stream}, tools=[lookup_tool()]), 'Be brief.')
    _, events = await run(spec)
    assert failures(events) == []
    for request in wire.requests:
        assert systems(request) == ['Be brief.']
        assert tool_names(request) == {'lookup'}


@pytest.mark.parametrize('stream', [False, True])
async def test_tool_manifest_starts_the_system_prompt_with_every_tool(monkeypatch, stream):
    wire = OpenAIWire(*turns(stream)).install(monkeypatch)
    long = 'Look a value up. ' + 'Every detail matters. ' * 300  # longer than the old 4096-character cut
    tool = lookup_tool()
    tool['data']['tool_description'] = long
    spec = with_system(llm_graph({'stream': stream, 'tool_manifest': True}, tools=[tool]), 'Be brief.')
    _, events = await run(spec)
    assert failures(events) == []
    (system,) = systems(wire.requests[0])
    assert system == (f'## Available Tools\n\n### Tool: lookup\n- **Description**: {long}\n'
                      f'- **Parameters**: `q` (string)\n- **Source**: `lookup`\n\nBe brief.')
    assert tool_names(wire.requests[0]) == {'lookup'}


@pytest.mark.parametrize('stream', [False, True])
async def test_builtin_todo_tools_are_offered_when_declared(monkeypatch, stream):
    wire = OpenAIWire(*turns(stream)).install(monkeypatch)
    spec = llm_graph({'stream': stream, 'agent_config': {'builtin_todo_tools': True}}, tools=[lookup_tool()])
    _, events = await run(spec)
    assert failures(events) == []
    assert tool_names(wire.requests[0]) == {'lookup', *TODO_TOOLS}
    assert systems(wire.requests[0]) == []


def v1_llm_with_a_tool():
    child = {'nodes': [
        {'id': 'args', 'type': 'user_input', 'data': {}},
        {'id': 'say', 'type': 'parser', 'data': {'text': 'found {{ request.q }}'}},
        {'id': 'done', 'type': 'end', 'data': {}},
    ], 'edges': [
        {'id': 'c1', 'source': 'args', 'sourceHandle': 'handle_user_message', 'target': 'say', 'targetHandle': 'request'},
        {'id': 'c2', 'source': 'say', 'sourceHandle': 'handle_parser_output', 'target': 'done',
         'targetHandle': 'handle_flow_input'},
    ]}
    return {'nodes': [
        {'id': 'in', 'type': 'user_input', 'data': {}},
        {'id': 'model', 'type': 'client', 'data': {'engine': 'openai', 'model': 'fake', 'api_info': {'api_key': 'test-only'}}},
        {'id': 'llm', 'type': 'llm', 'data': {'stream': False, 'extra_data': {'max_iterations': 4}}},
        {'id': 'lookup', 'type': 'inner', 'data': {
            'tool_mode': True, 'tool_name': 'lookup', 'tool_description': 'Look a value up.',
            'tool_parameters': {'type': 'object', 'properties': {'q': {'type': 'string'}}, 'required': ['q']},
            'magic_flow': child}},
        {'id': 'out', 'type': 'end', 'data': {}},
    ], 'edges': [
        {'id': 'e1', 'source': 'in', 'sourceHandle': 'handle_user_message', 'target': 'llm',
         'targetHandle': 'handle_user_message'},
        {'id': 'e2', 'source': 'model', 'sourceHandle': 'handle-client-provider', 'target': 'llm',
         'targetHandle': 'handle-client-provider'},
        {'id': 'e3', 'source': 'lookup', 'sourceHandle': 'handle-tool-definition', 'target': 'llm',
         'targetHandle': 'handle-tool-0'},
        {'id': 'e4', 'source': 'llm', 'sourceHandle': 'handle_generated_content', 'target': 'out',
         'targetHandle': 'handle_flow_input'},
    ]}


async def test_a_version_1_llm_keeps_the_manifest_and_the_todo_tools(monkeypatch):
    wire = OpenAIWire(*turns(False)).install(monkeypatch)
    _, events = await run(v1_llm_with_a_tool())
    assert failures(events) == []
    (system,) = systems(wire.requests[0])
    assert system.startswith('## Available Tools\n\n### Tool: lookup\n')
    assert tool_names(wire.requests[0]) == {'lookup', *TODO_TOOLS}
    # extra_data.max_iterations still bounds the loop and is not a request option.
    assert all('max_iterations' not in request for request in wire.requests)

    data = next(item for item in migrate_v1_to_v2(v1_llm_with_a_tool())['nodes'] if item['id'] == 'llm')['data']
    assert data == {'stream': False, 'tool_manifest': True,
                    'agent_config': {'max_iterations': 4, 'builtin_todo_tools': True}}


async def test_a_version_1_iteration_budget_in_extra_data_still_applies(monkeypatch):
    spec = v1_llm_with_a_tool()
    spec['nodes'][2]['data']['extra_data'] = {'max_iterations': 1}
    OpenAIWire(*turns(False)).install(monkeypatch)
    _, events = await run(spec)
    (failure,) = failures(events)
    assert 'max_iterations limit=1' in failure['error_message']
