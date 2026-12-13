"""The agent loop sends what the graph declares and nothing else.

An llm with an executed tool runs magic-llm's agent loop. The request holds
the graph's own system text and the connected tools; the tool manifest
(``tool_manifest``) and magic-llm's todo tools
(``agent_config.builtin_todo_tools``) are added only when the llm declares
them.
"""
from __future__ import annotations

import pytest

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


async def test_explicit_iteration_budget_limits_the_tool_loop(monkeypatch):
    spec = llm_graph({'stream': False, 'agent_config': {'max_iterations': 1}}, tools=[lookup_tool()])
    wire = OpenAIWire(*turns(False)).install(monkeypatch)
    _, events = await run(spec)
    (failure,) = failures(events)
    assert 'max_iterations limit=1' in failure['error_message']
    assert all('max_iterations' not in request for request in wire.requests)
