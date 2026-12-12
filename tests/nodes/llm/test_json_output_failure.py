"""json_output: a reply without valid JSON fails the llm at once with a typed code
(a failed node delivers nothing). A turn that ends at calls the caller runs is not
the answer: its calls come out on tool_calls and content is null.

Graphs run on a real MagicLLM ``openai`` client with a scripted HTTP client.
"""
from __future__ import annotations

import pytest

from magic_agents.util.aio import wait_for
from tests.support.openai_wire import (OpenAIWire, call, chunks, failures, llm_graph, lookup_tool, node, out, reply,
                                       run, stream_call)

pytestmark = pytest.mark.asyncio

ASK = {'type': 'function', 'function': {'name': 'ask_user', 'description': 'Ask the person.',
                                         'parameters': {'type': 'object', 'properties': {'q': {'type': 'string'}}}}}


@pytest.mark.parametrize('stream', [False, True])
async def test_a_reply_without_json_fails_the_node_with_its_code(monkeypatch, stream):
    OpenAIWire(chunks({'content': 'no json here'}) if stream else reply('no json here')).install(monkeypatch)
    built, events = await wait_for(run(llm_graph({'stream': stream, 'json_output': True})), 10)
    [failure] = failures(events)
    assert (failure['node_id'], failure['error_code']) == ('llm', 'LLM_JSON_OUTPUT_INVALID')
    assert out(built, 'handle_generated_content') is None
    assert built.nodes['out-content'].inputs == {}


@pytest.mark.parametrize('stream', [False, True])
async def test_a_caller_run_call_comes_out_and_the_content_is_null(monkeypatch, stream):
    turn = (chunks({'tool_calls': [stream_call(0, 'c1', 'ask_user', {'q': 'Which?'})]}) if stream
            else reply(None, calls=[call('c1', 'ask_user', {'q': 'Which?'})]))
    OpenAIWire(turn).install(monkeypatch)
    spec = llm_graph({'stream': stream, 'json_output': True}, outputs=('content', 'tool_calls'),
                     tools=[node('ask', 'node_tool', {'tool': ASK})])
    built, events = await wait_for(run(spec), 10)
    assert failures(events) == []
    assert [item['id'] for item in out(built, 'handle-tool-calls')['tool_calls']] == ['c1']
    assert out(built, 'handle_generated_content') is None


@pytest.mark.parametrize('stream', [False, True])
async def test_a_final_answer_without_json_after_executed_tools_fails_the_node(monkeypatch, stream):
    turns = ([chunks({'tool_calls': [stream_call(0, 'c1', 'lookup', {'q': 'x'})]}), chunks({'content': 'not json'})]
             if stream else [reply(None, calls=[call('c1', 'lookup', {'q': 'x'})]), reply('not json')])
    wire = OpenAIWire(*turns).install(monkeypatch)
    spec = llm_graph({'stream': stream, 'json_output': True}, outputs=('content', 'tool_calls'), tools=[lookup_tool()])
    built, events = await wait_for(run(spec), 10)
    assert len(wire.requests) == 2
    assert [item['error_code'] for item in failures(events)] == ['LLM_JSON_OUTPUT_INVALID']
    assert built.nodes['out-content'].inputs == {} and built.nodes['out-tool_calls'].inputs == {}
