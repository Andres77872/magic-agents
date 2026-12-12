"""What the provider reported reaches the run's events as reported, and what
the graph declares reaches the provider as declared.

Graphs run on a real MagicLLM ``openai`` client with a scripted HTTP layer
(``OpenAIWire``): the finish reason and the usage detail objects of the reply
appear on the run's content events, and a minimal function tool given to a
TOOL-typed input reaches the request body unchanged.
"""
from __future__ import annotations

import pytest

from tests.support.openai_wire import (
    OpenAIWire, call, chunks, edge, llm_graph, lookup_tool, node, of_type, out, reply, run, stream_call,
)

USAGE = {
    'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15,
    'prompt_tokens_details': {'cached_tokens': 4, 'audio_tokens': 0},
    'completion_tokens_details': {'reasoning_tokens': 2, 'audio_tokens': 0},
}


def cut_reply(text, *, finish='length'):
    response = reply(text)
    response['choices'][0]['finish_reason'] = finish
    response['usage'] = USAGE
    return response


def cut_stream(text, *, finish='length'):
    stream = chunks({'content': text})
    stream[-1]['choices'][0]['finish_reason'] = finish
    stream.append({'id': 'stream-1', 'object': 'chat.completion.chunk', 'created': 0, 'model': 'fake',
                   'choices': [], 'usage': USAGE})
    return stream


def finishing(events):
    """The content events that carry a finish reason."""
    return [event['content'] for event in of_type(events, 'content')
            if event['content'].choices and event['content'].choices[0].finish_reason]


def with_usage(events):
    """The usage objects of the content events that carry the provider's own report."""
    return [event['content'].usage for event in of_type(events, 'content')
            if event['content'].usage and event['content'].usage.provider_usage]


# ── finish reason ─────────────────────────────────────────────────────────

@pytest.mark.parametrize('finish', ['length', 'content_filter'])
@pytest.mark.parametrize('stream', [False, True])
async def test_the_final_content_event_carries_the_provider_finish_reason(monkeypatch, stream, finish):
    OpenAIWire(cut_stream('cut sh', finish=finish) if stream else cut_reply('cut sh', finish=finish)).install(monkeypatch)
    built, events = await run(llm_graph({'stream': stream}))
    final = finishing(events)[-1]
    assert final.choices[0].finish_reason == finish
    assert final.choices[0].native_finish_reason == finish
    assert out(built, 'handle_generated_content') == 'cut sh'


@pytest.mark.parametrize('stream', [False, True])
async def test_the_finish_reason_of_the_answer_after_tool_calls_is_the_last_reply(monkeypatch, stream):
    first = (chunks({'tool_calls': [stream_call(0, 'c1', 'lookup', {'q': 'x'})]}) if stream
             else reply(None, calls=[call('c1', 'lookup', {'q': 'x'})]))
    OpenAIWire(first, cut_stream('cut') if stream else cut_reply('cut')).install(monkeypatch)
    _, events = await run(llm_graph({'stream': stream}, tools=[lookup_tool()]))
    assert [chunk.choices[0].finish_reason for chunk in finishing(events)][-1] == 'length'


# ── usage ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize('stream', [False, True])
async def test_usage_detail_objects_pass_through_as_reported(monkeypatch, stream):
    OpenAIWire(cut_stream('done', finish='stop') if stream else cut_reply('done', finish='stop')).install(monkeypatch)
    _, events = await run(llm_graph({'stream': stream}))
    usage = with_usage(events)[-1]
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (10, 5, 15)
    assert usage.prompt_tokens_details.cached_tokens == 4
    assert usage.completion_tokens_details.reasoning_tokens == 2
    assert usage.provider_usage == USAGE


# ── minimal function tools ───────────────────────────────────────────────

MINIMAL = {'type': 'function', 'function': {'name': 'ping'}}
STRICT = {'type': 'function', 'function': {'name': 'lookup', 'strict': True, 'parameters': {
    'type': 'object', 'properties': {'q': {'type': 'string'}}, 'required': ['q'], 'additionalProperties': False}}}


def client_tools_graph():
    spec = llm_graph({'stream': False}, outputs=('content', 'tool_calls'))
    spec['nodes'].append(node('client_tools', 'user_input', {'input': 'client_tools', 'port': 'TOOL'}))
    spec['edges'].append(edge('e-client-tools', 'client_tools', 'value', 'llm', 'tools'))
    return spec


async def test_a_tool_input_takes_a_function_tool_with_only_a_name(monkeypatch):
    wire = OpenAIWire(reply(None, calls=[call('c1', 'ping')])).install(monkeypatch)
    built, _ = await run(client_tools_graph(), inputs={'client_tools': [MINIMAL]})
    (request,) = wire.requests
    assert [tool['function']['name'] for tool in request['tools']] == ['ping']
    assert [item['function']['name'] for item in out(built, 'handle-tool-calls')['tool_calls']] == ['ping']


async def test_a_tool_input_passes_strict_through(monkeypatch):
    wire = OpenAIWire(reply('no call needed')).install(monkeypatch)
    await run(client_tools_graph(), inputs={'client_tools': [STRICT]})
    (request,) = wire.requests
    (sent,) = request['tools']
    assert sent['function']['strict'] is True
    assert sent['function']['parameters'] == STRICT['function']['parameters']


async def test_a_node_tool_takes_a_function_tool_with_only_a_name(monkeypatch):
    wire = OpenAIWire(reply('fine')).install(monkeypatch)
    spec = llm_graph({'stream': False}, tools=[node('ping', 'node_tool', {'tool': MINIMAL})],
                     outputs=('content', 'tool_calls'))
    await run(spec)
    (request,) = wire.requests
    assert [tool['function']['name'] for tool in request['tools']] == ['ping']
