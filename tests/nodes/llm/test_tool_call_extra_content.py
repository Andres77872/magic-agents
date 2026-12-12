"""A tool call's ``extra_content`` through an llm node (Google's OpenAI-compatible convention).

Gemini 3 signs its function calls (``thoughtSignature``) and rejects a call
of the current turn sent back without its signature. magic-llm puts the
signature on the OpenAI-shaped call as ``extra_content.google.thought_signature``;
a caller that runs the tools keeps the call as received and sends it back.
So the calls on the llm's ``tool_calls`` output (``tool_calls`` and the
``messages`` to add) keep it, and a history that carries it reaches the
provider with the signature. Graphs run on a real MagicLLM ``google`` client
with a scripted HTTP client.
"""
from __future__ import annotations

import json

import pytest

from tests.support.openai_wire import edge, failures, lookup_tool, node, out, run

pytestmark = pytest.mark.asyncio

ASK = {'type': 'function', 'function': {'name': 'ask_user', 'description': 'Ask the person a question.',
                                         'parameters': {'type': 'object', 'properties': {'question': {'type': 'string'}},
                                                        'required': ['question']}}}


def signed(signature):
    return {'google': {'thought_signature': signature}}


def gemini(*parts, text=None):
    """One generateContent response (also one stream chunk)."""
    parts = ([{'text': text}] if text else []) + list(parts)
    return {'candidates': [{'content': {'role': 'model', 'parts': parts}, 'finishReason': 'STOP'}],
            'usageMetadata': {'promptTokenCount': 3, 'candidatesTokenCount': 2, 'totalTokenCount': 5},
            'responseId': 'r', 'modelVersion': 'gemini-3.8-flash'}


def function_call(call_id, name, args, signature=None):
    part = {'functionCall': {'id': call_id, 'name': name, 'args': args}}
    if signature:
        part['thoughtSignature'] = signature
    return part


class GeminiWire:
    """generateContent / streamGenerateContent, scripted: each request takes the next reply."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests: list[dict] = []

    def install(self, monkeypatch) -> 'GeminiWire':
        import magic_llm.engine.engine_google as engine_google

        wire = self

        class HTTP:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def post_json(self, *, data, **kwargs):
                wire.requests.append(json.loads(data))
                return wire.replies.pop(0)

            async def post_stream(self, url, data=None, **kwargs):
                wire.requests.append(json.loads(data))
                yield b'data: ' + json.dumps(wire.replies.pop(0)).encode()

        monkeypatch.setattr(engine_google, 'AsyncHttpClient', HTTP)
        return self


def graph(stream, *, executed_tool=False, chat=False):
    """message -> llm (google client) -> content and tool_calls; ``ask_user`` is the caller's tool."""
    nodes = [node('in', 'user_input'),
             node('model', 'client', {'engine': 'google', 'model': 'gemini-3.8-flash',
                                      'api_info': {'api_key': 'test-only'}}),
             node('llm', 'llm', {'stream': stream}),
             node('ask', 'node_tool', {'tool': ASK})]
    edges = [edge('e-client', 'model', 'client', 'llm', 'client'), edge('e-ask', 'ask', 'tool', 'llm', 'tools')]
    if chat:
        nodes.append(node('chat', 'chat'))
        edges += [edge('e-message', 'in', 'message', 'chat', 'message'), edge('e-chat', 'chat', 'chat', 'llm', 'chat')]
    else:
        edges.append(edge('e-message', 'in', 'message', 'llm', 'message'))
    if executed_tool:
        nodes.append(lookup_tool())
        edges.append(edge('e-lookup', 'lookup', 'tool', 'llm', 'tools'))
    for name in ('content', 'tool_calls'):
        nodes.append(node(f'out-{name}', 'end', {'output': name}))
        edges.append(edge(f'e-{name}', 'llm', name, f'out-{name}', 'input'))
    return {'schema_version': 2, 'nodes': nodes, 'edges': edges}


def model_call_parts(request):
    return [part for content in request['contents'] if content['role'] == 'model'
            for part in content['parts'] if 'functionCall' in part]


@pytest.mark.parametrize('stream', [False, True])
async def test_the_callers_tool_call_keeps_its_signature(monkeypatch, stream):
    GeminiWire(gemini(function_call('c9', 'ask_user', {'question': 'Which?'}, 'sig-ask'))).install(monkeypatch)
    built, events = await run(graph(stream))
    assert failures(events) == []
    envelope = out(built, 'handle-tool-calls')
    (call,) = envelope['tool_calls']
    assert call['id'] == 'c9' and call['extra_content'] == signed('sig-ask')
    assert envelope['messages'][0]['tool_calls'][0]['extra_content'] == signed('sig-ask')


@pytest.mark.parametrize('stream', [False, True])
async def test_calls_of_a_loop_that_stopped_for_the_caller_keep_their_signatures(monkeypatch, stream):
    wire = GeminiWire(gemini(function_call('c1', 'lookup', {'q': 'x'}, 'sig-lookup')),
                      gemini(function_call('c2', 'ask_user', {'question': 'Which?'}, 'sig-ask'))).install(monkeypatch)
    built, events = await run(graph(stream, executed_tool=True))
    assert failures(events) == []
    # In process, the loop sends Gemini's own part back.
    assert model_call_parts(wire.requests[1])[0]['thoughtSignature'] == 'sig-lookup'
    envelope = out(built, 'handle-tool-calls')
    assert [(call['id'], call.get('extra_content')) for call in envelope['tool_calls']] == [('c2', signed('sig-ask'))]
    assistants = [message for message in envelope['messages'] if message['role'] == 'assistant']
    assert [message['tool_calls'][0].get('extra_content') for message in assistants] == [
        signed('sig-lookup'), signed('sig-ask')]
    tool_events = [event['content']['data'] for event in events if event.get('type') == 'debug'
                   and event['content'].get('event_type') == 'TOOL_CALL']
    executed = next(data for data in tool_events if data.get('execution') != 'client')
    assert executed['tool_calls'][0]['extra_content'] == signed('sig-lookup')


@pytest.mark.parametrize('executed_tool', [False, True])
@pytest.mark.parametrize('stream', [False, True])
async def test_a_history_with_extra_content_reaches_gemini_signed(monkeypatch, stream, executed_tool):
    history = [{'role': 'user', 'content': 'Ask me which one.'},
               {'role': 'assistant', 'content': None, 'tool_calls': [
                   {'id': 'c9', 'type': 'function', 'extra_content': signed('sig-ask'),
                    'function': {'name': 'ask_user', 'arguments': json.dumps({'question': 'Which?'})}}]},
               {'role': 'tool', 'tool_call_id': 'c9', 'content': 'The second one.'}]
    wire = GeminiWire(gemini(text='Done with the second one.')).install(monkeypatch)
    built, events = await run(graph(stream, executed_tool=executed_tool, chat=True), message=None,
                              history_messages=history)
    assert failures(events) == []
    (part,) = model_call_parts(wire.requests[0])
    assert part['thoughtSignature'] == 'sig-ask'
    assert out(built, 'handle_generated_content') == 'Done with the second one.'
