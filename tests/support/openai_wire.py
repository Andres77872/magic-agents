"""The OpenAI Chat Completions endpoint, scripted: graphs run on a real MagicLLM client.

``OpenAIWire(reply, ...).install(monkeypatch)`` replaces the HTTP client of
magic-llm's ``openai`` engine. Every request body the engine sends is recorded
in ``requests`` (the JSON the provider would receive); each request takes the
next scripted reply. A reply is a response dict (``reply(...)``) for a
non-streamed request, or a list of chunk dicts (``chunks(...)``) for a stream;
an exception (``magic_llm.util.http.HttpError``) is raised for a non-streamed
request, as the HTTP client raises a failed one.
Nothing leaves the process.
"""
from __future__ import annotations

import json
from typing import Any


def reply(content: str | None = None, *, reasoning: str | None = None, calls: list | None = None,
          response_id: str = 'reply-1', model: str = 'fake') -> dict:
    """One Chat Completions response."""
    message: dict[str, Any] = {'role': 'assistant', 'content': content}
    if reasoning is not None:
        message['reasoning_content'] = reasoning
    if calls:
        message['tool_calls'] = calls
    return {'id': response_id, 'object': 'chat.completion', 'created': 0, 'model': model,
            'choices': [{'index': 0, 'message': message, 'finish_reason': 'tool_calls' if calls else 'stop'}],
            'usage': {'prompt_tokens': 3, 'completion_tokens': 2, 'total_tokens': 5}}


def chunks(*deltas: dict, response_id: str = 'stream-1', model: str = 'fake') -> list[dict]:
    """A streamed response: one chunk per delta, the last one carries the finish reason."""
    out = [{'id': response_id, 'object': 'chat.completion.chunk', 'created': 0, 'model': model,
            'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]} for delta in deltas]
    calls = any(delta.get('tool_calls') for delta in deltas)
    out[-1]['choices'][0]['finish_reason'] = 'tool_calls' if calls else 'stop'
    return out


def call(call_id: str, name: str, arguments: dict | None = None) -> dict:
    """A tool call as the provider writes it."""
    return {'id': call_id, 'type': 'function',
            'function': {'name': name, 'arguments': json.dumps(arguments or {})}}


def stream_call(index: int, call_id: str, name: str, arguments: dict | None = None) -> dict:
    """A tool call delta in a stream chunk."""
    return {'index': index, **call(call_id, name, arguments)}


class OpenAIWire:
    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.requests: list[dict] = []

    def install(self, monkeypatch) -> 'OpenAIWire':
        import magic_llm.engine.engine_openai as engine_openai

        wire = self

        class HTTP:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def post_json(self, *, data, **kwargs):
                wire.requests.append(json.loads(data))
                answer = wire.replies.pop(0)
                if isinstance(answer, BaseException):
                    raise answer
                return answer

            async def post_stream(self, url, data=None, **kwargs):
                wire.requests.append(json.loads(data))
                for chunk in wire.replies.pop(0):
                    yield b'data: ' + json.dumps(chunk).encode()
                yield b'data: [DONE]'

        monkeypatch.setattr(engine_openai, 'AsyncHttpClient', HTTP)
        return self


# ── version 2 graphs around one llm node ──────────────────────────────────


def node(node_id: str, node_type: str, data: dict | None = None) -> dict:
    return {'id': node_id, 'type': node_type, **({'data': data} if data is not None else {})}


def edge(edge_id: str, source: str, source_port: str, target: str, target_port: str) -> dict:
    return {'id': edge_id, 'source': source, 'sourceHandle': source_port, 'target': target, 'targetHandle': target_port}


def lookup_tool() -> dict:
    """An executed tool named ``lookup``: an inner flow answering ``found <q>``."""
    child = {
        'schema_version': 2,
        'nodes': [node('args', 'user_input'), node('say', 'parser', {'text': 'found {{ request.q }}'}),
                  node('done', 'end')],
        'edges': [edge('c1', 'args', 'message', 'say', 'request'), edge('c2', 'say', 'text', 'done', 'input')],
    }
    return node('lookup', 'inner', {
        'tool_mode': True, 'tool_name': 'lookup', 'tool_description': 'Look a value up.',
        'tool_parameters': {'type': 'object', 'properties': {'q': {'type': 'string'}}, 'required': ['q']},
        'flow': child})


def llm_graph(llm_data: dict, *, model: str = 'fake', api_info: dict | None = None, outputs=('content',),
              schema_input: bool = False, tools=()) -> dict:
    """user_input -> llm (client ``openai``/``model``) -> one end node per output port in ``outputs``.

    ``schema_input`` adds a named SCHEMA input ``shape`` wired to the llm's
    ``schema`` port; each node in ``tools`` is wired to its ``tools`` port.
    """
    nodes = [node('in', 'user_input'),
             node('model', 'client', {'engine': 'openai', 'model': model,
                                      'api_info': api_info or {'api_key': 'test-only'}}),
             node('llm', 'llm', llm_data)]
    edges = [edge('e-message', 'in', 'message', 'llm', 'message'), edge('e-client', 'model', 'client', 'llm', 'client')]
    if schema_input:
        nodes.append(node('shape', 'user_input', {'input': 'shape', 'port': 'SCHEMA'}))
        edges.append(edge('e-schema', 'shape', 'value', 'llm', 'schema'))
    for tool in tools:
        nodes.append(tool)
        edges.append(edge(f"e-{tool['id']}", tool['id'], 'tool', 'llm', 'tools'))
    for name in outputs:
        nodes.append(node(f'out-{name}', 'end', {'output': name}))
        edges.append(edge(f'e-{name}', 'llm', name, f'out-{name}', 'input'))
    return {'schema_version': 2, 'nodes': nodes, 'edges': edges}


async def run(spec: dict, **build_kwargs):
    """Build and run ``spec``; return (built graph, events)."""
    import copy

    from magic_agents import run_agent
    from magic_agents.agt_flow import build

    build_kwargs.setdefault('message', 'hi')
    built = build(copy.deepcopy(spec), **build_kwargs)
    return built, [event async for event in run_agent(built)]


def out(built, handle: str, node_id: str = 'llm') -> Any:
    """What node ``node_id`` delivered on ``handle`` (None when nothing was)."""
    value = built.nodes[node_id].outputs.get(handle)
    return value['content'] if isinstance(value, dict) else value


def failures(events: list) -> list[dict]:
    return [event['content'] for event in events if event.get('type') == 'debug'
            and isinstance(event.get('content'), dict) and event['content'].get('error_type')]


def of_type(events: list, kind: str) -> list[dict]:
    return [event for event in events if event.get('type') == kind]


def deltas(events: list, kind: str) -> list:
    return [event['content'].choices[0].delta for event in of_type(events, kind)]
