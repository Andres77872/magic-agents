"""The conversation a model receives: history arrives only where a chat node is
wired, and the budgets leave out whole messages, never part of one.

Both budgets travel with the chat and are applied once, by magic-llm's
ModelChat, when the request is sent: ``max_messages`` counts every message but
system ones (the current user message included), ``max_input_tokens`` the
estimated tokens. Over either, whole older turns are left out (a turn is a
user message and what follows it, so a tool call stays with its results);
system messages and the current turn are always sent, and a request whose
current turn alone is over a budget fails with
``COMPLETE_CONTEXT_EXCEEDS_TOKEN_LIMIT`` / ``COMPLETE_CONTEXT_EXCEEDS_MESSAGE_LIMIT``.

Built with build() and run with run_agent() on a real MagicLLM ``openai`` client
whose HTTP client is scripted: the assertions read the request bodies it sent.
"""
import copy

from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.util.aio import wait_for
from tests.support.openai_wire import OpenAIWire, edge, node, reply

KEY = {'api_key': 'test-key'}


def binding(model, **budget):
    return {'engine': 'openai', 'model': model, 'api_info': dict(KEY), **budget}


def chat_graph(chat_data=None):
    """user_input -> chat -> llm -> end, the model is role ``main``."""
    return {
        'schema_version': 2,
        'nodes': [
            node('ask', 'user_input'),
            node('chat', 'chat', chat_data or {}),
            node('main', 'client', {'ref': 'main'}),
            node('llm', 'llm', {'stream': False}),
            node('out', 'end', {'output': 'reply'}),
        ],
        'edges': [
            edge('e1', 'ask', 'message', 'chat', 'message'),
            edge('e2', 'chat', 'chat', 'llm', 'chat'),
            edge('e3', 'main', 'client', 'llm', 'client'),
            edge('e4', 'llm', 'content', 'out', 'input'),
        ],
    }


def turns(*pairs):
    history = []
    for user, assistant in pairs:
        history += [{'role': 'user', 'content': user}, {'role': 'assistant', 'content': assistant}]
    return history


def sent(request):
    return [(message['role'], message.get('content')) for message in request['messages']]


async def drain(source):
    return [event async for event in source]


async def run(monkeypatch, spec, *, message, history, clients):
    wire = OpenAIWire(*[reply('ok') for _ in range(3)]).install(monkeypatch)
    graph = build(copy.deepcopy(spec), message=message, history_messages=copy.deepcopy(history), clients=clients)
    events = await wait_for(drain(run_agent(graph)), 20)
    return wire, events


def errors(events):
    return [event['content'] for event in events if event.get('type') == 'debug'
            and isinstance(event.get('content'), dict) and event['content'].get('error_type')]


async def test_t45_history_over_max_messages_drops_whole_oldest_messages_and_keeps_the_current_turn(monkeypatch):
    history = turns(('u1', 'a1'), ('u2', 'a2'), ('u3', 'a3'))

    wire, events = await run(monkeypatch, chat_graph(), message='now', history=history,
                             clients={'main': binding('m', max_messages=3)})

    assert not errors(events)
    [request] = wire.requests
    assert sent(request) == [('user', 'u3'), ('assistant', 'a3'), ('user', 'now')]


async def test_max_messages_keeps_a_turn_with_a_tool_call_whole_or_leaves_it_out_whole(monkeypatch):
    call = {'id': 'c1', 'type': 'function', 'function': {'name': 'lookup', 'arguments': '{}'}}
    history = [
        {'role': 'user', 'content': 'u1'}, {'role': 'assistant', 'content': 'a1'},
        {'role': 'user', 'content': 'u2'},
        {'role': 'assistant', 'content': None, 'tool_calls': [call]},
        {'role': 'tool', 'tool_call_id': 'c1', 'content': 'found'},
        {'role': 'assistant', 'content': 'a2'},
    ]

    # The u2 turn has four messages: with the current message they need five.
    for window, expected in ((4, ['user']), (5, ['user', 'assistant', 'tool', 'assistant', 'user'])):
        wire, events = await run(monkeypatch, chat_graph({'max_messages': window}), message='now', history=history,
                                 clients={'main': binding('m')})
        assert not errors(events)
        [request] = wire.requests
        assert [role for role, _ in sent(request)] == expected
        assert sent(request)[-1] == ('user', 'now')
    assert request['messages'][1]['tool_calls'][0]['id'] == request['messages'][2]['tool_call_id'] == 'c1'


async def test_a_current_turn_over_max_messages_fails_the_request(monkeypatch):
    call = {'id': 'c1', 'type': 'function', 'function': {'name': 'lookup', 'arguments': '{}'}}
    # A continuation: the current turn is the user message, the call and its result.
    history = [{'role': 'user', 'content': 'u1'}, {'role': 'assistant', 'content': None, 'tool_calls': [call]},
               {'role': 'tool', 'tool_call_id': 'c1', 'content': 'found'}]
    spec = chat_graph({'max_messages': 2})
    spec['edges'] = [item for item in spec['edges'] if item['id'] != 'e1']  # no new message
    wire, events = await run(monkeypatch, spec, message='', history=history, clients={'main': binding('m')})

    assert wire.requests == []
    assert [(item['node_id'], item.get('error_code')) for item in errors(events)] == [
        ('llm', 'COMPLETE_CONTEXT_EXCEEDS_MESSAGE_LIMIT')]


async def test_the_token_budget_leaves_out_whole_older_turns_once_when_the_request_is_sent(monkeypatch):
    long_user, long_reply = 'tell me ' * 400, 'a long answer ' * 400
    history = turns((long_user, long_reply), ('u2', 'a2'))

    wire, events = await run(monkeypatch, chat_graph(), message='now', history=history,
                             clients={'main': binding('m', max_input_tokens=200)})

    assert not errors(events)
    [request] = wire.requests
    # The long turn is left out whole; nothing kept is shortened.
    assert sent(request) == [('user', 'u2'), ('assistant', 'a2'), ('user', 'now')]


async def test_a_current_turn_over_the_token_budget_fails_with_complete_context_exceeds_token_limit(monkeypatch):
    wire, events = await run(monkeypatch, chat_graph(), message='word ' * 500, history=turns(('u1', 'a1')),
                             clients={'main': binding('m', max_input_tokens=50)})

    assert wire.requests == []
    failures = errors(events)
    assert [failure.get('node_id') for failure in failures] == ['llm']
    assert failures[0]['error_code'] == 'COMPLETE_CONTEXT_EXCEEDS_TOKEN_LIMIT'


async def test_t46_an_llm_without_a_chat_input_gets_no_history(monkeypatch):
    spec = chat_graph()
    spec['nodes'] += [
        node('aux_model', 'client', {'ref': 'aux'}),
        node('title', 'llm', {'stream': False}),
        node('title_out', 'end', {'output': 'title'}),
    ]
    spec['edges'] += [
        edge('t1', 'ask', 'message', 'title', 'message'),
        edge('t2', 'aux_model', 'client', 'title', 'client'),
        edge('t3', 'title', 'content', 'title_out', 'input'),
    ]
    history = turns(('u1', 'a1'))

    wire, events = await run(monkeypatch, spec, message='now', history=history,
                             clients={'main': binding('main-model'), 'aux': binding('aux-model')})

    assert not errors(events)
    by_model = {request['model']: sent(request) for request in wire.requests}
    assert by_model['main-model'] == [('user', 'u1'), ('assistant', 'a1'), ('user', 'now')]
    assert by_model['aux-model'] == [('user', 'now')]


async def test_an_llm_inside_a_custom_node_gets_no_history(monkeypatch):
    child = {
        'schema_version': 2,
        'nodes': [
            node('text', 'user_input'),
            node('model', 'client', binding('child-model')),
            node('llm', 'llm', {'stream': False}),
            node('out', 'end', {'output': 'reply'}),
        ],
        'edges': [
            edge('c1', 'text', 'message', 'llm', 'message'),
            edge('c2', 'model', 'client', 'llm', 'client'),
            edge('c3', 'llm', 'content', 'out', 'input'),
        ],
    }
    spec = {
        'schema_version': 2,
        'nodes': [
            node('ask', 'user_input'),
            node('summarize', 'inner', {'flow': child}),
            node('out', 'end', {'output': 'reply'}),
        ],
        'edges': [
            edge('e1', 'ask', 'message', 'summarize', 'input'),
            edge('e2', 'summarize', 'reply', 'out', 'input'),
        ],
    }

    wire, events = await run(monkeypatch, spec, message='now', history=turns(('u1', 'a1')), clients={})

    assert not errors(events)
    assert [sent(request) for request in wire.requests] == [[('user', 'now')]]


async def test_history_written_on_an_llm_is_sent_whole_without_a_default_window(monkeypatch):
    history = turns(*[(f'u{index}', f'a{index}') for index in range(20)])
    spec = {
        'schema_version': 2,
        'nodes': [
            node('ask', 'user_input'),
            node('main', 'client', {'ref': 'main'}),
            node('llm', 'llm', {'stream': False, 'history_messages': history}),
            node('out', 'end', {'output': 'reply'}),
        ],
        'edges': [
            edge('e1', 'ask', 'message', 'llm', 'message'),
            edge('e2', 'main', 'client', 'llm', 'client'),
            edge('e3', 'llm', 'content', 'out', 'input'),
        ],
    }

    wire, events = await run(monkeypatch, spec, message='now', history=None, clients={'main': binding('m')})

    assert not errors(events)
    [request] = wire.requests
    assert len(request['messages']) == 41
    assert sent(request)[-1] == ('user', 'now')


def with_tool(spec):
    from tests.support.openai_wire import lookup_tool
    spec['nodes'].append(lookup_tool())
    spec['edges'].append(edge('e-tool', 'lookup', 'tool', 'llm', 'tools'))
    return spec


async def test_the_agent_loop_starts_from_the_windowed_conversation(monkeypatch):
    history = turns(('u1', 'a1'), ('u2', 'a2'), ('u3', 'a3'))
    wire, events = await run(monkeypatch, with_tool(chat_graph({'max_messages': 3})), message='now', history=history,
                             clients={'main': binding('m')})
    assert not errors(events)
    assert sent(wire.requests[0]) == [('user', 'u3'), ('assistant', 'a3'), ('user', 'now')]


async def test_a_continuation_in_the_agent_loop_starts_from_the_windowed_conversation(monkeypatch):
    call = {'id': 'c1', 'type': 'function', 'function': {'name': 'lookup', 'arguments': '{"q": "x"}'}}
    history = [{'role': 'user', 'content': 'u1'}, {'role': 'assistant', 'content': 'a1'},
               {'role': 'user', 'content': 'u2'}, {'role': 'assistant', 'content': None, 'tool_calls': [call]},
               {'role': 'tool', 'tool_call_id': 'c1', 'content': 'found x'}]
    spec = with_tool(chat_graph({'max_messages': 3}))
    spec['edges'] = [item for item in spec['edges'] if item['id'] != 'e1']  # no new message
    wire, events = await run(monkeypatch, spec, message='', history=history, clients={'main': binding('m')})
    assert not errors(events)
    assert sent(wire.requests[0]) == [('user', 'u2'), ('assistant', None), ('tool', 'found x')]
