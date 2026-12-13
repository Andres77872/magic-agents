"""The order of the messages of a request: system messages, the conversation, the current turn.

A chat node assembles, in this order:

1. its system messages: the ``system`` input, then the system messages of the
   conversation (``history_messages``, then the runtime ``messages`` input), then
   those of ``custom_messages``;
2. the conversation: its other messages, then the other ``custom_messages``,
   each in its authored order;
3. the current turn: its files, then its ``message`` (with its images).

An llm puts its own ``system`` input before every system message of the
conversation it is given (a chat node's output, or a list such as the chat
input's ``history``) and its ``message`` after the conversation. Only the
``system`` role is moved; every other message keeps its place among the others.
Before the message windows moved into magic-llm, this order came from the chat
node's (and the chat-less llm's) windowing step, so a chat node without a window
left ``custom_messages`` system prompts after the history.

The windows are magic-llm's (``ModelChat.get_messages``): system messages are
never counted and always sent, wherever they were authored.

Graphs run on a real MagicLLM ``openai`` client whose HTTP client is scripted;
the assertions read the request bodies it sent.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tests.support.openai_wire import (OpenAIWire, call, chunks, edge, failures, lookup_tool, node, out, reply,
                                       run)

pytestmark = pytest.mark.asyncio

KEY = {'api_key': 'test-only'}
HISTORY = [{'role': 'user', 'content': 'u1'}, {'role': 'assistant', 'content': 'a1'},
           {'role': 'user', 'content': 'u2'}, {'role': 'assistant', 'content': 'a2'}]


def sent(request):
    return [(message['role'], message.get('content')) for message in request['messages']]


def roles(request):
    return [message['role'] for message in request['messages']]


def binding(model, **budget):
    return {'engine': 'openai', 'model': model, 'api_info': dict(KEY), **budget}


def chat_graph(chat_data=None, *, system=False, runtime=False, tools=()):
    """user_input -> chat -> llm -> end; ``system``/``runtime`` add the named inputs
    ``rules`` (TEXT, to the chat's system) and ``earlier`` (MESSAGES, to its messages)."""
    nodes = [node('ask', 'user_input'), node('chat', 'chat', chat_data or {}),
             node('main', 'client', {'ref': 'main'}), node('llm', 'llm', {'stream': False}),
             node('out', 'end', {'output': 'reply'})]
    edges = [edge('e1', 'ask', 'message', 'chat', 'message'), edge('e2', 'chat', 'chat', 'llm', 'chat'),
             edge('e3', 'main', 'client', 'llm', 'client'), edge('e4', 'llm', 'content', 'out', 'input')]
    if system:
        nodes.append(node('rules', 'user_input', {'input': 'rules', 'port': 'TEXT'}))
        edges.append(edge('e-rules', 'rules', 'value', 'chat', 'system'))
    if runtime:
        nodes.append(node('earlier', 'user_input', {'input': 'earlier', 'port': 'MESSAGES'}))
        edges.append(edge('e-earlier', 'earlier', 'value', 'chat', 'messages'))
    for tool in tools:
        nodes.append(tool)
        edges.append(edge(f"e-{tool['id']}", tool['id'], 'tool', 'llm', 'tools'))
    return {'schema_version': 2, 'nodes': nodes, 'edges': edges}


async def run_once(monkeypatch, spec, *replies, **build_kwargs):
    wire = OpenAIWire(*(replies or (reply('ok'),))).install(monkeypatch)
    build_kwargs.setdefault('clients', {'main': binding('m')})
    built, events = await run(spec, **build_kwargs)
    assert failures(events) == []
    return wire, built


# ── chat node ────────────────────────────────────────────────────────────


@pytest.mark.parametrize('window', [{}, {'max_messages': 50}, {'max_input_tokens': 50_000}],
                         ids=['no window', 'max_messages', 'max_input_tokens'])
async def test_a_custom_system_message_comes_before_the_history(monkeypatch, window):
    chat = {'custom_messages': [{'role': 'system', 'content': 'S'}], **window}
    wire, _ = await run_once(monkeypatch, chat_graph(chat), message='now', history_messages=HISTORY)
    assert sent(wire.requests[0]) == [('system', 'S'), ('user', 'u1'), ('assistant', 'a1'), ('user', 'u2'),
                                      ('assistant', 'a2'), ('user', 'now')]


async def test_the_system_input_comes_first_then_the_custom_system_message(monkeypatch):
    chat = {'custom_messages': [{'role': 'system', 'content': 'S'}]}
    wire, _ = await run_once(monkeypatch, chat_graph(chat, system=True), message='now', history_messages=HISTORY,
                             inputs={'rules': 'SI'})
    assert sent(wire.requests[0]) == [('system', 'SI'), ('system', 'S'), ('user', 'u1'), ('assistant', 'a1'),
                                      ('user', 'u2'), ('assistant', 'a2'), ('user', 'now')]


async def test_every_slot_in_the_declared_order(monkeypatch):
    """System messages by slot (system input, history, runtime messages, custom
    messages), then the other messages by slot in their authored order, then the turn."""
    history = [{'role': 'user', 'content': 'u1'}, {'role': 'assistant', 'content': 'a1'},
               {'role': 'system', 'content': 'H'},  # a caller's system message in the middle of its history
               {'role': 'user', 'content': 'u2'}, {'role': 'assistant', 'content': 'a2'}]
    runtime = [{'role': 'system', 'content': 'R'}, {'role': 'user', 'content': 'ru'},
               {'role': 'assistant', 'content': 'ra'}]
    custom = [{'role': 'system', 'content': 'S1'}, {'role': 'assistant', 'content': 'C1'},
              {'role': 'system', 'content': 'S2'}, {'role': 'user', 'content': 'C2'}]
    chat = {'custom_messages': custom, 'messages_append_mode': True}
    wire, built = await run_once(monkeypatch, chat_graph(chat, system=True, runtime=True), message='now',
                                 history_messages=history, inputs={'rules': 'SI', 'earlier': runtime})
    assembled = [
        ('system', 'SI'), ('system', 'H'), ('system', 'R'), ('system', 'S1'), ('system', 'S2'),
        ('user', 'u1'), ('assistant', 'a1'), ('user', 'u2'), ('assistant', 'a2'),
        ('user', 'ru'), ('assistant', 'ra'), ('assistant', 'C1'), ('user', 'C2'),
        ('user', 'now')]
    assert sent(wire.requests[0]) == assembled
    # The chat node's own output (what any consumer of its chat port gets) is in that order too.
    assert [(m['role'], m['content']) for m in built.nodes['chat'].chat.messages] == assembled


async def test_files_of_the_current_turn_stay_right_before_its_message(monkeypatch):
    spec = chat_graph({'custom_messages': [{'role': 'system', 'content': 'S'}]})
    spec['edges'].append(edge('e-files', 'ask', 'files', 'chat', 'files'))
    wire, _ = await run_once(monkeypatch, spec, message='now', history_messages=HISTORY,
                             files=[{'name': 'file.txt', 'mime_type': 'text/plain',
                                     'data': 'data:text/plain;base64,ZmlsZSB0ZXh0'}])
    assert sent(wire.requests[0]) == [('system', 'S'), ('user', 'u1'), ('assistant', 'a1'), ('user', 'u2'),
                                      ('assistant', 'a2'), ('user', 'Attached file: file.txt\n\nfile text'), ('user', 'now')]


async def test_only_the_system_role_moves(monkeypatch):
    """A ``developer`` message inside the conversation keeps its place."""
    history = [{'role': 'user', 'content': 'u1'}, {'role': 'developer', 'content': 'D'},
               {'role': 'assistant', 'content': 'a1'}]
    chat = {'custom_messages': [{'role': 'system', 'content': 'S'}]}
    wire, _ = await run_once(monkeypatch, chat_graph(chat), message='now', history_messages=history)
    assert sent(wire.requests[0]) == [('system', 'S'), ('user', 'u1'), ('developer', 'D'), ('assistant', 'a1'),
                                      ('user', 'now')]


async def test_instructions_that_lead_the_request_keep_the_order_they_were_sent_in(monkeypatch):
    """A caller's leading ``developer`` and ``system`` messages reach the provider as sent."""
    history = [{'role': 'developer', 'content': 'D'}, {'role': 'system', 'content': 'H'},
               {'role': 'user', 'content': 'u1'}, {'role': 'assistant', 'content': 'a1'}]
    wire, _ = await run_once(monkeypatch, chat_graph(), message='now', history_messages=history)
    assert sent(wire.requests[0]) == [('developer', 'D'), ('system', 'H'), ('user', 'u1'), ('assistant', 'a1'),
                                      ('user', 'now')]


async def test_the_agent_loop_starts_from_the_same_order(monkeypatch):
    """With executed tools the system messages become the loop's one system prompt."""
    chat = {'custom_messages': [{'role': 'system', 'content': 'S'}]}
    wire, built = await run_once(monkeypatch, chat_graph(chat, system=True, tools=[lookup_tool()]), reply('done'),
                                 message='now', history_messages=HISTORY, inputs={'rules': 'SI'})
    assert sent(wire.requests[0]) == [('system', 'SI\n\nS'), ('user', 'u1'), ('assistant', 'a1'), ('user', 'u2'),
                                      ('assistant', 'a2'), ('user', 'now')]
    assert out(built, 'handle_generated_content') == 'done'


# ── the windows count the same after the reordering ──────────────────────


THREE_TURNS = [{'role': 'user', 'content': 'u1'}, {'role': 'system', 'content': 'H'},
               {'role': 'assistant', 'content': 'a1'}, {'role': 'user', 'content': 'u2'},
               {'role': 'assistant', 'content': 'a2'}, {'role': 'user', 'content': 'u3'},
               {'role': 'assistant', 'content': 'a3'}]


async def test_max_messages_counts_no_system_message_and_sends_them_all(monkeypatch):
    chat = {'custom_messages': [{'role': 'system', 'content': 'S'}], 'max_messages': 3}
    wire, _ = await run_once(monkeypatch, chat_graph(chat, system=True), message='now',
                             history_messages=THREE_TURNS, inputs={'rules': 'SI'})
    # Three: the current message and the newest whole turn; H's turn is left out, H is sent.
    assert sent(wire.requests[0]) == [('system', 'SI'), ('system', 'H'), ('system', 'S'), ('user', 'u3'),
                                      ('assistant', 'a3'), ('user', 'now')]


async def test_the_token_budget_keeps_every_system_message_and_whole_newer_turns(monkeypatch):
    long_turn = [{'role': 'user', 'content': 'tell me ' * 400}, {'role': 'system', 'content': 'H'},
                 {'role': 'assistant', 'content': 'a long answer ' * 400}]
    history = long_turn + [{'role': 'user', 'content': 'u2'}, {'role': 'assistant', 'content': 'a2'}]
    chat = {'custom_messages': [{'role': 'system', 'content': 'S'}], 'max_input_tokens': 200}
    wire, _ = await run_once(monkeypatch, chat_graph(chat), message='now', history_messages=history)
    assert sent(wire.requests[0]) == [('system', 'H'), ('system', 'S'), ('user', 'u2'), ('assistant', 'a2'),
                                      ('user', 'now')]


async def test_a_role_binding_window_counts_the_same(monkeypatch):
    chat = {'custom_messages': [{'role': 'system', 'content': 'S'}]}
    wire, _ = await run_once(monkeypatch, chat_graph(chat), message='now', history_messages=THREE_TURNS,
                             clients={'main': binding('m', max_messages=5)})
    assert sent(wire.requests[0]) == [('system', 'H'), ('system', 'S'), ('user', 'u2'), ('assistant', 'a2'),
                                      ('user', 'u3'), ('assistant', 'a3'), ('user', 'now')]


# ── llm without a chat node ──────────────────────────────────────────────


def chatless_graph():
    """user_input -> llm, the chat input's history wired to the llm's chat, ``rules`` to its system."""
    return {'schema_version': 2, 'nodes': [
        node('in', 'user_input'), node('rules', 'user_input', {'input': 'rules', 'port': 'TEXT'}),
        node('main', 'client', {'ref': 'main'}), node('llm', 'llm', {'stream': False}),
        node('out', 'end', {'output': 'reply'})],
        'edges': [edge('e1', 'in', 'message', 'llm', 'message'), edge('e2', 'in', 'history', 'llm', 'chat'),
                  edge('e3', 'rules', 'value', 'llm', 'system'), edge('e4', 'main', 'client', 'llm', 'client'),
                  edge('e5', 'llm', 'content', 'out', 'input')]}


@pytest.mark.parametrize('window', [None, 3], ids=['no window', 'max_messages'])
async def test_an_llm_with_wired_history_sends_its_system_then_the_historys(monkeypatch, window):
    history = [{'role': 'user', 'content': 'u1'}, {'role': 'assistant', 'content': 'a1'},
               {'role': 'system', 'content': 'H'}, {'role': 'user', 'content': 'u2'},
               {'role': 'assistant', 'content': 'a2'}]
    spec = chatless_graph()
    if window is not None:
        spec['nodes'][3]['data']['max_messages'] = window
    wire, _ = await run_once(monkeypatch, spec, message='now', history_messages=history, inputs={'rules': 'SI'})
    older = [] if window else [('user', 'u1'), ('assistant', 'a1')]
    assert sent(wire.requests[0]) == [('system', 'SI'), ('system', 'H'), *older, ('user', 'u2'),
                                      ('assistant', 'a2'), ('user', 'now')]


async def test_an_llm_fed_by_a_chat_node_puts_its_own_system_first_and_its_message_last(monkeypatch):
    spec = chat_graph({'custom_messages': [{'role': 'system', 'content': 'S'}]})
    spec['nodes'] += [node('rules', 'user_input', {'input': 'rules', 'port': 'TEXT'}),
                      node('extra', 'user_input', {'input': 'extra', 'port': 'TEXT'})]
    spec['edges'] += [edge('e-rules', 'rules', 'value', 'llm', 'system'),
                      edge('e-extra', 'extra', 'value', 'llm', 'message')]
    wire, _ = await run_once(monkeypatch, spec, message='now', history_messages=HISTORY,
                             inputs={'rules': 'LS', 'extra': 'more'})
    assert sent(wire.requests[0]) == [('system', 'LS'), ('system', 'S'), ('user', 'u1'), ('assistant', 'a1'),
                                      ('user', 'u2'), ('assistant', 'a2'), ('user', 'now'), ('user', 'more')]


# ── custom node ──────────────────────────────────────────────────────────


async def test_a_custom_nodes_chat_puts_its_system_message_before_the_history_it_is_given(monkeypatch):
    child = {'schema_version': 2, 'nodes': [
        node('args', 'user_input'), node('chat', 'chat', {'custom_messages': [{'role': 'system', 'content': 'CS'}]}),
        node('model', 'client', binding('child-model')), node('llm', 'llm', {'stream': False}),
        node('done', 'end', {'output': 'reply'})],
        'edges': [edge('c1', 'args', 'message', 'chat', 'message'), edge('c2', 'chat', 'chat', 'llm', 'chat'),
                  edge('c3', 'model', 'client', 'llm', 'client'), edge('c4', 'llm', 'content', 'done', 'input')]}
    spec = {'schema_version': 2, 'nodes': [node('in', 'user_input'), node('sub', 'inner', {'flow': child}),
                                           node('out', 'end', {'output': 'reply'})],
            'edges': [edge('x', 'in', 'message', 'sub', 'input'), edge('h', 'in', 'history', 'sub', 'history'),
                      edge('y', 'sub', 'reply', 'out', 'input')]}
    history = HISTORY[:2] + [{'role': 'system', 'content': 'H'}] + HISTORY[2:]
    wire, _ = await run_once(monkeypatch, spec, message='now', history_messages=history, clients={})
    assert sent(wire.requests[0]) == [('system', 'H'), ('system', 'CS'), ('user', 'u1'), ('assistant', 'a1'),
                                      ('user', 'u2'), ('assistant', 'a2'), ('user', 'now')]


# ── the Magic Worlds adventure chat, an authored v2 graph ───────────────────
#
# tests/fixtures/consumers/magic_worlds_adventure_chat.json is a v2 fixture
# based on the original mw-adventure-chat-v2 consumer. Its three llms take the
# conversation from chat nodes whose system prompt
# is a custom message: the read-card planner (role ``preflight``), the game master
# (``primary``, with the read-card context on its system input) and the turn
# metadata (``metadata``: the game master's chat, its own instructions on its
# system input, the game master's reply as its message). The budget below is what
# that backend writes on the chat nodes (truncation ``token_budget``); with it,
# the windowing step of the chat node before magic-llm took the windows over sent
# exactly the sequences asserted here.

ADVENTURE = Path(__file__).resolve().parents[1] / 'fixtures' / 'consumers' / 'magic_worlds_adventure_chat.json'
BUDGET = {'max_messages': 100, 'max_input_tokens': 100_000, 'truncation_strategy': 'token_budget'}
TEN = [{'role': 'user' if index % 2 == 0 else 'assistant', 'content': f'{"ua"[index % 2]}{index // 2 + 1}'}
       for index in range(10)]


def adventure(card_table=None):
    graph = json.loads(ADVENTURE.read_text(encoding='utf-8'))
    if card_table is not None:  # the backend writes the authorized card snapshots there
        next(item for item in graph['nodes'] if item['id'] == 'mw_read_card_snapshots')['data']['text'] = (
            json.dumps(card_table))
    return graph


def system_texts(request):
    return [message['content'] for message in request['messages'] if message['role'] == 'system']


@pytest.mark.parametrize('read_card', [False, True], ids=['no card read', 'card read'])
async def test_the_adventure_chat_sends_its_system_prompts_before_the_history(monkeypatch, read_card):
    metadata = {'forwardOptions': [], 'imagePrompt': '', 'language': 'en'}
    planner = (reply(None, calls=[call('r1', 'mw_read_card', {'card_id': 'c1'})]) if read_card
               else reply('NO_CARD_READ'))
    wire = OpenAIWire(planner, chunks({'content': 'The story goes on.'}),
                      reply(None, calls=[call('m1', 'mw_emit_turn_metadata', metadata)])).install(monkeypatch)
    clients = {role: binding(f'{role}-model', **BUDGET) for role in ('primary', 'metadata', 'preflight')}
    built, events = await run(adventure({'c1': 'Card one: a lighthouse keeper.'} if read_card else None),
                              message='now', history_messages=copy.deepcopy(TEN), clients=clients)
    assert failures(events) == []

    requests = {request['model']: request for request in wire.requests}
    assert [request['model'] for request in wire.requests] == ['preflight-model', 'primary-model', 'metadata-model']
    conversation = ['user', 'assistant'] * 5
    assert [(m['role'], m['content']) for m in requests['primary-model']['messages'][-11:]] == [
        *((m['role'], m['content']) for m in TEN), ('user', 'now')]

    preflight = requests['preflight-model']
    assert roles(preflight) == ['system', *conversation, 'user']
    assert system_texts(preflight)[0].startswith('You are a silent retrieval planner')

    primary = requests['primary-model']
    assert roles(primary) == ['system'] * (2 if read_card else 1) + [*conversation, 'user']
    game_master = system_texts(primary)[-1]
    assert game_master.startswith('You are the private game master')
    if read_card:
        assert system_texts(primary)[0].startswith('Private read-card context.')
        assert 'Card one: a lighthouse keeper.' in system_texts(primary)[0]

    turn_metadata = requests['metadata-model']
    assert roles(turn_metadata) == ['system', 'system', *conversation, 'user', 'user']
    assert system_texts(turn_metadata)[0].startswith('You produce safe turn metadata.')
    assert system_texts(turn_metadata)[1] == game_master
    assert sent(turn_metadata)[-2:] == [('user', 'now'), ('user', 'The story goes on.')]
    assert out(built, 'handle-tool-calls', 'mw_metadata_llm')['tool_calls'][0]['function']['name'] == (
        'mw_emit_turn_metadata')
