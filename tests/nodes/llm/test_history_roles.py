"""Every message of an llm's conversation reaches the request, whatever its role."""
import pytest

from tests.support.openai_wire import OpenAIWire, edge, llm_graph, reply, run


@pytest.mark.asyncio
async def test_a_developer_message_in_the_conversation_is_sent(monkeypatch):
    wire = OpenAIWire(reply('ok')).install(monkeypatch)
    spec = llm_graph({})
    spec['edges'].append(edge('e-history', 'in', 'history', 'llm', 'chat'))
    history = [{'role': 'user', 'content': 'earlier'}, {'role': 'assistant', 'content': 'noted'},
               {'role': 'developer', 'content': 'Answer in one word.'}]
    await run(spec, message='now', history_messages=history)
    sent = [(message['role'], message['content']) for message in wire.requests[0]['messages']]
    assert sent == [('user', 'earlier'), ('assistant', 'noted'), ('developer', 'Answer in one word.'), ('user', 'now')]


CALL = {'id': 'c1', 'type': 'function', 'function': {'name': 'lookup', 'arguments': '{}'}}


@pytest.mark.asyncio
async def test_every_field_of_a_conversation_message_reaches_the_request(monkeypatch):
    wire = OpenAIWire(reply('ok')).install(monkeypatch)
    spec = llm_graph({})
    spec['edges'].append(edge('e-history', 'in', 'history', 'llm', 'chat'))
    history = [
        {'role': 'system', 'content': 'Be brief.', 'name': 'policy'},
        {'role': 'user', 'content': 'earlier', 'name': 'ana'},
        {'role': 'assistant', 'content': 'noted', 'name': 'helper', 'reasoning_content': 'She wants it short.'},
        {'role': 'assistant', 'content': None, 'tool_calls': [CALL], 'reasoning_content': 'Look it up.'},
        {'role': 'tool', 'tool_call_id': 'c1', 'content': 'found'},
        {'role': 'assistant', 'content': [{'type': 'text', 'text': 'In parts.'}]},
    ]
    await run(spec, message='now', history_messages=history)
    assert wire.requests[0]['messages'] == [*history, {'role': 'user', 'content': 'now'}]
