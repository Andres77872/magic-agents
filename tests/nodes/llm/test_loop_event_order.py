"""The run events of an agent loop come in the order things happened.

An llm with executed tools runs magic-llm's agent loop. Its events follow the
loop: a turn's text, then that turn's tool calls (``TOOL_CALL``, in the order
the model made them), what the tools reported while they ran (``TOOL_USAGE``),
their results (``TOOL_RESULT``), then the next turn. Streamed, the turns' text
and the tool events interleave; not streamed, the tool events come turn by
turn before the reply. The node's ``content`` output is the final answer in
both modes: an intermediate turn's text is only on ``stream``.

Graphs run on a real MagicLLM ``openai`` client with a scripted HTTP client
(tests/support/openai_wire.py).
"""
from __future__ import annotations

import copy

import pytest

from magic_agents import run_agent
from magic_agents.agt_flow import build
from tests.execution.interrupts.support import requests, resume, start
from tests.support.openai_wire import (OpenAIWire, call, chunks, failures, llm_graph, lookup_tool, node, out, reply,
                                       stream_call)

pytestmark = pytest.mark.asyncio

SEPARATOR = '\n\n'  # magic-llm's default content_separator between streamed turns


async def run(spec: dict, **run_kwargs):
    """Build and run ``spec`` (message 'hi'); return (built graph, events)."""
    built = build(copy.deepcopy(spec), message='hi')
    return built, [event async for event in run_agent(built, **run_kwargs)]


def turn(stream: bool, text: str | None, *calls: tuple, response_id: str):
    """One model turn: its text, then its calls ((id, name, arguments) each)."""
    if stream:
        deltas = ([{'content': text}] if text else []) + (
            [{'tool_calls': [stream_call(index, *item) for index, item in enumerate(calls)]}] if calls else [])
        return chunks(*deltas, response_id=response_id)
    return reply(text, calls=[call(*item) for item in calls], response_id=response_id)


def sequence(events: list, node_id: str = 'llm') -> list[tuple]:
    """What node ``node_id`` did, in event order: its text (consecutive chunks joined), tool events, lifecycle."""
    seen: list[tuple] = []
    for event in events:
        kind, content = event.get('type'), event.get('content')
        if kind == 'content' and event.get('source_node') == node_id:
            text = content.choices[0].delta.content
            if text and seen and seen[-1][0] == 'text':
                seen[-1] = ('text', seen[-1][1] + text)
            elif text:
                seen.append(('text', text))
        elif kind == 'debug' and isinstance(content, dict) and content.get('node_id') == node_id:
            data = content.get('data') or {}
            name = content.get('event_type')
            if name == 'TOOL_CALL' and data.get('execution') == 'client':
                seen.append(('client_calls', [item['id'] for item in data['tool_calls']]))
            elif name == 'TOOL_CALL':
                seen.append(('call', data['tool_calls'][0]['id']))
            elif name == 'TOOL_RESULT':
                seen.append(('result', data['tool_call_id']))
            elif name == 'TOOL_USAGE':
                seen.append(('usage', data.get('tool_call_id')))
            elif name == 'INTERRUPTED':
                seen.append(('interrupted', data['payload']['tool_call_id']))
        elif kind in ('node.started', 'node.completed') and content.get('node_id') == node_id:
            seen.append((kind,))
    return seen


def two_lookups(stream: bool):
    """Turn 1 says something and calls lookup twice; turn 2 answers."""
    return (turn(stream, 'Checking both.', ('c1', 'lookup', {'q': 'a'}), ('c2', 'lookup', {'q': 'b'}),
                 response_id='r1'),
            turn(stream, 'Both found.', response_id='r2'))


async def test_a_streamed_turn_is_followed_by_its_calls_and_results_then_the_next_turn(monkeypatch):
    OpenAIWire(*two_lookups(True)).install(monkeypatch)
    built, events = await run(llm_graph({'stream': True}, outputs=('content', 'stream'), tools=[lookup_tool()]),
                              lifecycle_events=True)
    assert failures(events) == []
    assert sequence(events) == [
        ('node.started',),
        ('text', 'Checking both.'),
        ('call', 'c1'), ('call', 'c2'), ('result', 'c1'), ('result', 'c2'),
        ('text', SEPARATOR + 'Both found.'),
        ('node.completed',),
    ]
    # content is the final answer; the stream (and an edge from it) has every turn.
    assert out(built, 'handle_generated_content') == 'Both found.'
    assert built.nodes['out-stream'].inputs['handle_flow_input'] == 'Checking both.' + SEPARATOR + 'Both found.'


async def test_not_streamed_the_tool_events_come_turn_by_turn_before_the_reply(monkeypatch):
    OpenAIWire(*two_lookups(False)).install(monkeypatch)
    built, events = await run(llm_graph({'stream': False}, tools=[lookup_tool()]), lifecycle_events=True)
    assert failures(events) == []
    assert sequence(events) == [
        ('node.started',),
        ('call', 'c1'), ('call', 'c2'), ('result', 'c1'), ('result', 'c2'),
        ('text', 'Both found.'),
        ('node.completed',),
    ]
    assert out(built, 'handle_generated_content') == 'Both found.'


@pytest.mark.parametrize('stream', [False, True])
async def test_each_turn_s_calls_and_results_come_before_the_next_turn_s(monkeypatch, stream):
    OpenAIWire(turn(stream, 'First.', ('c1', 'lookup', {'q': 'a'}), ('c2', 'lookup', {'q': 'b'}), response_id='r1'),
               turn(stream, 'Second.', ('c3', 'lookup', {'q': 'c'}), response_id='r2'),
               turn(stream, 'Done.', response_id='r3')).install(monkeypatch)
    built, events = await run(llm_graph({'stream': stream}, tools=[lookup_tool()]))
    assert failures(events) == []
    tools = [('call', 'c1'), ('call', 'c2'), ('result', 'c1'), ('result', 'c2')]
    if stream:
        assert sequence(events) == [('text', 'First.'), *tools, ('text', SEPARATOR + 'Second.'),
                                    ('call', 'c3'), ('result', 'c3'), ('text', SEPARATOR + 'Done.')]
    else:
        assert sequence(events) == [*tools, ('call', 'c3'), ('result', 'c3'), ('text', 'Done.')]
    assert out(built, 'handle_generated_content') == 'Done.'


@pytest.mark.parametrize('stream', [False, True])
async def test_json_output_parses_the_final_answer_only(monkeypatch, stream):
    # Braces in the first turn's text: joined with the answer, the text would not parse.
    OpenAIWire(turn(stream, 'Looking up {"q": "a"}.', ('c1', 'lookup', {'q': 'a'}), response_id='r1'),
               turn(stream, '{"found": "a"}', response_id='r2')).install(monkeypatch)
    built, events = await run(llm_graph({'stream': stream, 'json_output': True}, tools=[lookup_tool()]))
    assert failures(events) == []
    assert out(built, 'handle_generated_content') == {'found': 'a'}


ASK = {'type': 'function', 'function': {'name': 'ask_user', 'description': 'Ask the person a question.',
                                         'parameters': {'type': 'object', 'properties': {'question': {'type': 'string'}},
                                                        'required': ['question']}}}


@pytest.mark.parametrize('stream', [False, True])
async def test_a_stop_at_a_caller_tool_reports_the_executed_calls_then_the_pending_ones(monkeypatch, stream):
    OpenAIWire(turn(stream, 'Looking.', ('c1', 'lookup', {'q': 'a'}), response_id='r1'),
               turn(stream, 'One question.', ('c2', 'lookup', {'q': 'b'}), ('c3', 'ask_user', {'question': 'Which?'}),
                    response_id='r2')).install(monkeypatch)
    spec = llm_graph({'stream': stream}, outputs=('content', 'tool_calls'),
                     tools=[lookup_tool(), node('ask', 'node_tool', {'tool': ASK})])
    built, events = await run(spec)
    assert failures(events) == []
    if stream:
        assert sequence(events) == [('text', 'Looking.'), ('call', 'c1'), ('result', 'c1'),
                                    ('text', SEPARATOR + 'One question.'), ('call', 'c2'), ('result', 'c2'),
                                    ('client_calls', ['c3'])]
    else:
        assert sequence(events) == [('call', 'c1'), ('result', 'c1'), ('call', 'c2'), ('result', 'c2'),
                                    ('text', 'One question.'), ('client_calls', ['c3'])]
    # The text of the turn that called the caller's tool, as the envelope's messages have it.
    assert out(built, 'handle_generated_content') == 'One question.'
    [*_, last_turn, _] = out(built, 'handle-tool-calls')['messages']
    assert (last_turn['role'], last_turn['content']) == ('assistant', 'One question.')


@pytest.mark.parametrize('stream', [False, True])
async def test_an_over_limit_result_is_reported_between_its_call_and_the_next_turn(monkeypatch, stream):
    code = 'def run(handler):\n    return "x" * 500\n'
    tool = node('py', 'python_exec', {'code': code, 'tool_mode': True, 'tool_name': 'long_text',
                                      'tool_parameters': {'type': 'object', 'properties': {}},
                                      'safety_mode': 'in_process', 'max_output_chars': 100})
    OpenAIWire(turn(stream, 'Reading.', ('c1', 'long_text', {}), response_id='r1'),
               turn(stream, 'Too long.', response_id='r2')).install(monkeypatch)
    _, events = await run(llm_graph({'stream': stream}, tools=[tool]))
    assert failures(events) == []
    if stream:
        assert sequence(events) == [('text', 'Reading.'), ('call', 'c1'), ('result', 'c1'),
                                    ('text', SEPARATOR + 'Too long.')]
    else:
        assert sequence(events) == [('call', 'c1'), ('result', 'c1'), ('text', 'Too long.')]
    [result] = [event['content']['data'] for event in events if event['type'] == 'debug'
                and event['content'].get('event_type') == 'TOOL_RESULT']
    assert (result['status'], result['output_limit_exceeded'], result['output_limit_chars']) == ('error', True, 100)


def model_tool() -> dict:
    """An executed tool ``ask_model``: a sub-flow whose own llm answers (its usage is TOOL_USAGE)."""
    child = llm_graph({})
    return node('helper', 'inner', {
        'tool_mode': True, 'tool_name': 'ask_model', 'tool_description': 'Ask another model.',
        'tool_parameters': {'type': 'object', 'properties': {'q': {'type': 'string'}}, 'required': ['q']},
        'flow': child})


@pytest.mark.parametrize('stream', [False, True])
async def test_a_sub_flow_tool_s_usage_comes_between_its_call_and_its_result(monkeypatch, stream):
    OpenAIWire(turn(stream, 'Asking.', ('c1', 'ask_model', {'q': 'a'}), response_id='r1'),
               reply('Lima', response_id='child-1'),  # the sub-flow's llm (not streamed)
               turn(stream, 'It said Lima.', response_id='r2')).install(monkeypatch)
    built, events = await run(llm_graph({'stream': stream}, tools=[model_tool()]))
    assert failures(events) == []
    tools = [('call', 'c1'), ('usage', 'c1'), ('result', 'c1')]
    if stream:
        assert sequence(events) == [('text', 'Asking.'), *tools, ('text', SEPARATOR + 'It said Lima.')]
    else:
        assert sequence(events) == [*tools, ('text', 'It said Lima.')]
    # The sub-flow's own text never reaches the run.
    assert [event for event in events if event['type'] == 'content' and event.get('source_node') != 'llm'] == []
    assert out(built, 'handle_generated_content') == 'It said Lima.'


APPROVAL = {'message': 'Look this up?', 'rejection': 'The user did not allow this lookup.'}


@pytest.mark.parametrize('stream', [False, True])
async def test_an_approval_pause_reports_the_call_once_with_its_result_after_the_answer(monkeypatch, stream):
    OpenAIWire(turn(stream, 'May I?', ('c1', 'lookup', {'q': 'a'}), response_id='r1'),
               turn(stream, 'Found it.', response_id='r2')).install(monkeypatch)
    tool = lookup_tool()
    tool['data']['approval'] = APPROVAL
    spec = llm_graph({'stream': stream}, tools=[tool])

    _, events, kept = await start(spec)
    [request] = requests(events)
    # Paused before the call ran: the request says which call; no TOOL_CALL yet.
    assert sequence(events) == [('node.started',), *([('text', 'May I?')] if stream else []), ('interrupted', 'c1')]

    built, events, done = await resume(spec, kept, {request['interrupt_id']: {'approved': True}})
    assert failures(events) == [] and done['state']['status'] == 'completed'
    after = sequence(events)
    if stream:
        # The continuation replays the confirmed turn (its text streams again), then runs the call.
        assert after == [('node.started',), ('text', 'May I?'), ('call', 'c1'), ('result', 'c1'),
                         ('text', SEPARATOR + 'Found it.'), ('node.completed',)]
    else:
        assert after == [('node.started',), ('call', 'c1'), ('result', 'c1'), ('text', 'Found it.'),
                         ('node.completed',)]
    assert out(built, 'handle_generated_content') == 'Found it.'


async def test_a_recorded_streamed_loop_keeps_its_visible_output_markers(monkeypatch):
    """The consumer's resume filter and commit (api.magic_llm's) accept every content event of the interleaved run."""
    from magic_agents.execution.memory_store import MemoryExecutionStore, execution_snapshot
    from magic_agents.execution.recorder import current_scope
    from magic_agents.hooks.runtime_config import RuntimeConfig

    OpenAIWire(*two_lookups(True)).install(monkeypatch)
    spec = llm_graph({'stream': True}, tools=[lookup_tool()])
    store, snapshot = MemoryExecutionStore(), execution_snapshot(spec)
    built = build(copy.deepcopy(spec), message='hi')
    events, text = [], ''
    async for event in run_agent(built, hooks=RuntimeConfig(execution_store=store, execution_snapshot=snapshot)):
        events.append(event)
        if event['type'] != 'content':
            continue
        delta = event['content'].choices[0].delta
        part, _, offsets = current_scope().filter_visible_output(
            delta.content or '', '', event['content'].extras['native_execution_output'])
        text += part
        await current_scope().commit_visible_output(assistant_message_id='message', assistant_text=text,
                                                    reasoning='', **offsets)
    assert failures(events) == []
    assert sequence(events) == [('text', 'Checking both.'), ('call', 'c1'), ('call', 'c2'), ('result', 'c1'),
                                ('result', 'c2'), ('text', SEPARATOR + 'Both found.')]
    assert text == 'Checking both.' + SEPARATOR + 'Both found.'
    record = await store.load(snapshot.identity)
    assert record.state.status == 'completed'
