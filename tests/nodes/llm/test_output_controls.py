"""Structured output, reasoning and provider records on the llm node.

Graphs (version 2) run on a real MagicLLM ``openai`` client whose HTTP client is
scripted (tests/support/openai_wire.py): each test checks the request body the
provider received, the run's events and the llm node's outputs.
"""
from __future__ import annotations

import copy
import json

import pytest

from magic_agents.agt_flow import build
from magic_agents.spec import GraphValidationError
from tests.support.openai_wire import (OpenAIWire, call, chunks, deltas, edge, failures, llm_graph, lookup_tool,
                                       node, of_type, out, reply, run, stream_call)

pytestmark = pytest.mark.asyncio

SCHEMA = {
    'type': 'object',
    'properties': {'city': {'type': 'string'}, 'population': {'type': 'integer'}},
    'required': ['city', 'population'],
    'additionalProperties': False,
}
ANSWER = {'city': 'Lima', 'population': 10}


# ── structured output ─────────────────────────────────────────────────────


async def test_a_schema_in_data_is_sent_as_the_response_format_and_the_parsed_reply_is_delivered(monkeypatch):
    wire = OpenAIWire(reply(json.dumps(ANSWER))).install(monkeypatch)
    spec = llm_graph({'stream': False, 'structured_output': {'schema': SCHEMA, 'name': 'city'}},
                     outputs=('content', 'structured'))
    built, events = await run(spec)
    assert failures(events) == []
    assert wire.requests[0]['response_format'] == {
        'type': 'json_schema', 'json_schema': {'name': 'city', 'schema': SCHEMA, 'strict': True}}
    assert out(built, 'handle_structured_output') == ANSWER
    assert out(built, 'handle_generated_content') == json.dumps(ANSWER)


async def test_the_schema_input_supplies_the_schema_of_a_streamed_reply(monkeypatch):
    text = json.dumps(ANSWER)
    wire = OpenAIWire(chunks({'content': text[:9]}, {'content': text[9:]})).install(monkeypatch)
    spec = llm_graph({'stream': True}, outputs=('structured',), schema_input=True)
    built, events = await run(spec, inputs={'shape': SCHEMA})
    assert failures(events) == []
    assert wire.requests[0]['stream'] is True
    assert wire.requests[0]['response_format']['json_schema']['schema'] == SCHEMA
    assert out(built, 'handle_structured_output') == ANSWER


async def test_the_schema_input_wins_over_the_schema_in_data(monkeypatch):
    other = {'type': 'object', 'properties': {'x': {'type': 'integer'}}}
    wire = OpenAIWire(reply(json.dumps(ANSWER))).install(monkeypatch)
    spec = llm_graph({'structured_output': {'schema': other, 'strict': False}}, outputs=('structured',),
                     schema_input=True)
    built, _ = await run(spec, inputs={'shape': SCHEMA})
    sent = wire.requests[0]['response_format']['json_schema']
    assert (sent['schema'], sent['strict'], sent['name']) == (SCHEMA, False, 'response')
    assert out(built, 'handle_structured_output') == ANSWER


@pytest.mark.parametrize('stream', [False, True])
async def test_a_reply_that_breaks_the_schema_fails_the_node_with_its_code(monkeypatch, stream):
    text = json.dumps({'city': 5, 'population': 1})
    OpenAIWire(chunks({'content': text}) if stream else reply(text)).install(monkeypatch)
    spec = llm_graph({'stream': stream, 'structured_output': {'schema': SCHEMA}}, outputs=('content', 'structured'))
    built, events = await run(spec)
    (failure,) = [item for item in failures(events) if item.get('node_id') == 'llm']
    assert failure['error_type'] == 'StructuredOutputValidationError'
    assert failure['error_code'] == 'STRUCTURED_OUTPUT_INVALID'
    assert failure['context'] == {'json_path': '$.city', 'schema_path': 'properties/city/type', 'validator': 'type'}
    assert 'handle_structured_output' not in built.nodes['llm'].outputs
    assert 'handle_generated_content' not in built.nodes['llm'].outputs


async def test_a_provider_without_structured_output_fails_before_any_request(monkeypatch):
    wire = OpenAIWire().install(monkeypatch)
    spec = llm_graph({'structured_output': {'schema': SCHEMA}}, outputs=('structured',),
                     api_info={'api_key': 'test-only', 'base_url': 'https://api.deepseek.com'})
    _, events = await run(spec)
    (failure,) = [item for item in failures(events) if item.get('node_id') == 'llm']
    assert failure['error_type'] == 'UnsupportedFeatureError'
    assert failure['error_code'] == 'PROVIDER_FEATURE_UNSUPPORTED'
    assert failure['context'] == {'provider': 'deepseek', 'feature': 'structured_output'}
    assert wire.requests == []


@pytest.mark.parametrize('stream', [False, True])
async def test_with_tools_the_schema_applies_to_the_final_answer(monkeypatch, stream):
    final = json.dumps(ANSWER)
    if stream:
        replies = (chunks({'content': 'checking'}, {'tool_calls': [stream_call(0, 'c1', 'lookup', {'q': 'lima'})]}),
                   chunks({'content': final}, response_id='stream-2'))
    else:
        replies = (reply('checking', calls=[call('c1', 'lookup', {'q': 'lima'})]), reply(final, response_id='reply-2'))
    wire = OpenAIWire(*replies).install(monkeypatch)
    spec = llm_graph({'stream': stream, 'structured_output': {'schema': SCHEMA}}, outputs=('structured', 'tool_calls'),
                     tools=[lookup_tool()])
    built, events = await run(spec)
    assert failures(events) == []
    assert [request['response_format']['json_schema']['schema'] for request in wire.requests] == [SCHEMA, SCHEMA]
    # The tool's result as magic-llm's executor serializes it.
    assert wire.requests[1]['messages'][-1] == {'role': 'tool', 'tool_call_id': 'c1', 'content': '"found lima"'}
    assert out(built, 'handle_structured_output') == ANSWER


async def test_json_output_still_parses_the_text_without_a_schema(monkeypatch):
    wire = OpenAIWire(reply('Here:\n```json\n{"a": 1}\n```')).install(monkeypatch)
    built, events = await run(llm_graph({'json_output': True}))
    assert failures(events) == []
    assert 'response_format' not in wire.requests[0]
    assert out(built, 'handle_generated_content') == {'a': 1}


def validation_errors(spec, **kwargs):
    with pytest.raises(GraphValidationError) as raised:
        build(copy.deepcopy(spec), message='hi', **kwargs)
    return raised.value.errors


async def test_structured_output_without_a_schema_needs_the_schema_input():
    (error,) = validation_errors(llm_graph({'structured_output': {'name': 'city'}}))
    assert (error['code'], error['node_id'], error['port']) == ('REQUIRED_INPUT', 'llm', 'schema')
    assert error['message'] == ("llm node 'llm' needs its input port 'schema' (SCHEMA) connected: "
                                "structured_output has no schema.")


async def test_the_structured_output_needs_a_schema():
    (error,) = validation_errors(llm_graph({}, outputs=('structured',)))
    assert (error['code'], error['node_id'], error['port']) == ('REQUIRED_INPUT', 'llm', 'schema')
    assert error['message'] == ("llm node 'llm' needs its input port 'schema' (SCHEMA) connected: "
                                "its output 'structured' is connected and there is no schema in data.")


async def test_an_invalid_json_schema_is_invalid_data():
    (error,) = validation_errors(llm_graph({'structured_output': {'schema': {'type': 'no-such-type'}}}))
    assert (error['code'], error['node_id']) == ('INVALID_DATA', 'llm')
    assert 'structured_output schema is not a valid JSON Schema' in error['message']


# ── reasoning ─────────────────────────────────────────────────────────────


async def test_reasoning_effort_is_sent_as_the_providers_reasoning_setting(monkeypatch):
    wire = OpenAIWire(reply('ok')).install(monkeypatch)
    await run(llm_graph({'reasoning_effort': 'high'}))
    assert wire.requests[0]['reasoning_effort'] == 'high'


async def test_a_reasoning_budget_the_provider_cannot_take_fails_before_any_request(monkeypatch):
    wire = OpenAIWire().install(monkeypatch)
    _, events = await run(llm_graph({'reasoning_effort': 'high', 'reasoning_budget_tokens': 2048}))
    (failure,) = [item for item in failures(events) if item.get('node_id') == 'llm']
    assert failure['error_code'] == 'PROVIDER_FEATURE_UNSUPPORTED'
    assert failure['context'] == {'provider': 'openai', 'feature': 'reasoning_config budget_tokens'}
    assert wire.requests == []


async def test_streamed_reasoning_is_its_own_event_kind_and_output(monkeypatch):
    OpenAIWire(chunks({'reasoning_content': 'Think '}, {'reasoning_content': 'hard.'},
                      {'content': 'Lima'}, {'content': '!'})).install(monkeypatch)
    built, events = await run(llm_graph({'stream': True}, outputs=('content', 'reasoning')))
    assert failures(events) == []
    assert [delta.reasoning_content for delta in deltas(events, 'reasoning')] == ['Think ', 'hard.']
    assert all(not delta.content for delta in deltas(events, 'reasoning'))
    assert ''.join(delta.content or '' for delta in deltas(events, 'content')) == 'Lima!'
    assert all(delta.reasoning_content is None for delta in deltas(events, 'content'))
    assert {event['source_node'] for event in of_type(events, 'reasoning')} == {'llm'}
    assert out(built, 'handle_reasoning_content') == 'Think hard.'
    assert out(built, 'handle_generated_content') == 'Lima!'


async def test_a_non_streamed_reply_reports_its_reasoning_once(monkeypatch):
    OpenAIWire(reply('Lima', reasoning='Because.')).install(monkeypatch)
    built, events = await run(llm_graph({'stream': False}, outputs=('content', 'reasoning')))
    assert [delta.reasoning_content for delta in deltas(events, 'reasoning')] == ['Because.']
    assert [delta.content for delta in deltas(events, 'content')] == ['Lima']
    assert deltas(events, 'content')[0].reasoning_content is None
    assert out(built, 'handle_reasoning_content') == 'Because.'


@pytest.mark.parametrize('stream', [False, True])
async def test_without_reasoning_nothing_changes_shape(monkeypatch, stream):
    OpenAIWire(chunks({'content': 'Lima'}) if stream else reply('Lima')).install(monkeypatch)
    built, events = await run(llm_graph({'stream': stream}, outputs=('content', 'reasoning')))
    assert of_type(events, 'reasoning') == []
    assert ''.join(delta.content or '' for delta in deltas(events, 'content')) == 'Lima'
    assert out(built, 'handle_reasoning_content') == ''


@pytest.mark.parametrize('stream', [False, True])
async def test_reasoning_of_every_agent_loop_turn_is_kept(monkeypatch, stream):
    if stream:
        replies = (chunks({'reasoning_content': 'Need data.'}, {'tool_calls': [stream_call(0, 'c1', 'lookup', {'q': 'x'})]}),
                   chunks({'reasoning_content': 'Got it.'}, {'content': 'done'}, response_id='stream-2'))
    else:
        replies = (reply(None, reasoning='Need data.', calls=[call('c1', 'lookup', {'q': 'x'})]),
                   reply('done', reasoning='Got it.', response_id='reply-2'))
    OpenAIWire(*replies).install(monkeypatch)
    built, events = await run(llm_graph({'stream': stream}, outputs=('content', 'reasoning'), tools=[lookup_tool()]))
    assert failures(events) == []
    assert out(built, 'handle_reasoning_content') == 'Need data.\n\nGot it.'
    assert ''.join(delta.reasoning_content for delta in deltas(events, 'reasoning')) == 'Need data.Got it.'
    assert all(delta.reasoning_content is None for delta in deltas(events, 'content'))


async def test_an_inner_flow_forwards_its_llms_reasoning_as_reasoning(monkeypatch):
    OpenAIWire(chunks({'reasoning_content': 'Hmm.'}, {'content': 'Lima'})).install(monkeypatch)
    # The inner node's reasoning_stream is wired, so the child's reasoning reaches the run.
    spec = {'schema_version': 2,
            'nodes': [node('in', 'user_input'), node('sub', 'inner', {'flow': llm_graph({'stream': True})}),
                      node('out', 'end', {'output': 'reply'}), node('thought', 'end', {'output': 'thoughts'})],
            'edges': [edge('e1', 'in', 'message', 'sub', 'input'), edge('e2', 'sub', 'content', 'out', 'input'),
                      edge('e3', 'sub', 'reasoning_stream', 'thought', 'input')]}
    built, events = await run(spec)
    assert failures(events) == []
    assert [event['source_node_path'] for event in of_type(events, 'reasoning')] == [['sub', 'llm']]
    assert [delta.reasoning_content for delta in deltas(events, 'reasoning')] == ['Hmm.']
    assert all(delta.reasoning_content is None for delta in deltas(events, 'content'))
    assert out(built, 'handle_execution_content', 'sub') == 'Lima'
    assert built.nodes['thought'].inputs == {'handle_flow_input': 'Hmm.'}  # the wired edge gets the whole text


# ── provider records ──────────────────────────────────────────────────────

FORCED_TOOL = {'type': 'function', 'function': {'name': 'pick', 'description': 'Pick one.',
                                                 'parameters': {'type': 'object', 'properties': {}}}}
ADJUSTMENT = {'option': 'tool_choice', 'requested': 'required', 'sent': 'auto',
              'reason': 'model_rejects_forced_tool_use'}


@pytest.mark.parametrize('stream', [False, True])
async def test_request_adjustments_reach_the_content_events(monkeypatch, stream):
    wire = OpenAIWire(chunks({'content': 'no pick'}) if stream else reply('no pick')).install(monkeypatch)
    spec = llm_graph({'stream': stream, 'extra_data': {'tool_choice': 'required'}}, model='claude-sonnet-5-5',
                     outputs=('content', 'tool_calls'), tools=[node('pick', 'node_tool', {'tool': FORCED_TOOL})])
    _, events = await run(spec)
    assert failures(events) == []
    assert wire.requests[0]['tool_choice'] == 'auto'
    records = [event['content'].extras for event in of_type(events, 'content') if event['content'].extras]
    assert records[0]['request_adjustments'] == [ADJUSTMENT]


async def test_the_agent_loop_reports_the_adjustments_of_every_request(monkeypatch):
    wire = OpenAIWire(reply(None, calls=[call('c1', 'lookup', {'q': 'x'})]),
                      reply('done', response_id='reply-2')).install(monkeypatch)
    spec = llm_graph({'stream': False, 'extra_data': {'tool_choice': 'required'}}, model='claude-sonnet-5-5',
                     tools=[lookup_tool()])
    _, events = await run(spec)
    assert failures(events) == []
    assert [request['tool_choice'] for request in wire.requests] == ['auto', 'auto']
    (frame,) = of_type(events, 'content')
    assert frame['content'].extras['request_adjustments'] == [ADJUSTMENT, ADJUSTMENT]


@pytest.mark.parametrize('stream', [False, True])
async def test_a_reply_without_provider_records_has_no_extras(monkeypatch, stream):
    OpenAIWire(chunks({'content': 'ok'}) if stream else reply('ok')).install(monkeypatch)
    _, events = await run(llm_graph({'stream': stream}))
    assert [event['content'].extras for event in of_type(events, 'content')
            if (event['content'].extras or {}).keys() - {'native_execution_output'}] == []
