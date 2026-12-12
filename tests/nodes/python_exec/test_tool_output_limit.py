"""A python_exec tool result over max_output_chars is never cut: an error result, or a declared preview."""
import json

import pytest

from magic_agents.agt_flow import build
from magic_agents.spec import GraphValidationError
from tests.support.openai_wire import OpenAIWire, call, edge, llm_graph, node, of_type, reply, run

LONG = 'def run(handler):\n    return "a" * 50 + "b" * 3000 + "z" * 50\n'


def python_tool(**data):
    return node('py', 'python_exec', {'code': LONG, 'tool_mode': True, 'tool_name': 'long_text',
                                      'tool_parameters': {'type': 'object', 'properties': {}},
                                      'safety_mode': 'in_process', 'max_output_chars': 400, **data})


def tool_results(events):
    return [event['content']['data'] for event in of_type(events, 'debug')
            if event['content'].get('event_type') == 'TOOL_RESULT']


@pytest.mark.asyncio
async def test_over_limit_result_is_an_error_result_with_its_sizes(monkeypatch):
    wire = OpenAIWire(reply(calls=[call('c1', 'long_text')]), reply('done')).install(monkeypatch)
    _, events = await run(llm_graph({}, tools=[python_tool()]))
    sent = [message for message in wire.requests[1]['messages'] if message['role'] == 'tool']
    result = json.loads(sent[0]['content'])
    assert result['type'] == 'ToolOutputLimitError'
    assert result['limit_chars'] == 400 and result['output_chars'] > 3100
    assert 'bbbb' not in sent[0]['content']
    [frame] = tool_results(events)
    assert frame['output_limit_exceeded'] is True and frame['output_limit_chars'] == 400


@pytest.mark.asyncio
async def test_declared_preview_sends_the_labelled_ends(monkeypatch):
    wire = OpenAIWire(reply(calls=[call('c1', 'long_text')]), reply('done')).install(monkeypatch)
    await run(llm_graph({}, tools=[python_tool(output_limit='preview')]))
    [sent] = [json.loads(message['content']) for message in wire.requests[1]['messages'] if message['role'] == 'tool']
    assert sent.startswith('[Output preview:') and 'left out' in sent
    assert '"aaaa' in sent and 'zzzz' in sent and len(sent) <= 400


@pytest.mark.asyncio
async def test_a_graph_step_delivers_run_value_whole():
    spec = {'schema_version': 2, 'nodes': [
        node('in', 'user_input'),
        node('py', 'python_exec', {'code': LONG, 'safety_mode': 'in_process', 'max_output_chars': 100}),
        node('out', 'end', {'output': 'text'})],
        'edges': [edge('e1', 'in', 'message', 'py', 'value'), edge('e2', 'py', 'result', 'out', 'input')]}
    built = build(spec, message='go')
    from magic_agents import run_agent
    [event async for event in run_agent(built)]
    assert built.nodes['out'].inputs['handle_flow_input'] == 'a' * 50 + 'b' * 3000 + 'z' * 50


@pytest.mark.parametrize('data', [
    {'type': 'python_exec', 'data': {'max_output_chars': 69}},
    {'type': 'llm', 'data': {'agent_config': {'max_output_chars': 10}}},
])
def test_a_limit_too_small_for_the_limit_result_fails_validation(data):
    spec = llm_graph({}) if data['type'] == 'llm' else llm_graph({}, tools=[node('py', 'python_exec', data['data'])])
    if data['type'] == 'llm':
        spec['nodes'][2]['data'] = data['data']
    with pytest.raises(GraphValidationError) as refused:
        build(spec, message='hi')
    [error] = refused.value.errors
    assert error['code'] == 'INVALID_DATA'
    assert 'at least 70' in error['message'] and "context window" in error['message']
