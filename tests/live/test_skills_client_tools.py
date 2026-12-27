"""MA-6: OpenAI Responses, the time MCP server and a caller-run version lookup.

Based on Studio's mcp-tools and embedded-skills graphs and the public handoff
in library/examples/handoff_continuation.json. Requires mcp-server-time in
uvx's local cache. The caller reads the version of the running client.
"""
import json
import shutil

import pytest

import magic_agents
from magic_agents.agt_flow import build, run_agent
from tests.live import LIVE
from tests.support import debug_errors

pytestmark = LIVE

REQUEST = (
    "Write a one-line release note with the installed version and current Tokyo time. "
    "First call skills_load for release-notes and time_get_current_time for Asia/Tokyo. "
    "After both results, call get_client_version. Use each tool just once. "
    "Once the version is available, answer directly with the exact version and time."
)


def graph(stream, with_chat, max_iterations):
    def edge(source, output, target, port):
        return {'id': f'{source}.{output}-{target}.{port}', 'source': source, 'sourceHandle': output,
                'target': target, 'targetHandle': port}

    nodes = [
        {'id': 'input', 'type': 'user_input'},
        {'id': 'client', 'type': 'client', 'data': {
            'engine': 'openai', 'model': 'gpt-4o-mini', 'endpoint': 'responses',
            'api_info': {'api_key': '{{env.OPENAI_API_KEY}}', 'retries': 1}}},
        {'id': 'time', 'type': 'mcp', 'data': {'servers': [{
            'transport': 'stdio', 'command': 'uvx', 'args': ['--offline', 'mcp-server-time'],
            'prefix': 'time', 'tool_allowlist': ['get_current_time']}]}},
        {'id': 'skills', 'type': 'skills', 'data': {'schema_version': 1, 'skills': [{
            'id': 'release-notes', 'name': 'Release notes', 'description': 'Write release summaries.',
            'prompt': 'Use only supplied changes. Do not invent fixes or test results.',
            'props': {'audience': 'customers'}}]}},
        {'id': 'version', 'type': 'node_tool', 'data': {'tool': {'type': 'function', 'function': {
            'name': 'get_client_version', 'description': 'Read the installed Magic Agents client version.',
            'parameters': {'type': 'object', 'properties': {}, 'additionalProperties': False}}}}},
        {'id': 'llm', 'type': 'llm', 'data': {'stream': stream, 'max_tokens': 128,
                                             'agent_config': {'max_iterations': max_iterations}}},
        {'id': 'end', 'type': 'end'},
    ]
    edges = [
        edge('client', 'client', 'llm', 'client'), edge('time', 'tool', 'llm', 'tools'),
        edge('version', 'tool', 'llm', 'tools'), edge('skills', 'skills', 'llm', 'skills'),
        edge('llm', 'content', 'end', 'input'),
    ]
    if with_chat:
        nodes.append({'id': 'chat', 'type': 'chat'})
        edges.extend([edge('input', 'message', 'chat', 'message'), edge('chat', 'chat', 'llm', 'chat')])
    else:
        edges.extend([edge('input', 'message', 'llm', 'message'), edge('input', 'history', 'llm', 'chat')])
    return {'schema_version': 2, 'nodes': nodes, 'edges': edges}


@pytest.mark.parametrize('stream,with_chat', [(False, False), (True, True)])
async def test_continue_after_skill_mcp_and_client_call(api_keys, stream, with_chat):
    if not shutil.which('uvx'):
        pytest.skip('MA-6 needs uvx and mcp-server-time')

    first = build(graph(stream, with_chat, 3), message=REQUEST)
    events = [event async for event in run_agent(first)]
    assert not debug_errors(events)
    results = [event['content']['data'] for event in events if event['type'] == 'debug'
               and event['content'].get('event_type') == 'TOOL_RESULT']
    private, = [result for result in results if result.get('source') == 'builtin_skills']
    assert json.loads(private['content'])['loaded_ids'] == ['release-notes']
    clock, = [result for result in results if not result.get('ephemeral')]
    assert clock['status'] == 'success'

    pending = first.nodes['llm'].outputs['handle-tool-calls']['content']
    assert private['tool_call_id'] not in json.dumps(pending)
    public = pending['messages']
    assert {tool['function']['name'] for item in public for tool in item.get('tool_calls', [])} == {
        'time_get_current_time', 'get_client_version'}
    assert [item['tool_call_id'] for item in public if item['role'] == 'tool'] == [clock['tool_call_id']]
    call, = pending['tool_calls']
    assert call['function']['name'] == 'get_client_version'
    assert json.loads(call['function']['arguments']) == {}
    history = [{'role': 'user', 'content': REQUEST}, *public,
               {'role': 'tool', 'tool_call_id': call['id'], 'content': magic_agents.__version__}]
    resumed = build(graph(stream, with_chat, 1), message=None, history_messages=history)
    events = [event async for event in run_agent(resumed)]
    assert not debug_errors(events)
    assert not resumed.nodes['llm'].outputs['handle-tool-calls']['content']['tool_calls']
    assert magic_agents.__version__ in resumed.nodes['llm'].outputs['handle_generated_content']['content']
