"""What a run shows its caller: a custom node's internal streams stay inside
unless the author wires them out.

- every llm and send_message node of the run's own graph streams to the caller;
- an ``inner`` node forwards its sub-flow's content (reasoning) events only
  when its ``stream`` (``reasoning_stream``) output is wired, or with
  ``forward_streams: true`` (what version 1 always did; the migrator sets it);
- an edge from a stream output receives the whole text when the node completes;
- the usage of a hidden sub-flow call is still reported (``TOOL_USAGE``).
"""
from __future__ import annotations

import pytest

from magic_agents.agt_flow import build
from magic_agents.spec import graph_interface, migrate_v1_to_v2
from tests.support.openai_wire import (OpenAIWire, chunks, deltas, edge, failures, llm_graph, node, of_type, out,
                                       reply, run)

pytestmark = pytest.mark.asyncio


def parent(child, *extra_edges, **inner_data):
    """in -> inner(child) -> end 'reply' (from content), plus ``extra_edges``."""
    nodes = [node('in', 'user_input'), node('sub', 'inner', {'flow': child, **inner_data}),
             node('out', 'end', {'output': 'reply'})]
    edges = [edge('e1', 'in', 'message', 'sub', 'input'), edge('e2', 'sub', 'content', 'out', 'input')]
    for edge_id, port, end_name in extra_edges:
        nodes.append(node(f'end-{end_name}', 'end', {'output': end_name}))
        edges.append(edge(edge_id, 'sub', port, f'end-{end_name}', 'input'))
    return {'schema_version': 2, 'nodes': nodes, 'edges': edges}


def paths(events, kind):
    return [event['source_node_path'] for event in of_type(events, kind)]


def usage_events(events):
    return [event['content']['data'] for event in of_type(events, 'debug')
            if event['content'].get('event_type') == 'TOOL_USAGE']


async def test_an_unwired_stream_stays_inside_and_its_usage_is_still_reported(monkeypatch):
    OpenAIWire(reply('Lima', reasoning='Hmm.')).install(monkeypatch)
    built, events = await run(parent(llm_graph({})))
    assert failures(events) == []
    assert of_type(events, 'content') == [] and of_type(events, 'reasoning') == []
    assert out(built, 'handle_execution_content', 'sub') == 'Lima'  # the node's content output is unchanged
    [usage] = usage_events(events)
    assert usage['source_node_path'] == ['sub', 'llm']
    assert usage['data']['usage']['total_tokens'] == 5


async def test_a_wired_stream_reaches_the_run_and_its_edge_gets_the_whole_text(monkeypatch):
    OpenAIWire(chunks({'reasoning_content': 'Hmm.'}, {'content': 'Li'}, {'content': 'ma'})).install(monkeypatch)
    built, events = await run(parent(llm_graph({'stream': True}), ('e3', 'stream', 'answer')))
    assert failures(events) == []
    assert [delta.content for delta in deltas(events, 'content')] == ['Li', 'ma']
    assert set(map(tuple, paths(events, 'content'))) == {('sub', 'llm')}
    assert of_type(events, 'reasoning') == []  # reasoning_stream is not wired
    assert built.nodes['end-answer'].inputs == {'handle_flow_input': 'Lima'}


async def test_forward_streams_forwards_both_without_wiring(monkeypatch):
    OpenAIWire(chunks({'reasoning_content': 'Hmm.'}, {'content': 'Lima'})).install(monkeypatch)
    spec = parent(llm_graph({'stream': True}), forward_streams=True)
    _, events = await run(spec)
    assert paths(events, 'content') == [['sub', 'llm']]
    assert paths(events, 'reasoning') == [['sub', 'llm']]
    assert graph_interface(spec)['streams'] == [
        {'node': 'sub/llm', 'type': 'llm', 'port': 'stream', 'event': 'content'},
        {'node': 'sub/llm', 'type': 'llm', 'port': 'reasoning_stream', 'event': 'reasoning'}]


async def test_the_interface_lists_only_the_streams_that_reach_the_caller():
    child = llm_graph({})
    child['nodes'].append(node('note', 'send_message', {'message': 'working'}))
    assert graph_interface(parent(child))['streams'] == []
    assert graph_interface(parent(child, ('e3', 'reasoning_stream', 'thoughts')))['streams'] == [
        {'node': 'sub/llm', 'type': 'llm', 'port': 'reasoning_stream', 'event': 'reasoning'}]
    tool = node('t', 'inner', {'flow': child, 'tool_mode': True, 'forward_streams': True})
    assert graph_interface(llm_graph({}, tools=[tool]))['streams'] == [
        {'node': 'llm', 'type': 'llm', 'port': 'stream', 'event': 'content'},
        {'node': 'llm', 'type': 'llm', 'port': 'reasoning_stream', 'event': 'reasoning'}]


async def test_a_send_message_inside_a_custom_node_is_hidden_unless_forwarded():
    child = {'schema_version': 2, 'nodes': [
        node('in', 'user_input'), node('note', 'send_message', {'message': 'working on it'}), node('done', 'end')],
        'edges': [edge('a', 'in', 'message', 'note', 'extra'), edge('b', 'note', 'message', 'done', 'input')]}
    _, hidden = await run(parent(child))
    assert of_type(hidden, 'content') == []
    _, shown = await run(parent(child, ('e3', 'stream', 'notes')))
    assert [delta.content for delta in deltas(shown, 'content')] == ['working on it']


async def test_a_version_1_inner_flow_still_forwards_its_stream(monkeypatch):
    OpenAIWire(reply('Lima'), reply('Lima')).install(monkeypatch)
    v1_child = {'nodes': [
        {'id': 'in', 'type': 'user_input'},
        {'id': 'model', 'type': 'client', 'data': {'engine': 'openai', 'model': 'fake', 'api_info': {'api_key': 'k'}}},
        {'id': 'llm', 'type': 'llm', 'data': {}}, {'id': 'out', 'type': 'end'}],
        'edges': [{'id': 'a', 'source': 'in', 'sourceHandle': 'handle_user_message', 'target': 'llm',
                   'targetHandle': 'handle_user_message'},
                  {'id': 'b', 'source': 'model', 'sourceHandle': 'handle-client-provider', 'target': 'llm',
                   'targetHandle': 'handle-client-provider'},
                  {'id': 'c', 'source': 'llm', 'sourceHandle': 'handle_generated_content', 'target': 'out',
                   'targetHandle': 'handle_flow_input'}]}
    v1 = {'nodes': [{'id': 'in', 'type': 'user_input'}, {'id': 'sub', 'type': 'inner', 'data': {'magic_flow': v1_child}},
                    {'id': 'out', 'type': 'end'}],
          'edges': [{'id': 'e1', 'source': 'in', 'sourceHandle': 'handle_user_message', 'target': 'sub',
                     'targetHandle': 'handle_user_message'},
                    {'id': 'e2', 'source': 'sub', 'sourceHandle': 'handle_execution_content', 'target': 'out',
                     'targetHandle': 'handle_flow_input'}]}
    for spec in (v1, migrate_v1_to_v2(v1)):
        _, events = await run(spec)
        assert paths(events, 'content') == [['sub', 'llm']]


async def test_a_wired_llm_stream_delivers_the_whole_text_instead_of_never_arriving(monkeypatch):
    # Before, an edge from a stream output never delivered: its target waited for the graph timeout.
    OpenAIWire(chunks({'content': 'Li'}, {'content': 'ma'})).install(monkeypatch)
    spec = llm_graph({'stream': True}, outputs=('stream',))
    spec['timeout'] = 5
    built, events = await run(spec)
    assert failures(events) == []
    assert built.nodes['out-stream'].inputs == {'handle_flow_input': 'Lima'}
    assert [delta.content for delta in deltas(events, 'content')] == ['Li', 'ma']


async def test_build_decides_forwarding_and_a_node_cannot_set_it():
    built = build(parent(llm_graph({}), ('e3', 'stream', 'answer')), message='hi')
    assert (built.nodes['sub'].forward_content, built.nodes['sub'].forward_reasoning) == (True, False)
    from magic_agents.spec import validate_spec
    spec = parent(llm_graph({}), forward_content=True)
    assert [error['code'] for error in validate_spec(spec)] == ['UNKNOWN_DATA_FIELD']
