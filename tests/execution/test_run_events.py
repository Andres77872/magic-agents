"""Run events: every event run_agent() yields is one of the declared types
(magic_agents.events), serializes in one pass, and with ``lifecycle_events``
a run is bracketed by ``run.*`` events with ``node.*`` events in between.

Graphs are built with build() and run with run_agent(); model calls go to
the scripted provider.
"""
import copy
import json
import subprocess
import sys

import jsonschema

from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.events import RUN_EVENTS, event_json, parse_event, run_events_schema
from magic_agents.util.aio import wait_for
from tests.execution.loop.test_loop_scheduling import nested_loops
from tests.support.openai_wire import edge, llm_graph, node
from tests.support.scripted_llm import ScriptedProvider


def chain():
    """in -> greet (parser) -> say (send_message) -> out."""
    return {'schema_version': 2, 'nodes': [
        node('in', 'user_input'),
        node('greet', 'parser', {'text': 'hello {{ who }}'}),
        node('say', 'send_message', {'message': 'Done'}),
        node('out', 'end', {'output': 'reply'}),
    ], 'edges': [
        edge('a', 'in', 'message', 'greet', 'who'),
        edge('b', 'greet', 'text', 'say', 'extra'),
        edge('c', 'say', 'message', 'out', 'input'),
    ]}


async def events_of(spec, **run_kwargs):
    graph = build(copy.deepcopy(spec), message='hi')

    async def drain():
        return [event async for event in run_agent(graph, **run_kwargs)]

    return await wait_for(drain(), 10)


def node_events(events, kind):
    """Node ids of one node.* kind; the void node build() adds after the end nodes left out."""
    return [event['content']['node_id'] for event in events
            if event['type'] == kind and event['content']['node_type'] != 'void']


async def test_a_run_is_bracketed_by_run_events_with_node_events_between():
    """T-50: run.started ... run.completed; each node reports its start and its timed end."""
    events = await events_of(chain(), lifecycle_events=True)

    assert events[0]['type'] == 'run.started' and events[-1]['type'] == 'run.completed'
    nodes = ['in', 'greet', 'say', 'out']
    assert sorted(node_events(events, 'node.started')) == sorted(nodes)
    assert sorted(node_events(events, 'node.completed')) == sorted(nodes)
    for event in events:
        if event['type'] == 'node.completed':
            assert event['content']['duration_ms'] >= 0
            started = next(index for index, item in enumerate(events) if item['type'] == 'node.started'
                           and item['content']['node_id'] == event['content']['node_id'])
            assert started < events.index(event)
    # The content chunk sits between the sending node's start and end.
    say = [event['type'] for event in events
           if event.get('source_node') == 'say' and event['type'] in ('node.started', 'content', 'node.completed')]
    assert say == ['node.started', 'content', 'node.completed']


async def test_every_event_is_declared_and_serializes_once_to_its_schema():
    schema = run_events_schema()
    events = await events_of(chain(), lifecycle_events=True)
    for event in events:
        assert parse_event(event).type == event['type']
        wire = json.loads(event_json(event))
        jsonschema.validate(wire, schema)
    content = next(json.loads(event_json(event)) for event in events if event['type'] == 'content')
    assert content['content']['choices'][0]['delta']['content'] == 'Done'


async def test_a_failed_node_and_its_skipped_consumers_end_in_run_failed():
    spec = chain()
    spec['nodes'][1]['data']['text'] = '{{ who.missing.deeper }}'
    events = await events_of(spec, lifecycle_events=True)

    failed = [event['content'] for event in events if event['type'] == 'node.failed']
    assert [(item['node_id'], item['error_type']) for item in failed] == [('greet', 'UndefinedError')]
    assert set(node_events(events, 'node.skipped')) == {'say', 'out'}
    assert events[-1]['type'] == 'run.failed' and events[-1]['content']['failed_nodes'] == ['greet']
    for event in events:
        parse_event(event)


async def test_nodes_of_loops_and_sub_flows_report_with_their_path():
    events = await events_of(nested_loops(), lifecycle_events=True)
    for event in events:
        parse_event(event)
    # A body node reports once per item it runs for (x1, x2, x3).
    assert node_events(events, 'node.completed').count('each') == 3
    assert events[-1]['type'] == 'run.completed'

    child = {'schema_version': 2, 'nodes': [node('cin', 'user_input'), node('up', 'parser', {'text': '{{ m | upper }}'}),
                                            node('cout', 'end', {'output': 'loud'})],
             'edges': [edge('x', 'cin', 'message', 'up', 'm'), edge('y', 'up', 'text', 'cout', 'input')]}
    spec = {'schema_version': 2, 'nodes': [node('in', 'user_input'), node('sub', 'inner', {'flow': child}),
                                           node('out', 'end', {'output': 'reply'})],
            'edges': [edge('a', 'in', 'message', 'sub', 'input'), edge('b', 'sub', 'loud', 'out', 'input')]}
    events = await events_of(spec, lifecycle_events=True)
    paths = {tuple(event['content']['node_path']) for event in events if event['type'] == 'node.completed'}
    assert {('in',), ('sub',), ('out',), ('sub', 'cin'), ('sub', 'up'), ('sub', 'cout')} <= paths


async def test_streamed_model_output_and_reasoning_are_declared_events():
    provider = ScriptedProvider(text='Hi there', stream=('Hi ', 'there'))
    with provider.installed():
        events = await events_of(llm_graph({'stream': True}), lifecycle_events=True)
    assert [event['type'] for event in events].count('content') >= 2
    for event in events:
        parse_event(event)
        json.loads(event_json(event))


async def test_without_lifecycle_events_the_stream_keeps_its_types():
    events = await events_of(chain())
    assert {event['type'] for event in events} <= {'content', 'debug'}
    for event in events:
        parse_event(event)


def test_the_schema_is_exported_as_json():
    printed = subprocess.run([sys.executable, '-m', 'magic_agents.events'], capture_output=True, text=True, check=True)
    schema = json.loads(printed.stdout)
    assert set(schema['discriminator']['mapping']) == set(RUN_EVENTS)
