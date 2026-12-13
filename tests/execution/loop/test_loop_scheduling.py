"""Loops run in the one reactive scheduler, like every other node.

A loop node waits for its list like any node; each iteration runs its body
nodes as ordinary tasks (concurrently where the graph allows). Loops nest,
sit beside other loops, run inside an inner flow and around one, and share a
graph with coordinated participants. Graphs are built with build() and run
with run_agent(); no provider is called.
"""
import asyncio
import copy

import pytest
from magic_llm import MagicLLM

from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.node_system.NodeParser import NodeParser
from magic_agents.spec import GraphValidationError
from magic_agents.util.aio import wait_for
from magic_agents.util.coordination_validation import CoordinationValidationError
from tests.coordination.test_graph import Provider
from tests.support.openai_wire import edge, node

pytestmark = pytest.mark.asyncio


def v2(nodes, edges, **extra):
    return {'schema_version': 2, 'nodes': nodes, 'edges': edges, **extra}


async def run(spec, **build_kwargs):
    graph = build(copy.deepcopy(spec), **build_kwargs)
    events = await wait_for(_drain(run_agent(graph)), 10)
    return graph, events


async def _drain(source):
    return [event async for event in source]


def failures(events):
    return [event['content'] for event in events
            if event.get('type') == 'debug' and event['content'].get('error_type')]


def iterations(events, loop_id):
    return [event['content']['iteration'] for event in events if event.get('type') == 'debug'
            and event['content'].get('event_type') == 'ITERATION_START'
            and event['content'].get('loop_node_id') == loop_id]


def nested_loops():
    """lists -> outer -> inner -> each -> inner; inner.end -> join -> outer; outer.end -> done -> out."""
    return v2([
        node('in', 'user_input'),
        node('lists', 'text', {'text': '[[1, 2], [3], []]'}),
        node('outer', 'loop'),
        node('inner', 'loop'),
        node('each', 'parser', {'text': 'x{{ v }}'}),
        node('join', 'parser', {'text': "[{{ parts | join('+') }}]"}),
        node('done', 'parser', {'text': "{{ all | join(',') }}"}),
        node('out', 'end', {'output': 'result'}),
    ], [
        edge('e0', 'in', 'message', 'lists', 'input'),
        edge('e1', 'lists', 'text', 'outer', 'list'),
        edge('e2', 'outer', 'item', 'inner', 'list'),
        edge('e3', 'inner', 'item', 'each', 'v'),
        edge('e4', 'each', 'text', 'inner', 'loop'),
        edge('e5', 'inner', 'end', 'join', 'parts'),
        edge('e6', 'join', 'text', 'outer', 'loop'),
        edge('e7', 'outer', 'end', 'done', 'all'),
        edge('e8', 'done', 'text', 'out', 'input'),
    ])


async def test_a_loop_inside_a_loop_iterates_every_item_of_both():
    graph, events = await run(nested_loops(), message='go')

    assert not failures(events)
    assert graph.nodes['out'].inputs == {'handle_flow_input': '[x1+x2],[x3],[]'}
    assert iterations(events, 'outer') == [0, 1, 2]
    # The inner loop restarts for every outer item: 2 items, then 1, then none.
    assert iterations(events, 'inner') == [0, 1, 0]


async def test_two_loops_in_one_graph_each_iterate_their_own_list():
    spec = v2([
        node('in', 'user_input'),
        node('first', 'text', {'text': '["a", "b"]'}),
        node('second', 'text', {'text': '["c", "d", "e"]'}),
        node('loop_a', 'loop'), node('loop_b', 'loop'),
        node('pa', 'parser', {'text': 'A{{ v }}'}), node('pb', 'parser', {'text': 'B{{ v }}'}),
        node('both', 'parser', {'text': "{{ a | join('') }}|{{ b | join('') }}"}),
        node('out', 'end'),
    ], [
        edge('i1', 'in', 'message', 'first', 'input'), edge('i2', 'in', 'message', 'second', 'input'),
        edge('a1', 'first', 'text', 'loop_a', 'list'), edge('a2', 'loop_a', 'item', 'pa', 'v'),
        edge('a3', 'pa', 'text', 'loop_a', 'loop'), edge('a4', 'loop_a', 'end', 'both', 'a'),
        edge('b1', 'second', 'text', 'loop_b', 'list'), edge('b2', 'loop_b', 'item', 'pb', 'v'),
        edge('b3', 'pb', 'text', 'loop_b', 'loop'), edge('b4', 'loop_b', 'end', 'both', 'b'),
        edge('o', 'both', 'text', 'out', 'input'),
    ])
    graph, events = await run(spec, message='go')

    assert not failures(events)
    assert graph.nodes['out'].inputs == {'handle_flow_input': 'AaAb|BcBdBe'}
    assert iterations(events, 'loop_a') == [0, 1]
    assert iterations(events, 'loop_b') == [0, 1, 2]


async def test_body_branches_of_one_iteration_run_concurrently(monkeypatch):
    """``left`` waits for ``right`` inside the same iteration: only a concurrent scheduler finishes."""
    original = NodeParser.process
    started = {}

    async def process(self, chat_log):
        if self.node_id in ('left', 'right'):
            index = self.inputs['v']
            started.setdefault((index, self.node_id), asyncio.Event()).set()
            other = 'right' if self.node_id == 'left' else 'left'
            await started.setdefault((index, other), asyncio.Event()).wait()
        async for item in original(self, chat_log):
            yield item

    monkeypatch.setattr(NodeParser, 'process', process)
    spec = v2([
        node('in', 'user_input'), node('items', 'text', {'text': '[1, 2]'}), node('loop', 'loop'),
        node('left', 'parser', {'text': 'L{{ v }}'}), node('right', 'parser', {'text': 'R{{ v }}'}),
        node('pair', 'parser', {'text': '{{ l }}{{ r }}'}), node('out', 'end'),
    ], [
        edge('e0', 'in', 'message', 'items', 'input'), edge('e1', 'items', 'text', 'loop', 'list'),
        edge('e2', 'loop', 'item', 'left', 'v'), edge('e3', 'loop', 'item', 'right', 'v'),
        edge('e4', 'left', 'text', 'pair', 'l'), edge('e5', 'right', 'text', 'pair', 'r'),
        edge('e6', 'pair', 'text', 'loop', 'loop'), edge('e7', 'loop', 'end', 'out', 'input'),
    ], timeout=3)
    graph, events = await run(spec, message='go')

    assert not failures(events)
    assert graph.nodes['out'].inputs == {'handle_flow_input': ['L1R1', 'L2R2']}


def upper_flow():
    """Named input ``text`` -> upper case -> named output ``loud``."""
    return v2([node('text', 'user_input', {'input': 'text', 'port': 'TEXT'}),
               node('up', 'parser', {'text': '{{ t | upper }}'}),
               node('loud', 'end', {'output': 'loud'})],
              [edge('a', 'text', 'value', 'up', 't'), edge('b', 'up', 'text', 'loud', 'input')])


async def test_an_inner_flow_runs_once_per_item_inside_a_loop_body():
    spec = v2([
        node('in', 'user_input'), node('items', 'text', {'text': '["a", "b", "c"]'}), node('loop', 'loop'),
        node('shout', 'inner', {'flow': upper_flow()}), node('out', 'end'),
    ], [
        edge('e0', 'in', 'message', 'items', 'input'), edge('e1', 'items', 'text', 'loop', 'list'),
        edge('e2', 'loop', 'item', 'shout', 'text'), edge('e3', 'shout', 'loud', 'loop', 'loop'),
        edge('e4', 'loop', 'end', 'out', 'input'),
    ])
    graph, events = await run(spec, message='go')

    assert not failures(events)
    assert graph.nodes['out'].inputs == {'handle_flow_input': ['A', 'B', 'C']}


async def test_a_loop_inside_an_inner_flow_iterates_its_list():
    child = v2([
        node('items', 'user_input', {'input': 'items', 'port': 'JSON'}), node('loop', 'loop'),
        node('each', 'parser', {'text': '<{{ v }}>'}), node('all', 'end', {'output': 'all'}),
    ], [
        edge('a', 'items', 'value', 'loop', 'list'), edge('b', 'loop', 'item', 'each', 'v'),
        edge('c', 'each', 'text', 'loop', 'loop'), edge('d', 'loop', 'end', 'all', 'input'),
    ])
    spec = v2([
        node('in', 'user_input'), node('items', 'text', {'text': '["p", "q"]'}),
        node('wrap', 'inner', {'flow': child}), node('out', 'end'),
    ], [
        edge('e0', 'in', 'message', 'items', 'input'), edge('e1', 'items', 'text', 'wrap', 'items'),
        edge('e2', 'wrap', 'all', 'out', 'input'),
    ])
    graph, events = await run(spec, message='go')

    assert not failures(events)
    assert graph.nodes['out'].inputs == {'handle_flow_input': ['<p>', '<q>']}


def coordinated(participant_in_body: bool):
    """Two coordinated participants beside a loop; optionally ``review`` runs inside the loop body."""
    spec = {'type': 'graph', 'coordination': {'enabled': True, 'allowedParticipants': ['research', 'review']},
            'nodes': [
                {'id': 'input', 'type': 'user_input'},
                *[{'id': 'client-' + name, 'type': 'client', 'data': {'engine': 'openai', 'model': name}}
                  for name in ('research', 'review')],
                *[{'id': name, 'type': 'llm', 'data': {'stream': False, 'messaging': {
                    'enabled': True, 'role': name, 'peers': ['review' if name == 'research' else 'research']}}}
                  for name in ('research', 'review')],
                {'id': 'items', 'type': 'text', 'data': {'text': '["a", "b", "c"]'}},
                {'id': 'loop', 'type': 'loop'},
                {'id': 'each', 'type': 'parser', 'data': {'text': '{{ v }}!'}},
                {'id': 'join', 'type': 'parser', 'data': {'text': "{{ r }} / {{ all | join('') }}"}},
                {'id': 'end', 'type': 'end'}],
            'edges': [
                *({'id': 'client-' + name, 'source': 'client-' + name, 'target': name,
                   'sourceHandle': 'handle-client-provider', 'targetHandle': 'handle-client-provider'}
                  for name in ('research', 'review')),
                {'id': 'ask-research', 'source': 'input', 'target': 'research',
                 'sourceHandle': 'handle_user_message', 'targetHandle': 'handle_user_message'},
                {'id': 'list-in', 'source': 'input', 'target': 'items',
                 'sourceHandle': 'handle_user_message', 'targetHandle': 'handle_flow_input'},
                {'id': 'list', 'source': 'items', 'target': 'loop', 'sourceHandle': 'handle_text_output',
                 'targetHandle': 'handle_list'},
                {'id': 'item', 'source': 'loop', 'target': 'each', 'sourceHandle': 'handle_item',
                 'targetHandle': 'v'},
                {'id': 'back', 'source': 'each', 'target': 'loop', 'sourceHandle': 'handle_parser_output',
                 'targetHandle': 'handle_loop'},
                {'id': 'all', 'source': 'loop', 'target': 'join', 'sourceHandle': 'handle_end', 'targetHandle': 'all'},
                {'id': 'answer', 'source': 'research', 'target': 'join', 'sourceHandle': 'handle_generated_content',
                 'targetHandle': 'r'},
                {'id': 'done', 'source': 'join', 'target': 'end', 'sourceHandle': 'handle_parser_output',
                 'targetHandle': 'handle_flow_input'}]}
    review_message = {'id': 'ask-review', 'source': 'loop' if participant_in_body else 'input', 'target': 'review',
                      'sourceHandle': 'handle_item' if participant_in_body else 'handle_user_message',
                      'targetHandle': 'handle_user_message'}
    spec['edges'].append(review_message)
    return spec


async def test_a_loop_runs_beside_coordinated_participants(monkeypatch):
    async def answer(provider, chat):
        return {'content': 'answer from ' + provider.name}

    def client(**kwargs):
        result = object.__new__(MagicLLM)
        result.llm, result._task_executor = Provider(answer), None
        result.llm.name = kwargs['model']
        return result

    import importlib
    monkeypatch.setattr(importlib.import_module('magic_agents.node_system.NodeClientLLM'), 'MagicLLM', client)
    graph = build(coordinated(participant_in_body=False), message='Hello')
    events = await wait_for(_drain(run_agent(graph)), 10)

    assert not failures(events)
    assert graph.nodes['end'].inputs == {'handle_flow_input': 'answer from research / a!b!c!'}
    assert iterations(events, 'loop') == [0, 1, 2]


async def test_a_participant_inside_a_loop_body_is_refused_at_build():
    with pytest.raises(CoordinationValidationError) as refused:
        build(coordinated(participant_in_body=True), message='Hello')
    assert refused.value.code == 'unsupported_coordination_topology'
    assert 'loop' in str(refused.value)


@pytest.mark.parametrize('inside', [True, False])
async def test_coordination_checks_before_and_after_lowering_agree(inside):
    from magic_agents.spec import migrate_v1_to_v2
    from magic_agents.util.coordination_validation import validate_coordination_definition

    internal = coordinated(participant_in_body=inside)
    authored = migrate_v1_to_v2(copy.deepcopy(internal))
    for scope in (internal, authored):
        diagnostics = validate_coordination_definition(scope, invocation=True)
        if inside:
            issue, = diagnostics
            assert (issue.code, issue.node_path, issue.loop_id) == (
                'unsupported_coordination_topology', ('review',), 'loop')
        else:
            assert not diagnostics


async def test_nested_coordination_honors_hook_dependencies_and_custom_handles():
    from magic_agents.util.coordination_validation import validate_coordination_definition

    child = coordinated(participant_in_body=False)
    loop = next(n for n in child['nodes'] if n['id'] == 'loop')
    loop['data'] = {'handles': {'output_item': 'custom'}}
    child['nodes'].append(node('observe', 'hook'))
    item = next(e for e in child['edges'] if e['id'] == 'item')
    item.update(sourceHandle='custom', hooks={'hook_node_id': 'observe'})
    next(e for e in child['edges'] if e['id'] == 'ask-review').update(source='observe')
    parent = {'nodes': [node('child', 'inner', {'magic_flow': child})], 'edges': []}
    issue, = validate_coordination_definition(parent, invocation=True)
    assert (issue.node_path, issue.loop_id) == (('child', 'review'), 'loop')
    item['hooks']['enabled'] = False
    assert not validate_coordination_definition(parent, invocation=True)


async def test_overlap_through_an_edge_observer_matches_the_scheduler():
    from magic_agents.spec import validate_spec

    spec = v2([
        node('in', 'user_input'), node('a', 'loop'), node('b', 'loop'),
        node('x', 'parser', {'text': '{{ v }}'}), node('observer', 'hook'),
        node('y', 'parser', {'text': '{{ v }}{{ observed }}'}), node('out', 'end'),
    ], [
        edge('a0', 'in', 'message', 'a', 'list'), edge('b0', 'in', 'message', 'b', 'list'),
        edge('a1', 'a', 'item', 'x', 'v'), edge('b1', 'b', 'item', 'y', 'v'),
        edge('a2', 'x', 'text', 'a', 'loop'), edge('b2', 'y', 'text', 'b', 'loop'),
        edge('watch', 'observer', 'user', 'y', 'observed'), edge('result', 'b', 'end', 'out', 'input'),
    ])
    attachment = spec['edges'][2]['hooks'] = {'hook_node_id': 'observer'}
    # With feedback from y, the observer path reaches b itself (nesting).
    assert not validate_spec(spec)
    # Without it, the two independent loops share only y.
    spec['edges'] = [wire for wire in spec['edges'] if wire['id'] != 'b2']
    errors = validate_spec(spec)
    assert [e['node_ids'] for e in errors if e['code'] == 'LOOP_BODY_OVERLAP'] == [['a', 'b']]
    attachment['enabled'] = False
    assert not validate_spec(spec)


async def test_loop_bodies_that_overlap_without_nesting_fail_at_build():
    """``b`` iterates inside ``a``'s body but feeds ``a``'s feedback from its own body."""
    spec = v2([
        node('in', 'user_input'), node('items', 'text', {'text': '[[1]]'}),
        node('a', 'loop'), node('b', 'loop'), node('x', 'parser', {'text': '{{ v }}'}),
        node('out', 'end'),
    ], [
        edge('e0', 'in', 'message', 'items', 'input'), edge('e1', 'items', 'text', 'a', 'list'),
        edge('e2', 'a', 'item', 'b', 'list'), edge('e3', 'b', 'item', 'x', 'v'),
        edge('e4', 'x', 'text', 'a', 'loop'), edge('e5', 'a', 'end', 'out', 'input'),
    ])
    with pytest.raises(GraphValidationError) as refused:
        build(spec, message='go')
    assert [error['code'] for error in refused.value.errors] == ['LOOP_BODY_OVERLAP']


async def test_a_loop_whose_list_is_not_a_list_fails_with_its_code():
    spec = v2([
        node('in', 'user_input'), node('items', 'text', {'text': '{"not": "a list"}'}), node('loop', 'loop'),
        node('each', 'parser', {'text': '{{ v }}'}), node('out', 'end'),
    ], [
        edge('e0', 'in', 'message', 'items', 'input'), edge('e1', 'items', 'text', 'loop', 'list'),
        edge('e2', 'loop', 'item', 'each', 'v'), edge('e3', 'each', 'text', 'loop', 'loop'),
        edge('e4', 'loop', 'end', 'out', 'input'),
    ])
    graph, events = await run(spec, message='go')

    assert [(failure['node_id'], failure['error_code']) for failure in failures(events)] == [
        ('loop', 'LOOP_INPUT_NOT_A_LIST')]
    assert not iterations(events, 'loop')
    assert 'handle_flow_input' not in graph.nodes['out'].inputs
