"""An input takes one value unless its port collects (cardinality ``many``).

Several edges may converge on a one-value input only when at most one of them
can deliver in a run: they come from different routes of one conditional, or
from a node's outputs and its ``error`` output (policy ``on_error: "route"``).
Any other second edge is ``CARDINALITY``. A named ``end`` delivers one value
too; an unnamed ``end`` joins any number of edges.
"""
import pytest

from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.registry import catalog
from magic_agents.spec import GraphValidationError, validate_spec

pytestmark = pytest.mark.asyncio


def node(node_id, node_type, data=None):
    return {'id': node_id, 'type': node_type, **({'data': data} if data is not None else {})}


def edge(edge_id, source, source_port, target, target_port):
    return {'id': edge_id, 'source': source, 'sourceHandle': source_port, 'target': target, 'targetHandle': target_port}


def graph(nodes, edges):
    return {'schema_version': 2, 'nodes': nodes, 'edges': edges}


def gate(node_id='gate', condition="{{ 'a' if value == 'x' else 'b' }}", routes=('a', 'b')):
    return node(node_id, 'conditional', {'condition': condition, 'output_handles': list(routes)})


def routed_variable():
    """The message picks route a or b of a conditional; each route's text feeds parser variable ``v``."""
    return graph(
        [node('in', 'user_input'), gate(), node('ta', 'text', {'text': 'from a'}), node('tb', 'text', {'text': 'from b'}),
         node('p', 'parser', {'text': '[{{ v }}]'}), node('out', 'end', {'output': 'reply'})],
        [edge('e-in', 'in', 'message', 'gate', 'input'), edge('e-a', 'gate', 'a', 'ta', 'input'),
         edge('e-b', 'gate', 'b', 'tb', 'input'), edge('v-a', 'ta', 'text', 'p', 'v'), edge('v-b', 'tb', 'text', 'p', 'v'),
         edge('e-out', 'p', 'text', 'out', 'input')])


def codes(errors):
    return [error['code'] for error in errors]


async def reply(spec, message, **kwargs):
    built = build(spec, message=message, **kwargs)
    # A valid graph builds without diagnostics: converging routes are not a fan-in warning.
    assert not built._validation_errors
    assert [item for item in built.contract_report.diagnostics if item.get('severity') != 'info'] == []
    events = [event async for event in run_agent(built)]
    failures = [event['content'] for event in events if event['type'] == 'debug'
                and isinstance(event['content'], dict) and event['content'].get('error_type')]
    assert failures == []
    return built.nodes['out'].inputs.get('handle_flow_input')


@pytest.mark.parametrize('message,expected', [('x', '[from a]'), ('y', '[from b]')])
async def test_two_routes_of_a_conditional_may_feed_one_template_variable(message, expected):
    assert validate_spec(routed_variable()) == []
    assert await reply(routed_variable(), message) == expected


async def test_two_edges_that_can_both_deliver_into_a_template_variable_are_refused():
    spec = routed_variable()
    spec['edges'][0:3] = [edge('e-a', 'in', 'message', 'ta', 'input'), edge('e-b', 'in', 'message', 'tb', 'input')]
    spec['nodes'] = [item for item in spec['nodes'] if item['id'] != 'gate']
    with pytest.raises(GraphValidationError) as raised:
        build(spec, message='x')
    [error] = raised.value.errors
    assert (error['code'], error['node_id'], error['port'], error['edge_ids']) == ('CARDINALITY', 'p', 'v', ['v-a', 'v-b'])
    assert error['message'] == (
        "Input port 'v' of parser node 'p' takes one value, but 2 edges connect to it (v-a, v-b) and v-a and v-b "
        "can both deliver in one run; several edges into a one-value input must come from different routes of "
        "one conditional (or from a node's outputs and its error output).")


@pytest.mark.parametrize('message', ['x', 'y'])
async def test_two_routes_may_feed_a_port_that_takes_one_edge(message):
    spec = routed_variable()
    # A text node's ``input`` takes one edge; both routes converge on it and it runs once.
    spec['nodes'][4] = node('p', 'text', {'text': 'joined'})
    spec['edges'][3:5] = [edge('v-a', 'ta', 'text', 'p', 'input'), edge('v-b', 'tb', 'text', 'p', 'input')]
    assert validate_spec(spec) == []
    assert await reply(spec, message) == 'joined'


async def test_nested_routes_are_exclusive_with_the_outer_route():
    spec = routed_variable()
    # Route b goes through a second conditional with routes c and d; a, c and d all feed ``v``.
    spec['nodes'] += [gate('inner', "{{ 'c' if value == 'y' else 'd' }}", ('c', 'd')),
                      node('tc', 'text', {'text': 'from c'}), node('td', 'text', {'text': 'from d'})]
    spec['edges'] = [item for item in spec['edges'] if item['id'] not in ('e-b', 'v-b')] + [
        edge('e-b', 'gate', 'b', 'inner', 'input'), edge('e-c', 'inner', 'c', 'tc', 'input'),
        edge('e-d', 'inner', 'd', 'td', 'input'), edge('v-c', 'tc', 'text', 'p', 'v'), edge('v-d', 'td', 'text', 'p', 'v')]
    spec['nodes'] = [item for item in spec['nodes'] if item['id'] != 'tb']
    assert validate_spec(spec) == []
    assert await reply(spec, 'x') == '[from a]'
    assert await reply(spec, 'y') == '[from c]'
    assert await reply(spec, 'z') == '[from d]'


async def test_a_branch_joined_with_an_unrouted_edge_is_not_exclusive():
    spec = routed_variable()
    # tb is a template that also takes the message directly: it runs whatever the route, so it can
    # deliver next to ta.
    spec['nodes'][3] = node('tb', 'parser', {'text': 'from b {{ route }} {{ message }}'})
    spec['edges'][2] = edge('e-b', 'gate', 'b', 'tb', 'route')
    spec['edges'].append(edge('also', 'in', 'message', 'tb', 'message'))
    [error] = validate_spec(spec)
    assert (error['code'], error['node_id'], error['port']) == ('CARDINALITY', 'p', 'v')


async def test_a_node_s_output_and_its_error_output_may_feed_one_input():
    spec = graph(
        # The URL template uses a filter that does not exist: the request cannot be built (no network).
        [node('in', 'user_input'), node('bad', 'fetch', {'url': 'http://127.0.0.1:9/{{ handle_fetch_input | nope }}',
                                                         'policy': {'on_error': 'route'}}),
         node('ok', 'parser', {'text': 'ok {{ result }}'}), node('err', 'parser', {'text': 'failed: {{ e.code }}'}),
         node('p', 'parser', {'text': '{{ v }}'}), node('out', 'end', {'output': 'reply'})],
        [edge('e-in', 'in', 'message', 'bad', 'input'), edge('e-ok', 'bad', 'response', 'ok', 'result'),
         edge('e-err', 'bad', 'error', 'err', 'e'), edge('v-ok', 'ok', 'text', 'p', 'v'),
         edge('v-err', 'err', 'text', 'p', 'v'), edge('e-out', 'p', 'text', 'out', 'input')])
    assert validate_spec(spec) == []
    assert (await reply(spec, 'go')).startswith('failed: ')


async def test_a_named_output_takes_one_value_and_an_unnamed_end_joins():
    spec = graph(
        [node('in', 'user_input'), node('ta', 'text', {'text': 'a'}), node('tb', 'text', {'text': 'b'}),
         node('out', 'end', {'output': 'reply'})],
        [edge('e-a', 'in', 'message', 'ta', 'input'), edge('e-b', 'in', 'message', 'tb', 'input'),
         edge('o-a', 'ta', 'text', 'out', 'input'), edge('o-b', 'tb', 'text', 'out', 'input')])
    [error] = validate_spec(spec)
    assert (error['code'], error['node_id'], error['edge_ids']) == ('CARDINALITY', 'out', ['o-a', 'o-b'])
    assert error['message'].startswith("End node 'out' delivers the named output 'reply', which takes one value")
    spec['nodes'][-1] = node('out', 'end')
    assert validate_spec(spec) == []
    assert await reply(spec, 'go') in ('a', 'b')


@pytest.mark.parametrize('target,port', [('chat', 'message'), ('chat', 'system'), ('gate', 'input'),
                                         ('llm', 'temperature')])
async def test_ports_that_used_to_keep_only_the_last_value_take_one(target, port):
    spec = graph(
        [node('in', 'user_input'), node('t1', 'text', {'text': '0.1'}), node('t2', 'text', {'text': '0.2'}),
         node('chat', 'chat'), gate(), node('model', 'client', {'engine': 'openai', 'model': 'm'}),
         node('llm', 'llm'), node('ta', 'text', {'text': 'a'}), node('tb', 'text', {'text': 'b'})],
        [edge('e1', 'in', 'message', 't1', 'input'), edge('e2', 'in', 'message', 't2', 'input'),
         edge('x1', 't1', 'text', target, port), edge('x2', 't2', 'text', target, port),
         edge('c', 'model', 'client', 'llm', 'client'), edge('m', 'chat', 'chat', 'llm', 'chat'),
         edge('ra', 'gate', 'a', 'ta', 'input'), edge('rb', 'gate', 'b', 'tb', 'input')])
    if target != 'gate':
        spec['edges'].append(edge('g', 'in', 'message', 'gate', 'input'))
    found = [error for error in validate_spec(spec) if error['code'] == 'CARDINALITY']
    assert [(error['node_id'], error['port']) for error in found] == [(target, port)]


async def test_every_input_port_declares_whether_it_takes_one_value_or_collects():
    for entry in catalog()['nodes']:
        ports = list(entry['inputs']) + [port for mode in entry.get('modes', []) for port in mode.get('inputs') or []]
        for port in ports:
            assert port['cardinality'] in ('one', 'many'), (entry['type'], port['name'])
