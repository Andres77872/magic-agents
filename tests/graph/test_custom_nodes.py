"""Custom nodes: an ``inner`` node that runs a saved graph by reference
(``data.ref``) and whose ports are its subgraph's named inputs and outputs.

Graphs are built with build(..., graphs=resolver) and run end to end; the
tests check what reaches the subgraph and what its outputs deliver downstream.
"""
import asyncio
import copy
import json

import pytest

from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.registry import catalog, get_definition
from magic_agents.spec import (DirectoryGraphResolver, GraphValidationError, graph_interface, migrate_v1_to_v2,
                               prefetch_graphs, validate_spec)
from tests.support.openai_wire import edge, node
from tests.support.scripted_llm import ScriptedProvider


def shout_graph(graph_id='shout'):
    """Named inputs ``text`` (TEXT, required) and ``times`` (JSON, default 2) -> named output ``shouted``."""
    return {
        'schema_version': 2,
        'metadata': {'id': graph_id, 'title': 'Shout', 'description': 'Upper-case a text and add exclamation marks.'},
        'nodes': [
            node('text', 'user_input', {'input': 'text', 'port': 'TEXT', 'description': 'What to shout.'}),
            node('times', 'user_input', {'input': 'times', 'port': 'JSON', 'default': 2}),
            node('fmt', 'parser', {'text': '{{ t | upper }}{% for i in range(n) %}!{% endfor %}'}),
            node('out', 'end', {'output': 'shouted'}),
        ],
        'edges': [edge('a', 'text', 'value', 'fmt', 't'), edge('b', 'times', 'value', 'fmt', 'n'),
                  edge('c', 'fmt', 'text', 'out', 'input')],
    }


def uses(ref='shout', **data):
    """word (named input) -> inner(ref) -> end 'result'."""
    return {
        'schema_version': 2,
        'nodes': [node('word', 'user_input', {'input': 'word', 'port': 'TEXT'}),
                  node('custom', 'inner', {'ref': ref, **data}),
                  node('out', 'end', {'output': 'result'})],
        'edges': [edge('e1', 'word', 'value', 'custom', 'text'), edge('e2', 'custom', 'shouted', 'out', 'input')],
    }


class Saved:
    """A resolver over saved graphs that records its calls."""

    def __init__(self, *graphs, **by_key):
        self.graphs = {(graph['metadata']['id'], graph['metadata'].get('revision')): graph for graph in graphs}
        self.graphs.update(by_key.get('keys', {}))
        self.calls = []

    def __call__(self, ref, revision):
        self.calls.append((ref, revision))
        return copy.deepcopy(self.graphs[(ref, revision)])


def run(spec, **build_kwargs):
    async def go():
        graph = build(copy.deepcopy(spec), **build_kwargs)
        return graph, [event async for event in run_agent(graph)]
    return asyncio.run(go())


def codes(errors):
    return [error['code'] for error in errors]


# ── 1. inner by reference ────────────────────────────────────────────────

def test_a_saved_graph_runs_by_reference_and_each_reference_loads_once():
    saved = Saved(shout_graph())
    spec = uses()
    spec['nodes'].append(node('again', 'inner', {'ref': 'shout'}))
    spec['nodes'].append(node('out2', 'end', {'output': 'result2'}))
    spec['edges'] += [edge('e3', 'custom', 'shouted', 'again', 'text'), edge('e4', 'again', 'shouted', 'out2', 'input')]

    graph, events = run(spec, inputs={'word': 'hey'}, graphs=saved)

    assert saved.calls == [('shout', None)]  # two nodes, one load per build
    assert graph.nodes['out'].inputs == {'handle_flow_input': 'HEY!!'}
    assert graph.nodes['out2'].inputs == {'handle_flow_input': 'HEY!!!!'}
    assert not [event for event in events if event['type'] == 'debug' and event['content'].get('error_type')]


def test_the_revision_reaches_the_resolver():
    saved = Saved(keys={('shout', 3): shout_graph()})
    graph, _ = run(uses(revision=3), inputs={'word': 'a'}, graphs=saved)
    assert saved.calls == [('shout', 3)]
    assert graph.nodes['out'].inputs == {'handle_flow_input': 'A!!'}


def test_references_resolve_recursively():
    # 'twice' runs 'shout' by reference on its own named input.
    twice = {'schema_version': 2, 'metadata': {'id': 'twice'},
             'nodes': [node('text', 'user_input', {'input': 'text', 'port': 'TEXT'}),
                       node('inner_shout', 'inner', {'ref': 'shout'}),
                       node('out', 'end', {'output': 'shouted'})],
             'edges': [edge('a', 'text', 'value', 'inner_shout', 'text'),
                       edge('b', 'inner_shout', 'shouted', 'out', 'input')]}
    saved = Saved(twice, shout_graph())
    graph, _ = run(uses('twice'), inputs={'word': 'x'}, graphs=saved)
    assert saved.calls == [('twice', None), ('shout', None)]
    assert graph.nodes['out'].inputs == {'handle_flow_input': 'X!!'}
    assert graph_interface(uses('twice'), graphs=saved)['refs'] == [
        {'ref': 'shout', 'revision': None, 'nodes': ['custom/inner_shout']},
        {'ref': 'twice', 'revision': None, 'nodes': ['custom']}]


def test_a_reference_cycle_is_an_error_naming_the_cycle():
    a = {'schema_version': 2, 'metadata': {'id': 'a'}, 'nodes': [node('in', 'user_input'), node('to_b', 'inner', {'ref': 'b'}), node('out', 'end')],
         'edges': [edge('x', 'in', 'message', 'to_b', 'input'), edge('y', 'to_b', 'content', 'out', 'input')]}
    b = {'schema_version': 2, 'metadata': {'id': 'b'}, 'nodes': [node('in', 'user_input'), node('to_a', 'inner', {'ref': 'a'}), node('out', 'end')],
         'edges': [edge('x', 'in', 'message', 'to_a', 'input'), edge('y', 'to_a', 'content', 'out', 'input')]}
    spec = {'schema_version': 2, 'nodes': [node('in', 'user_input'), node('start', 'inner', {'ref': 'a'}), node('out', 'end')],
            'edges': [edge('x', 'in', 'message', 'start', 'input'), edge('y', 'start', 'content', 'out', 'input')]}
    saved = Saved(a, b)
    with pytest.raises(GraphValidationError) as raised:
        build(spec, message='hi', graphs=saved)
    [error] = raised.value.errors
    assert error['code'] == 'REF_CYCLE'
    assert error['cycle'] == ['a', 'b', 'a']
    assert error['path'] == ['start', 'to_b']
    assert "the references form a cycle (a > b > a)" in error['message']
    assert saved.calls == [('a', None), ('b', None)]


def test_a_graph_referencing_itself_is_a_cycle():
    me = {'schema_version': 2, 'metadata': {'id': 'me'},
          'nodes': [node('in', 'user_input'), node('self', 'inner', {'ref': 'me'}), node('out', 'end')],
          'edges': [edge('x', 'in', 'message', 'self', 'input'), edge('y', 'self', 'content', 'out', 'input')]}
    errors = validate_spec(me, graphs=Saved(me))
    assert codes(errors) == ['REF_CYCLE'] and errors[0]['cycle'] == ['me', 'me']


def test_a_reference_without_a_resolver_has_its_own_code():
    errors = validate_spec(uses(), inputs={'word': 'x'}, clients={})
    assert codes(errors) == ['REF_UNRESOLVED']
    assert errors[0]['ref'] == 'shout' and errors[0]['node_id'] == 'custom'
    assert 'build(..., graphs=resolver)' in errors[0]['message']
    with pytest.raises(GraphValidationError) as raised:
        build(uses(), inputs={'word': 'x'})
    assert raised.value.codes == ['REF_UNRESOLVED']


@pytest.mark.parametrize('resolver, code', [
    (lambda ref, revision: None, 'REF_NOT_FOUND'),
    (lambda ref, revision: {}['missing'], 'REF_NOT_FOUND'),
    (lambda ref, revision: 1 / 0, 'REF_RESOLVE_FAILED'),
    (lambda ref, revision: ['not', 'a', 'graph'], 'REF_INVALID'),
])
def test_a_reference_the_resolver_cannot_load_is_reported(resolver, code):
    assert codes(validate_spec(uses(), inputs={'word': 'x'}, graphs=resolver)) == [code]


def test_an_async_resolver_is_refused_and_prefetch_graphs_loads_for_build():
    async def load(ref, revision):
        return shout_graph()

    errors = validate_spec(uses(), graphs=load)
    assert codes(errors) == ['REF_RESOLVE_FAILED'] and 'prefetch_graphs' in errors[0]['message']

    async def go():
        resolver = await prefetch_graphs(uses(), load)
        graph = build(uses(), inputs={'word': 'ok'}, graphs=resolver)
        return graph, [event async for event in run_agent(graph)]
    graph, _ = asyncio.run(go())
    assert graph.nodes['out'].inputs == {'handle_flow_input': 'OK!!'}


def test_an_inner_node_runs_exactly_one_subgraph():
    both = uses(flow=shout_graph())
    assert codes(validate_spec(both, inputs={'word': 'x'}, graphs=Saved(shout_graph()))) == ['INVALID_DATA']
    neither = {'schema_version': 2, 'nodes': [node('in', 'user_input'), node('sub', 'inner', {}), node('out', 'end')],
               'edges': [edge('a', 'in', 'message', 'sub', 'input'), edge('b', 'sub', 'content', 'out', 'input')]}
    assert codes(validate_spec(neither)) == ['INNER_FLOW_MISSING']
    # Version 1 built an inner node without a flow (it failed when run); the bridge still does.
    v1 = {'nodes': [{'id': 'in', 'type': 'user_input'}, {'id': 'sub', 'type': 'inner', 'data': {}},
                    {'id': 'out', 'type': 'end'}],
          'edges': [{'id': 'a', 'source': 'in', 'sourceHandle': 'handle_user_message', 'target': 'sub',
                     'targetHandle': 'handle_user_message'}]}
    assert build(v1, message='hi') is not None


def test_a_saved_version_1_graph_goes_through_the_bridge():
    v1_echo = {'metadata': {'id': 'echo'}, 'nodes': [
        {'id': 'in', 'type': 'user_input'}, {'id': 'say', 'type': 'parser', 'data': {'template': 'echo {{ m }}'}},
        {'id': 'out', 'type': 'end'}],
        'edges': [{'id': 'a', 'source': 'in', 'sourceHandle': 'handle_user_message', 'target': 'say', 'targetHandle': 'm'},
                  {'id': 'b', 'source': 'say', 'sourceHandle': 'handle_parser_output', 'target': 'out',
                   'targetHandle': 'handle_flow_input'},
                  # Version 1 tolerated an edge to a missing node; so does the bridge.
                  {'id': 'c', 'source': 'say', 'sourceHandle': 'handle_parser_output', 'target': 'ghost',
                   'targetHandle': 'handle_flow_input'}]}
    spec = {'schema_version': 2, 'nodes': [node('in', 'user_input'), node('sub', 'inner', {'ref': 'echo'}),
                                           node('out', 'end', {'output': 'reply'})],
            'edges': [edge('x', 'in', 'message', 'sub', 'input'), edge('y', 'sub', 'content', 'out', 'input')]}
    graph, _ = run(spec, message='hi', graphs=Saved(keys={('echo', None): v1_echo}))
    assert graph.nodes['out'].inputs == {'handle_flow_input': 'echo hi'}
    notices = [d for d in graph.contract_report.diagnostics if d['code'] == 'GRAPH_FORMAT_V1_DEPRECATED']
    assert [notice['node_path'] for notice in notices] == [['sub']]
    # The same error in a saved version 2 graph blocks.
    v2_echo = migrate_v1_to_v2(v1_echo)
    with pytest.raises(GraphValidationError) as raised:
        build(spec, message='hi', graphs=Saved(keys={('echo', None): v2_echo}))
    assert raised.value.codes == ['EDGE_UNKNOWN_NODE']
    assert raised.value.errors[0]['message'].startswith("In inner flow 'sub' (saved graph 'echo'): ")


def test_roles_of_saved_graphs_need_bindings_and_are_in_the_interface():
    chat = {'schema_version': 2, 'metadata': {'id': 'chatty'},
            'nodes': [node('in', 'user_input'), node('model', 'client', {'ref': 'helper'}),
                      node('llm', 'llm', {}), node('out', 'end', {'output': 'reply'})],
            'edges': [edge('a', 'in', 'message', 'llm', 'message'), edge('b', 'model', 'client', 'llm', 'client'),
                      edge('c', 'llm', 'content', 'out', 'input')]}
    spec = {'schema_version': 2, 'nodes': [node('in', 'user_input'), node('sub', 'inner', {'ref': 'chatty'}),
                                           node('out', 'end', {'output': 'reply'})],
            'edges': [edge('x', 'in', 'message', 'sub', 'input'), edge('y', 'sub', 'reply', 'out', 'input')]}
    saved = Saved(chat)
    assert graph_interface(spec)['client_roles'] == []
    assert graph_interface(spec, graphs=saved)['client_roles'] == [{'role': 'helper', 'nodes': ['sub/model']}]
    assert codes(validate_spec(spec, clients={}, graphs=saved)) == ['CLIENT_ROLE_UNBOUND']

    provider = ScriptedProvider(text='bound reply')

    async def go():
        with provider.installed():
            graph = build(spec, message='hi', graphs=saved, clients={'helper': {'engine': 'openai', 'model': 'm-1',
                                                                                 'api_info': {'api_key': 'k'}}})
            return graph, [event async for event in run_agent(graph)]
    graph, _ = asyncio.run(go())
    assert [client['model'] for client in provider.clients] == ['m-1']
    assert graph.nodes['out'].inputs == {'handle_flow_input': 'bound reply'}


def test_a_directory_resolver_keys_graphs_by_metadata_id(tmp_path):
    (tmp_path / 'nested').mkdir()
    (tmp_path / 'shout.json').write_text(json.dumps(shout_graph()))
    old = shout_graph('versioned')
    old['metadata']['revision'] = 1
    new = shout_graph('versioned')
    new['metadata']['revision'] = 2
    (tmp_path / 'nested' / 'v1.json').write_text(json.dumps(old))
    (tmp_path / 'nested' / 'v2.json').write_text(json.dumps(new))
    (tmp_path / 'notes.json').write_text(json.dumps({'no': 'metadata id'}))

    resolver = DirectoryGraphResolver(tmp_path)
    assert resolver.ids == ['shout', 'versioned']
    assert resolver('shout', None) == shout_graph()
    assert resolver('versioned', 2)['metadata']['revision'] == 2
    with pytest.raises(LookupError, match='has 2 revisions'):
        resolver('versioned', None)
    assert codes(validate_spec(uses('nope'), inputs={'word': 'x'}, graphs=resolver)) == ['REF_NOT_FOUND']
    graph, _ = run(uses('versioned', revision=1), inputs={'word': 'v'}, graphs=resolver)
    assert graph.nodes['out'].inputs == {'handle_flow_input': 'V!!'}

    (tmp_path / 'copy.json').write_text(json.dumps(shout_graph()))
    with pytest.raises(ValueError, match="Graph id 'shout' is declared by"):
        DirectoryGraphResolver(tmp_path)


# ── 2. ports derived from the subgraph's interface ───────────────────────

def test_the_ports_are_the_subgraphs_named_inputs_and_outputs():
    spec = uses(flow=shout_graph())
    spec['nodes'][1]['data'].pop('ref')
    spec['edges'][1]['sourceHandle'] = 'nowhere'
    [error] = validate_spec(spec, inputs={'word': 'x'})
    assert error['code'] == 'UNKNOWN_PORT'
    # The generic chat-input ports are gone (the subgraph only has named inputs); the outputs stay.
    assert error['message'].endswith("its output ports are: stream, content, extras, reasoning_stream, shouted.")


def test_an_unwired_optional_input_keeps_its_default_and_a_wired_one_takes_the_value():
    spec = uses(flow=shout_graph())
    spec['nodes'][1]['data'].pop('ref')
    graph, _ = run(spec, inputs={'word': 'go'})
    assert graph.nodes['out'].inputs == {'handle_flow_input': 'GO!!'}

    spec['nodes'].append(node('n', 'user_input', {'input': 'n', 'port': 'JSON'}))
    spec['edges'].append(edge('e3', 'n', 'value', 'custom', 'times'))
    graph, _ = run(spec, inputs={'word': 'go', 'n': 4})
    assert graph.nodes['out'].inputs == {'handle_flow_input': 'GO!!!!'}


def test_derived_ports_are_validated_like_any_port():
    base = uses(flow=shout_graph())
    base['nodes'][1]['data'].pop('ref')

    unwired = copy.deepcopy(base)
    unwired['edges'] = [e for e in unwired['edges'] if e['id'] != 'e1']
    [error] = validate_spec(unwired, inputs={'word': 'x'})
    assert (error['code'], error['port']) == ('REQUIRED_INPUT', 'text')
    assert error['message'] == "inner node 'custom' needs its input port 'text' (TEXT) connected."

    mismatch = copy.deepcopy(base)
    mismatch['nodes'].append(node('model', 'client', {'ref': 'r'}))
    mismatch['edges'].append(edge('e3', 'model', 'client', 'custom', 'times'))
    [error] = validate_spec(mismatch, inputs={'word': 'x'})
    assert error['code'] == 'PORT_TYPE_MISMATCH'
    assert (error['source_port_type'], error['target_port_type']) == ('MODEL', 'JSON')

    twice = copy.deepcopy(base)
    twice['edges'].append(edge('e3', 'word', 'value', 'custom', 'text'))
    assert codes(validate_spec(twice, inputs={'word': 'x'})) == ['CARDINALITY']

    downstream = copy.deepcopy(base)
    downstream['nodes'].append(node('loop', 'loop'))
    downstream['edges'].append(edge('e3', 'custom', 'shouted', 'loop', 'list'))
    assert codes(validate_spec(downstream, inputs={'word': 'x'})) == []  # TEXT -> JSON is a declared coercion


def tools_child():
    """A subgraph with a TOOL input ``tools`` (default: none) passed to its llm, model role ``agent``."""
    return {'schema_version': 2, 'nodes': [
        node('ask', 'user_input', {'input': 'ask', 'port': 'TEXT'}),
        node('tools', 'user_input', {'input': 'tools', 'port': 'TOOL', 'default': []}),
        node('model', 'client', {'ref': 'agent'}), node('llm', 'llm'), node('reply', 'end', {'output': 'reply'})],
        'edges': [edge('a', 'ask', 'value', 'llm', 'message'), edge('b', 'tools', 'value', 'llm', 'tools'),
                  edge('c', 'model', 'client', 'llm', 'client'), edge('d', 'llm', 'content', 'reply', 'input')]}


def test_a_tool_input_takes_every_connected_tool_and_is_never_a_tool_argument():
    tool = node('t1', 'node_tool', {'tool': {'type': 'function', 'function': {
        'name': 'one', 'description': 'One.', 'parameters': {'type': 'object', 'properties': {}}}}})
    spec = {'schema_version': 2, 'nodes': [
        node('in', 'user_input'), tool, {**tool, 'id': 't2'}, node('sub', 'inner', {'flow': tools_child()}),
        node('out', 'end')],
        'edges': [edge('x', 'in', 'message', 'sub', 'ask'), edge('y1', 't1', 'tool', 'sub', 'tools'),
                  edge('y2', 't2', 'tool', 'sub', 'tools'), edge('z', 'sub', 'reply', 'out', 'input')]}
    assert validate_spec(spec, clients={'agent': {'engine': 'openai', 'model': 'm'}}) == []
    port = next(p for p in get_definition('inner').ports_for({'flow': tools_child()}).inputs if p.name == 'tools')
    assert (port.port, port.cardinality, port.required) == ('TOOL', 'many', False)

    as_tool = get_definition('inner').ports_for({'flow': tools_child(), 'tool_mode': True})
    assert [(p.name, p.required) for p in as_tool.inputs if p.name in ('ask', 'tools')] == [
        ('ask', False), ('tools', False)]
    from magic_agents.spec.subgraph import tool_definition
    assert list(tool_definition({}, tools_child(), set())['tool_parameters']['properties']) == ['ask']


def test_an_input_inside_a_subgraph_no_longer_needs_a_default():
    # Before, a required named input inside an inner flow was INPUT_MISSING; now it is the node's port.
    spec = uses(flow=shout_graph())
    spec['nodes'][1]['data'].pop('ref')
    assert validate_spec(spec, inputs={'word': 'x'}, clients={}) == []


def test_a_chat_input_subgraph_keeps_the_generic_ports_and_adds_its_named_ones():
    child = {'schema_version': 2, 'nodes': [
        node('in', 'user_input'), node('tone', 'user_input', {'input': 'tone', 'port': 'TEXT', 'default': 'calm'}),
        node('fmt', 'parser', {'text': '{{ tone }}: {{ m }}'}), node('out', 'end', {'output': 'said'})],
        'edges': [edge('a', 'in', 'message', 'fmt', 'm'), edge('b', 'tone', 'value', 'fmt', 'tone'),
                  edge('c', 'fmt', 'text', 'out', 'input')]}
    spec = {'schema_version': 2, 'nodes': [
        node('in', 'user_input'), node('t', 'text', {'text': 'loud'}), node('sub', 'inner', {'flow': child}),
        node('o1', 'end', {'output': 'content'}), node('o2', 'end', {'output': 'said'})],
        'edges': [edge('x', 'in', 'message', 'sub', 'input'), edge('y', 't', 'text', 'sub', 'tone'),
                  edge('z1', 'sub', 'content', 'o1', 'input'), edge('z2', 'sub', 'said', 'o2', 'input')]}
    graph, _ = run(spec, message='hello')
    assert graph.nodes['o1'].inputs == {'handle_flow_input': 'loud: hello'}
    assert graph.nodes['o2'].inputs == {'handle_flow_input': 'loud: hello'}


def test_a_named_output_called_content_replaces_the_generic_one():
    child = {'schema_version': 2, 'nodes': [
        node('in', 'user_input'), node('one', 'text', {'text': 'chosen'}), node('two', 'text', {'text': 'other'}),
        node('picked', 'end', {'output': 'content'}), node('rest', 'end')],
        'edges': [edge('a', 'in', 'message', 'one', 'input'), edge('b', 'in', 'message', 'two', 'input'),
                  edge('c', 'one', 'text', 'picked', 'input'), edge('d', 'two', 'text', 'rest', 'input')]}
    spec = {'schema_version': 2, 'nodes': [node('in', 'user_input'), node('sub', 'inner', {'flow': child}),
                                           node('out', 'end', {'output': 'reply'})],
            'edges': [edge('x', 'in', 'message', 'sub', 'input'), edge('y', 'sub', 'content', 'out', 'input')]}
    graph, _ = run(spec, message='hi')
    assert graph.nodes['out'].inputs == {'handle_flow_input': 'chosen'}  # not the generic 'chosen\nother'


def test_a_named_output_the_subflow_did_not_reach_is_null():
    child = {'schema_version': 2, 'nodes': [
        node('in', 'user_input'), node('gate', 'conditional', {'condition': "{{ 'a' }}"}),
        node('a_out', 'end', {'output': 'when_a'}), node('b_out', 'end', {'output': 'when_b'})],
        'edges': [edge('a', 'in', 'message', 'gate', 'input'), edge('b', 'gate', 'a', 'a_out', 'input'),
                  edge('c', 'gate', 'b', 'b_out', 'input')]}
    spec = {'schema_version': 2, 'nodes': [
        node('in', 'user_input'), node('sub', 'inner', {'flow': child}),
        node('pa', 'parser', {'text': '{{ x }}|{{ y }}'}), node('out', 'end', {'output': 'reply'})],
        'edges': [edge('x', 'in', 'message', 'sub', 'input'), edge('ya', 'sub', 'when_a', 'pa', 'x'),
                  edge('yb', 'sub', 'when_b', 'pa', 'y'), edge('z', 'pa', 'text', 'out', 'input')]}
    graph, _ = run(spec, message='hi')
    assert graph.nodes['sub'].outputs['handle-inner-output-when_b']['content'] is None
    assert graph.nodes['out'].inputs['handle_flow_input'].endswith('|None')


@pytest.mark.parametrize('child_nodes, code, name', [
    ([node('in', 'user_input'), node('x', 'user_input', {'input': 'input', 'port': 'TEXT', 'default': 'a'})],
     'INNER_PORT_CONFLICT', 'input'),
    ([node('in', 'user_input'), node('o', 'end', {'output': 'stream'})], 'INNER_PORT_CONFLICT', 'stream'),
    ([node('in', 'user_input'), node('o', 'end', {'output': 'My Answer'})], 'INNER_PORT_NAME', 'My Answer'),
])
def test_a_named_input_or_output_that_cannot_be_a_port_is_reported(child_nodes, code, name):
    child = {'schema_version': 2, 'nodes': child_nodes, 'edges': []}
    spec = {'schema_version': 2, 'nodes': [node('in', 'user_input'), node('sub', 'inner', {'flow': child})],
            'edges': [edge('x', 'in', 'message', 'sub', 'input')]}
    [error] = validate_spec(spec)
    assert (error['code'], error['port']) == (code, name)


def test_the_catalog_describes_the_derived_port_families():
    inner = next(entry for entry in catalog()['nodes'] if entry['type'] == 'inner')
    assert [(family['name'], family['derived_from'], family['open']) for family in inner['input_families']] == [
        ('inputs', 'flow', False)]
    assert [(family['name'], family['derived_from']) for family in inner['output_families']] == [('outputs', 'flow')]
    tool_mode = next(mode for mode in inner['modes'] if mode['name'] == 'tool')
    assert tool_mode['output_families'] == []
    assert {'ref', 'revision', 'forward_streams'} <= set(inner['config_schema']['properties'])
    assert not {'forward_content', 'forward_reasoning'} & set(inner['config_schema']['properties'])


def test_the_interface_reports_output_types_and_input_descriptions():
    interface = graph_interface(shout_graph())
    assert interface['inputs'][0] == {'name': 'text', 'port': 'TEXT', 'required': True, 'node_id': 'text',
                                      'description': 'What to shout.'}
    assert interface['outputs'] == [{'name': 'shouted', 'port': 'TEXT', 'node_id': 'out'}]
    assert interface['refs'] == [] and interface['streams'] == []
