"""Graph JSON version 2: build() validates the spec and blocks on any error.

One test per rule; each asserts that the error names its offender (node, edge,
port, and both port types for a mismatch).
"""
import copy

import pytest

from magic_agents.agt_flow import build
from magic_agents.spec import GraphValidationError, validate_spec


def node(node_id, node_type, data=None, **extra):
    result = {'id': node_id, 'type': node_type}
    if data is not None:
        result['data'] = data
    result.update(extra)
    return result


def edge(edge_id, source, source_port, target, target_port, **extra):
    return {'id': edge_id, 'source': source, 'sourceHandle': source_port,
            'target': target, 'targetHandle': target_port, **extra}


def graph(nodes, edges, **top):
    return {'schema_version': 2, 'nodes': nodes, 'edges': edges, **top}


def echo_graph():
    """user_input -> text -> end: a valid version 2 graph."""
    return graph(
        [node('in', 'user_input'), node('say', 'text', {'text': 'hello'}), node('out', 'end', {'output': 'reply'})],
        [edge('e1', 'in', 'message', 'say', 'input'), edge('e2', 'say', 'text', 'out', 'input')],
    )


def build_errors(spec, **kwargs):
    with pytest.raises(GraphValidationError) as raised:
        build(spec, message='hi', **kwargs)
    return raised.value.errors


def only(errors, code):
    found = [error for error in errors if error['code'] == code]
    assert len(found) == 1, errors
    return found[0]


@pytest.mark.parametrize('hooks', [
    {'hook_node_id': 'notify', 'hook_type': 'on_edge_traversed'},
    {'hook_node_id': 'notify', 'unknown': 'private-value'},
    'private-value',
])
def test_invalid_edge_hook_settings_are_refused_before_dispatch(hooks):
    spec = echo_graph()
    spec['edges'][0]['hooks'] = hooks
    error = only(build_errors(spec), 'EDGE_INVALID')
    assert error['edge_id'] == 'e1' and error['field'] == 'hooks'
    assert 'private-value' not in error['message']


def test_a_valid_graph_builds_without_errors():
    built = build(echo_graph(), message='hi')
    assert set(built.nodes) >= {'in', 'say', 'out'}
    assert built.get_contract_errors() == []


def test_schema_version_must_be_2():
    spec = echo_graph()
    spec['schema_version'] = 3
    error = only(build_errors(spec), 'SCHEMA_VERSION')
    assert error['message'] == 'The graph must declare schema_version 2, got 3.'


def test_unknown_graph_field_is_named():
    spec = echo_graph()
    spec['contract_config'] = {'mode': 'off'}
    error = only(build_errors(spec), 'UNKNOWN_GRAPH_FIELD')
    assert error['field'] == 'contract_config'
    assert "Unknown graph field 'contract_config'; strict validation is the only mode." == error['message']


def test_unknown_node_and_edge_fields_are_named():
    spec = echo_graph()
    spec['nodes'][1]['position'] = {'x': 0, 'y': 0}
    spec['edges'][0]['_comment'] = 'note'
    errors = build_errors(spec)
    node_error = only(errors, 'UNKNOWN_NODE_FIELD')
    assert (node_error['node_id'], node_error['field']) == ('say', 'position')
    edge_error = only(errors, 'UNKNOWN_EDGE_FIELD')
    assert (edge_error['edge_id'], edge_error['field']) == ('e1', '_comment')


def test_duplicate_node_ids_are_named():
    spec = echo_graph()
    spec['nodes'].append(node('say', 'text', {'text': 'again'}))
    error = only(build_errors(spec), 'DUPLICATE_NODE_ID')
    assert error['message'] == "Node id 'say' is used by 2 nodes."


def test_unknown_node_type_is_named():
    spec = echo_graph()
    spec['nodes'].append(node('odd', 'teleporter'))
    error = only(build_errors(spec), 'UNKNOWN_NODE_TYPE')
    assert (error['node_id'], error['node_type']) == ('odd', 'teleporter')
    assert "Node 'odd' has unknown type 'teleporter'; known types:" in error['message']


@pytest.mark.parametrize('field, hint', [
    ('content', "its fields are: policy, text"),
    ('handles', 'version 2 ports have one name each'),
    ('customName', "editor state belongs in the node's 'ui'"),
    ('colour', 'its fields are: policy, text'),
])
def test_unknown_data_field_is_named_with_a_hint(field, hint):
    spec = echo_graph()
    spec['nodes'][1]['data'][field] = 'x'
    error = only(build_errors(spec), 'UNKNOWN_DATA_FIELD')
    assert (error['node_id'], error['field']) == ('say', field)
    assert f"Node 'say' (text) has unknown data field '{field}'; {hint}" in error['message']


def test_invalid_data_names_the_node_and_field():
    spec = echo_graph()
    spec['nodes'][1]['data']['text'] = ['not', 'text']
    error = only(build_errors(spec), 'INVALID_DATA')
    assert error['node_id'] == 'say'
    assert error['message'].startswith("Node 'say' (text) has invalid data: text:")


def test_invalid_data_never_echoes_client_credentials():
    spec = echo_graph()
    spec['nodes'].append(node('model', 'client', {'engine': 'openai', 'model': 'm', 'api_info': 'sk-do-not-echo',
                                                  'endpoint': 'not-an-endpoint'}))
    errors = build_errors(spec)
    assert only(errors, 'INVALID_DATA')['node_id'] == 'model'
    assert 'sk-do-not-echo' not in repr(errors) and 'not-an-endpoint' not in repr(errors)


@pytest.mark.parametrize('end, key', [('source', 'starts at'), ('target', 'ends at')])
def test_edge_to_or_from_a_missing_node_is_named(end, key):
    spec = echo_graph()
    spec['edges'][0][end] = 'ghost'
    error = only(build_errors(spec), 'EDGE_UNKNOWN_NODE')
    assert error['edge_id'] == 'e1'
    assert error['message'] == f"Edge 'e1' {key} node 'ghost', which does not exist."


def test_edge_to_a_missing_port_lists_the_ports_the_node_has():
    spec = echo_graph()
    spec['nodes'].append(node('sink', 'void'))
    spec['edges'].append(edge('e3', 'say', 'text', 'sink', 'handle_flow_input'))
    error = only(build_errors(spec), 'UNKNOWN_PORT')
    assert (error['edge_id'], error['node_id'], error['port'], error['direction']) == (
        'e3', 'sink', 'handle_flow_input', 'input')
    assert error['message'] == ("Edge 'e3' ends at input port 'handle_flow_input' of void node 'sink', which it "
                                "does not have; its input ports are: input.")


def test_a_port_of_another_mode_is_missing_in_the_current_mode():
    # A fetch node has its tool output only in tool mode.
    spec = echo_graph()
    spec['nodes'] += [node('api', 'fetch', {'url': 'https://example.test'}), node('sink', 'end')]
    spec['edges'].append(edge('e3', 'api', 'tool', 'sink', 'input'))
    error = only(build_errors(spec), 'UNKNOWN_PORT')
    assert error['message'] == ("Edge 'e3' starts at output port 'tool' of fetch node 'api', which it does not "
                                "have; its output ports are: response.")
    spec['nodes'][-2]['data']['tool_mode'] = True
    assert validate_spec(spec) == []


def test_port_type_mismatch_names_the_edge_and_both_types():
    spec = echo_graph()
    spec['nodes'].append(node('llm', 'llm'))
    spec['edges'].append(edge('bad', 'say', 'text', 'llm', 'client'))
    error = only(build_errors(spec), 'PORT_TYPE_MISMATCH')
    assert (error['source_port_type'], error['target_port_type']) == ('TEXT', 'MODEL')
    assert error['message'] == ("Edge 'bad' connects text 'say' output 'text' (TEXT) to llm 'llm' input "
                                "'client' (MODEL); a MODEL input does not accept TEXT.")


def test_required_input_unconnected_is_named():
    spec = echo_graph()
    spec['nodes'].append(node('llm', 'llm'))
    spec['edges'].append(edge('e3', 'in', 'message', 'llm', 'message'))
    error = only(build_errors(spec), 'REQUIRED_INPUT')
    assert (error['node_id'], error['port']) == ('llm', 'client')
    assert error['message'] == "llm node 'llm' needs its input port 'client' (MODEL) connected."


def test_cardinality_one_with_two_edges_names_both():
    spec = echo_graph()
    spec['nodes'].append(node('other', 'text', {'text': 'two'}))
    spec['edges'].append(edge('e3', 'other', 'text', 'say', 'input'))
    error = only(build_errors(spec), 'CARDINALITY')
    assert error['edge_ids'] == ['e1', 'e3']
    assert error['message'] == (
        "Input port 'input' of text node 'say' takes one value, but 2 edges connect to it (e1, e3) and e1 and e3 "
        "can both deliver in one run; several edges into a one-value input must come from different routes of "
        "one conditional (or from a node's outputs and its error output).")


def test_self_loop_is_named():
    spec = echo_graph()
    spec['edges'].append(edge('loop', 'say', 'text', 'say', 'input'))
    error = only(build_errors(spec), 'SELF_LOOP')
    assert error['message'] == "Edge 'loop' starts and ends at node 'say'; a node cannot feed itself."


def test_two_end_nodes_naming_one_output_are_named():
    spec = echo_graph()
    spec['nodes'].append(node('out2', 'end', {'output': 'reply'}))
    spec['edges'].append(edge('e3', 'say', 'text', 'out2', 'input'))
    error = only(build_errors(spec), 'OUTPUT_DUPLICATE')
    assert error['node_ids'] == ['out', 'out2']


def test_all_errors_are_reported_together():
    spec = echo_graph()
    spec['nodes'].append(node('odd', 'teleporter'))
    spec['nodes'][1]['data']['colour'] = 'red'
    spec['edges'].append(edge('e3', 'ghost', 'text', 'out', 'input'))
    spec['edges'].append(edge('e4', 'in', 'nope', 'out', 'input'))
    errors = build_errors(spec)
    assert [error['code'] for error in errors] == [
        'UNKNOWN_DATA_FIELD', 'UNKNOWN_NODE_TYPE', 'EDGE_UNKNOWN_NODE', 'UNKNOWN_PORT']
    message = str(GraphValidationError(errors))
    assert message.startswith('Graph is invalid (4 errors):')


def test_errors_in_an_inner_flow_carry_its_path():
    inner = echo_graph()
    inner['edges'][1]['targetHandle'] = 'nowhere'
    spec = echo_graph()
    spec['nodes'].append(node('sub', 'inner', {'flow': inner}))
    spec['edges'].append(edge('e3', 'in', 'message', 'sub', 'input'))
    error = only(build_errors(spec), 'UNKNOWN_PORT')
    assert error['path'] == ['sub']
    assert error['message'].startswith("In inner flow 'sub': Edge 'e2' ends at input port 'nowhere' of end node 'out'")


def test_an_inner_flow_must_declare_version_2():
    inner = echo_graph()
    del inner['schema_version']
    spec = echo_graph()
    spec['nodes'].append(node('sub', 'inner', {'flow': inner}))
    spec['edges'].append(edge('e3', 'in', 'message', 'sub', 'input'))
    error = only(build_errors(spec), 'SCHEMA_VERSION')
    assert error['message'] == "In inner flow 'sub': The inner flow must declare schema_version 2."


@pytest.mark.parametrize('version', [None, False, True, '2', 2.0, 1, 3, {}, []])
def test_only_integer_schema_version_2_is_accepted(version):
    from magic_agents.spec import graph_interface, is_v2, lower_spec
    spec = {**echo_graph(), 'schema_version': version}
    assert not is_v2(spec)
    for entry in (build, graph_interface, lower_spec):
        with pytest.raises(GraphValidationError) as rejected:
            entry(spec)
        assert rejected.value.codes == ['SCHEMA_VERSION']


def test_missing_schema_version_blocks_before_reference_lookup():
    from magic_agents.spec import graph_interface
    spec = graph([node('inner', 'inner', {'ref': 'child'})], [])
    del spec['schema_version']
    for entry in (build, graph_interface):
        with pytest.raises(GraphValidationError, match='SCHEMA_VERSION'):
            entry(spec, graphs=lambda *_: pytest.fail('resolved a reference from an invalid document'))
    assert [error['code'] for error in validate_spec({'content': spec})] == ['SCHEMA_VERSION']


@pytest.mark.parametrize('old_field', ['graph', 'subgraph', 'magic_flow'])
def test_an_inner_graph_has_one_authored_field(old_field):
    spec = graph([node('sub', 'inner', {old_field: echo_graph()})], [])
    assert only(build_errors(spec), 'UNKNOWN_DATA_FIELD')['field'] == old_field


@pytest.mark.parametrize('flag', [True, False])
def test_graphs_cannot_select_an_obsolete_debug_event_format(flag):
    from magic_agents.spec import require_graph_format
    spec = {**echo_graph(), 'debug_config': {'use_legacy_format': flag}}
    with pytest.raises(GraphValidationError, match='use_legacy_format'):
        require_graph_format(spec)
    assert only(build_errors(spec), 'GRAPH_INVALID')['field'] == 'debug_config.use_legacy_format'


def test_old_port_names_are_never_backfilled_from_ui():
    spec = echo_graph()
    spec['nodes'][0]['ui'] = {'handles': {'message': 'former_message'}}
    spec['edges'][0]['sourceHandle'] = 'former_message'
    assert only(build_errors(spec), 'UNKNOWN_PORT')['port'] == 'former_message'


@pytest.mark.parametrize("value", [[], "hook", 7, False, {"name": "on_end"}])
def test_json_cannot_supply_graph_level_python_hooks(value):
    assert only(build_errors({**echo_graph(), 'hooks': value}), 'GRAPH_INVALID')['field'] == 'hooks'


@pytest.mark.asyncio
@pytest.mark.parametrize("deps", [None, {}])
async def test_run_agent_never_executes_an_unsupported_raw_graph(deps):
    from magic_agents import run_agent

    with pytest.raises(GraphValidationError, match='SCHEMA_VERSION'):
        async for _ in run_agent({'nodes': [], 'edges': []}, deps=deps):
            pytest.fail('No events should precede the graph-format check')


@pytest.mark.parametrize("kind, data, code", [
    ('llm', {'model': 'ignored'}, 'UNKNOWN_DATA_FIELD'),
    ('llm', {'extra_data': {'max_iterations': 4}}, 'INVALID_DATA'),
    ('llm', {'extra_data': {'reasoning_effort': 'high'}}, 'INVALID_DATA'),
    ('llm', {'extra_data': {'structured_output': {}}}, 'INVALID_DATA'),
    ('send_message', {'json_extras': 'fallback'}, 'UNKNOWN_DATA_FIELD'),
    ('chat', {'memory': {'max_input_tokens': 500}}, 'UNKNOWN_DATA_FIELD'),
    ('user_input', {'files': 'single-file'}, 'INVALID_DATA'),
])
def test_retired_settings_fail_at_the_authored_boundary(kind, data, code):
    spec = graph([node('target', kind, data)], [])
    assert only(build_errors(spec), code)['node_id'] == 'target'
