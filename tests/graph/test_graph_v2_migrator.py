"""``migrate_v1_to_v2``: one test per migration rule.

Each test migrates a version 1 graph and checks the version 2 result; where
the result is a complete graph, it also passes strict version 2 validation.
That migration does not change what a graph does is proven by running both
forms (tests/graph/test_graph_v2_equivalence.py and the tool order test here).
"""
import asyncio
import copy

import pytest

from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.spec import migrate_v1_to_v2, validate_spec
from tests.support.scripted_llm import ScriptedProvider


def v1_echo(**top):
    """user_input -> text -> end in version 1 form."""
    return {
        'nodes': [
            {'id': 'in', 'type': 'user_input', 'data': {}},
            {'id': 'say', 'type': 'text', 'data': {'text': 'hello'}},
            {'id': 'out', 'type': 'end', 'data': {}},
        ],
        'edges': [
            {'id': 'e1', 'source': 'in', 'sourceHandle': 'handle_user_message', 'target': 'say',
             'targetHandle': 'handle_flow_input'},
            {'id': 'e2', 'source': 'say', 'sourceHandle': 'handle_text_output', 'target': 'out',
             'targetHandle': 'handle_flow_input'},
        ],
        **top,
    }


def by_id(spec, node_id):
    return next(node for node in spec['nodes'] if node['id'] == node_id)


def edge_by_id(spec, edge_id):
    return next(edge for edge in spec['edges'] if edge['id'] == edge_id)


# Rule 15: what every migrated llm declares to keep version 1's agent loop.
V1_AGENT_LOOP = {'tool_manifest': True, 'agent_config': {'builtin_todo_tools': True}}


def tool(name):
    return {'type': 'function', 'function': {'name': name, 'description': f'{name} tool',
                                             'parameters': {'type': 'object', 'properties': {}}}}


def v1_llm_with_tools(slots):
    """user_input -> llm -> end, with one node_tool per (name, slot handle)."""
    nodes = [
        {'id': 'in', 'type': 'user_input', 'data': {}},
        {'id': 'model', 'type': 'client', 'data': {'engine': 'openai', 'model': 'm', 'api_info': {'api_key': 'test'}}},
        {'id': 'llm', 'type': 'llm', 'data': {'stream': False}},
        {'id': 'out', 'type': 'end', 'data': {}},
    ]
    edges = [
        {'id': 'm', 'source': 'in', 'sourceHandle': 'handle_user_message', 'target': 'llm',
         'targetHandle': 'handle_user_message'},
        {'id': 'c', 'source': 'model', 'sourceHandle': 'handle-client-provider', 'target': 'llm',
         'targetHandle': 'handle-client-provider'},
        {'id': 'o', 'source': 'llm', 'sourceHandle': 'handle_generated_content', 'target': 'out',
         'targetHandle': 'handle_flow_input'},
    ]
    for name, slot in slots:
        nodes.append({'id': name, 'type': 'node_tool', 'data': {'tool': tool(name)}})
        target = {'targetHandle': slot} if slot is not None else {}
        edges.append({'id': f't-{name}', 'source': name, 'sourceHandle': 'handle-tool-definition',
                      'target': 'llm', **target})
    return {'nodes': nodes, 'edges': edges}


def offered_tools(spec):
    """The tool names the provider sees when ``spec`` runs."""
    provider = ScriptedProvider(text='done')

    async def run():
        with provider.installed():
            graph = build(copy.deepcopy(spec), message='hi')
            return [event async for event in run_agent(graph)]

    asyncio.run(run())
    assert provider.requests, 'the llm made no provider request'
    return provider.tool_names[0]


# 1
def test_a_content_wrapper_is_flattened_with_outer_keys_winning():
    inner = v1_echo(timeout=5)
    migrated = migrate_v1_to_v2({'content': inner, 'timeout': 9})
    assert 'content' not in migrated
    assert migrated['timeout'] == 9
    assert [node['id'] for node in migrated['nodes']] == ['in', 'say', 'out']
    assert validate_spec(migrated) == []


# 2
def test_schema_version_2_is_added():
    migrated = migrate_v1_to_v2(v1_echo())
    assert migrated['schema_version'] == 2
    assert validate_spec(migrated) == []


# 3
def test_contract_config_and_a_json_hooks_object_are_dropped():
    migrated = migrate_v1_to_v2(v1_echo(contract_config={'mode': 'off'}, hooks={'on_start': 'x'}))
    assert 'contract_config' not in migrated
    assert 'hooks' not in migrated
    assert validate_spec(migrated) == []


# 4
def test_graph_keys_the_runtime_never_read_move_to_metadata():
    migrated = migrate_v1_to_v2(v1_echo(name='Echo', version='1.3', metadata={'owner': 'team'},
                                        timeout=7, debug=True))
    assert migrated['metadata'] == {'owner': 'team', 'name': 'Echo', 'version': '1.3'}
    assert (migrated['timeout'], migrated['debug']) == (7, True)
    assert validate_spec(migrated) == []


# 5
def test_note_and_section_nodes_and_their_edges_move_to_the_graph_ui():
    spec = v1_echo()
    spec['nodes'] += [{'id': 'n', 'type': 'note', 'data': {'text': 'why'}},
                      {'id': 's', 'type': 'section', 'data': {'label': 'Part'}}]
    spec['edges'].append({'id': 'pin', 'source': 'n', 'target': 'say'})
    migrated = migrate_v1_to_v2(spec)
    assert [node['id'] for node in migrated['nodes']] == ['in', 'say', 'out']
    assert [node['id'] for node in migrated['ui']['nodes']] == ['n', 's']
    assert [edge['id'] for edge in migrated['ui']['edges']] == ['pin']
    assert validate_spec(migrated) == []


# 6
def test_editor_node_keys_and_editor_data_fields_move_to_the_node_ui():
    spec = v1_echo()
    say = by_id(spec, 'say')
    say.update({'position': {'x': 1, 'y': 2}, 'width': 200, 'selected': True})
    say['data'].update({'customName': 'Greeting', 'isCollapsed': True, 'debugInfo': {'a': 1}})
    by_id(spec, 'out')['data'] = {'label': 'Reply', 'customName': 'Out'}
    migrated = migrate_v1_to_v2(spec)
    say = by_id(migrated, 'say')
    assert set(say) == {'id', 'type', 'data', 'ui'}
    assert say['data'] == {'text': 'hello'}
    assert say['ui'] == {'position': {'x': 1, 'y': 2}, 'width': 200, 'selected': True,
                         'customName': 'Greeting', 'isCollapsed': True, 'debugInfo': {'a': 1}}
    out = by_id(migrated, 'out')
    assert out['data'] == {}
    assert out['ui'] == {'label': 'Reply', 'customName': 'Out'}
    assert validate_spec(migrated) == []


# 7
@pytest.mark.parametrize(('node_type', 'v1_data', 'v2_data'), [
    ('text', {'content': 'hi'}, {'text': 'hi'}),
    ('text', {'text': None, 'content': 'hi'}, {'text': 'hi'}),
    ('text', {'text': 'kept', 'content': 'dropped'}, {'text': 'kept'}),
    ('parser', {'template': '{{ x }}'}, {'text': '{{ x }}'}),
    ('client', {'provider': 'openai', 'model_name': 'm', 'credentials': {'api_key': 'k'}},
     {'engine': 'openai', 'model': 'm', 'api_info': {'api_key': 'k'}}),
    ('fetch', {'endpoint': 'https://example.test', 'body': 'x'}, {'url': 'https://example.test', 'data': 'x'}),
    ('llm', {'max_output_tokens': 10, 'json_mode': True},
     {'max_tokens': 10, 'json_output': True, **V1_AGENT_LOOP}),
    ('send_message', {'content': 'hi', 'extras': {'a': 1}}, {'message': 'hi', 'json_extras': {'a': 1}}),
])
def test_field_aliases_collapse_into_the_version_2_name(node_type, v1_data, v2_data):
    migrated = migrate_v1_to_v2({'nodes': [{'id': 'n', 'type': node_type, 'data': v1_data}], 'edges': []})
    assert migrated['nodes'][0]['data'] == v2_data
    assert not [error for error in validate_spec(migrated) if error['code'] == 'UNKNOWN_DATA_FIELD']


def test_an_inner_flow_alias_becomes_flow():
    spec = v1_echo()
    spec['nodes'].append({'id': 'sub', 'type': 'inner', 'data': {'magic_flow': v1_echo()}})
    migrated = migrate_v1_to_v2(spec)
    # Version 1 forwarded the sub-flow's streams to the run; version 2 says so explicitly.
    assert by_id(migrated, 'sub')['data'].keys() == {'flow', 'forward_streams'}
    assert by_id(migrated, 'sub')['data']['forward_streams'] is True


def test_an_inner_tool_does_not_forward_streams_so_it_gets_no_forward_flag():
    spec = v1_echo()
    spec['nodes'].append({'id': 'sub', 'type': 'inner', 'data': {
        'magic_flow': v1_echo(), 'tool_mode': True, 'tool_name': 'echo'}})
    migrated = migrate_v1_to_v2(spec)
    assert 'forward_streams' not in by_id(migrated, 'sub')['data']


# 8
def test_fields_with_no_effect_are_dropped_but_llm_iterate_stays():
    spec = {'nodes': [
        {'id': 'h', 'type': 'hook', 'data': {'hook_type': 'user'}},
        {'id': 'in', 'type': 'user_input', 'data': {'template': 'x', 'images': ['a.png']}},
        {'id': 'c', 'type': 'chat', 'data': {'message': 'm', 'memory': {'max_input_tokens': 900}}},
        {'id': 't', 'type': 'text', 'data': {'text': 'x', 'extra_data': {'a': 1}}},
        {'id': 'l', 'type': 'llm', 'data': {'iterate': True, 'extra_data': {'seed': 1}}},
    ], 'edges': [{'id': 'e', 'source': 'h', 'target': 't', 'sourceHandle': 'handle-user-output',
                  'targetHandle': 'handle_flow_input',
                  'hooks': {'enabled': True, 'hook_node_id': 'h', 'hook_type': 'user'}}]}
    migrated = migrate_v1_to_v2(spec)
    assert by_id(migrated, 'h')['data'] == {}
    assert by_id(migrated, 'in')['data'] == {}
    assert by_id(migrated, 'c')['data'] == {'max_input_tokens': 900}
    assert by_id(migrated, 't')['data'] == {'text': 'x'}
    assert by_id(migrated, 'l')['data'] == {'iterate': True, 'extra_data': {'seed': 1}, **V1_AGENT_LOOP}
    assert edge_by_id(migrated, 'e')['hooks'] == {'enabled': True, 'hook_node_id': 'h'}


def test_an_inner_parent_state_mapping_is_dropped():
    spec = {'nodes': [{'id': 'sub', 'type': 'inner', 'data': {
        'tool_mode': True, 'parent_state_mapping': {'stage': 'stage'},
        'magic_flow': {'nodes': [{'id': 'i', 'type': 'user_input'}, {'id': 'o', 'type': 'end'}], 'edges': []}}}],
        'edges': []}
    assert 'parent_state_mapping' not in by_id(migrate_v1_to_v2(spec), 'sub')['data']


def test_a_chat_budget_already_set_wins_over_the_memory_one():
    spec = {'nodes': [{'id': 'c', 'type': 'chat', 'data': {'max_input_tokens': 500,
                                                           'memory': {'max_input_tokens': 900}}}], 'edges': []}
    assert migrate_v1_to_v2(spec)['nodes'][0]['data'] == {'max_input_tokens': 500}


# 9
def test_generated_memory_entry_fields_are_dropped_and_codex_drafts_move_to_ui():
    spec = {'nodes': [
        {'id': 'mem', 'type': 'memory', 'data': {'memory_entries': [
            {'id': 'abc', 'source_id': 's', 'created_at': '2026-01-01T00:00:00Z', 'content': 'likes tea',
             'trigger': 'drink'}]}},
        {'id': 'cx', 'type': 'codex', 'data': {'codex_entries': [
            {'triggers': ['help'], 'content': 'Help text'},
            {'triggers': [], 'content': 'no trigger yet'},
            {'triggers': ['x'], 'content': '  '}]}},
    ], 'edges': []}
    migrated = migrate_v1_to_v2(spec)
    assert by_id(migrated, 'mem')['data']['memory_entries'] == [{'content': 'likes tea', 'trigger': 'drink'}]
    codex = by_id(migrated, 'cx')
    assert codex['data']['codex_entries'] == [{'triggers': ['help'], 'content': 'Help text'}]
    assert codex['ui']['codex_drafts'] == [{'triggers': [], 'content': 'no trigger yet'},
                                           {'triggers': ['x'], 'content': '  '}]
    assert not [error for error in validate_spec(migrated) if error['code'] == 'INVALID_DATA']


# 10
def test_a_symbolic_client_binding_becomes_a_ref():
    spec = {'nodes': [{'id': 'model', 'type': 'client',
                       'data': {'client_binding': 'writer', 'engine': 'openai', 'model': 'placeholder'}}],
            'edges': []}
    migrated = migrate_v1_to_v2(spec)
    assert migrated['nodes'][0]['data'] == {'ref': 'writer'}


# 11
def test_edge_handles_become_version_2_port_names():
    migrated = migrate_v1_to_v2(v1_echo())
    first, second = migrated['edges']
    assert (first['sourceHandle'], first['targetHandle']) == ('message', 'input')
    assert (second['sourceHandle'], second['targetHandle']) == ('text', 'input')
    assert validate_spec(migrated) == []


def test_renamed_handles_are_read_through_data_handles_which_move_to_ui():
    spec = v1_echo()
    by_id(spec, 'in')['data']['handles'] = {'user_message': 'asked'}
    by_id(spec, 'say')['data']['handles'] = {'output': 'greeting'}
    spec['edges'][0]['sourceHandle'] = 'asked'
    spec['edges'][1]['sourceHandle'] = 'greeting'
    migrated = migrate_v1_to_v2(spec)
    say = by_id(migrated, 'say')
    assert 'handles' not in say['data']
    assert say['ui']['handles'] == {'output': 'greeting'}
    assert by_id(migrated, 'in')['ui']['handles'] == {'user_message': 'asked'}
    assert edge_by_id(migrated, 'e1')['sourceHandle'] == 'message'
    assert edge_by_id(migrated, 'e2')['sourceHandle'] == 'text'
    assert validate_spec(migrated) == []


def test_numbered_tool_slots_and_missing_tool_handles_target_tools():
    migrated = migrate_v1_to_v2(v1_llm_with_tools([('a', 'handle-tool-3'), ('b', None), ('c', 'handle-tool-definition')]))
    tool_edges = [edge for edge in migrated['edges'] if edge['id'].startswith('t-')]
    assert {(edge['sourceHandle'], edge['targetHandle']) for edge in tool_edges} == {('tool', 'tools')}
    assert validate_spec(migrated) == []


def test_tool_order_is_the_order_version_1_gave_the_provider():
    v1 = v1_llm_with_tools([('alpha', 'handle-tool-2'), ('beta', 'handle-tool-10'), ('gamma', 'handle-tool-1')])
    before = offered_tools(v1)
    after = offered_tools(migrate_v1_to_v2(v1))
    assert before == ['gamma', 'beta', 'alpha']  # version 1 sorted the slot names as text
    assert after == before


def test_any_handle_into_a_void_node_becomes_its_input():
    spec = v1_echo()
    spec['nodes'].append({'id': 'sink', 'type': 'void', 'data': {}})
    spec['edges'].append({'id': 'drop', 'source': 'in', 'sourceHandle': 'handle_user_message', 'target': 'sink',
                          'targetHandle': 'handle_flow_input'})
    migrated = migrate_v1_to_v2(spec)
    assert edge_by_id(migrated, 'drop')['targetHandle'] == 'input'
    assert validate_spec(migrated) == []


def test_names_the_graph_chooses_stay_as_written():
    spec = {'nodes': [
        {'id': 'in', 'type': 'user_input', 'data': {}},
        {'id': 'p', 'type': 'parser', 'data': {'text': 'Hi {{ who }}'}},
    ], 'edges': [{'id': 'e', 'source': 'in', 'sourceHandle': 'handle_user_message', 'target': 'p',
                  'targetHandle': 'who'}]}
    migrated = migrate_v1_to_v2(spec)
    assert (migrated['edges'][0]['sourceHandle'], migrated['edges'][0]['targetHandle']) == ('message', 'who')


# 12
def test_other_edge_keys_move_to_the_edge_ui():
    spec = v1_echo()
    spec['edges'][0].update({'_comment': 'why', 'animated': True, 'style': {'stroke': 'red'}})
    migrated = migrate_v1_to_v2(spec)
    assert edge_by_id(migrated, 'e1')['ui'] == {'_comment': 'why', 'animated': True, 'style': {'stroke': 'red'}}
    assert validate_spec(migrated) == []


# 13
def test_inner_flows_are_migrated_recursively():
    child = v1_echo(contract_config={'mode': 'off'})
    by_id(child, 'say')['data'] = {'content': 'child says', 'customName': 'Child'}
    spec = v1_echo()
    spec['nodes'].append({'id': 'sub', 'type': 'inner', 'data': {'magic_flow': child}})
    spec['edges'].append({'id': 'e3', 'source': 'in', 'sourceHandle': 'handle_user_message', 'target': 'sub',
                          'targetHandle': 'handle_user_message'})
    flow = by_id(migrate_v1_to_v2(spec), 'sub')['data']['flow']
    assert flow['schema_version'] == 2
    assert 'contract_config' not in flow
    assert by_id(flow, 'say') == {'id': 'say', 'type': 'text', 'data': {'text': 'child says'},
                                  'ui': {'customName': 'Child'}}
    assert (flow['edges'][0]['sourceHandle'], flow['edges'][0]['targetHandle']) == ('message', 'input')
    assert edge_by_id(migrate_v1_to_v2(spec), 'e3')['targetHandle'] == 'input'


# 14
@pytest.mark.parametrize('make', [
    v1_echo,
    lambda: v1_llm_with_tools([('a', 'handle-tool-2'), ('b', 'handle-tool-10'), ('c', None)]),
    lambda: {'content': v1_echo(contract_config={'mode': 'warn'}), 'name': 'wrapped'},
])
def test_migration_is_idempotent_and_pure(make):
    spec = make()
    original = copy.deepcopy(spec)
    once = migrate_v1_to_v2(spec)
    assert spec == original
    assert migrate_v1_to_v2(once) == once
    assert migrate_v1_to_v2(copy.deepcopy(once)) is not once


# 15
def test_every_llm_declares_the_version_1_agent_loop_extras():
    spec = {'nodes': [
        {'id': 'plain', 'type': 'llm', 'data': {}},
        {'id': 'tuned', 'type': 'llm', 'data': {'agent_config': {'max_iterations': 3}}},
        {'id': 'legacy', 'type': 'llm', 'data': {'extra_data': {'seed': 1, 'max_iterations': 5,
                                                                 'per_tool_timeout': 2.5}}},
    ], 'edges': []}
    migrated = migrate_v1_to_v2(spec)
    assert by_id(migrated, 'plain')['data'] == V1_AGENT_LOOP
    assert by_id(migrated, 'tuned')['data'] == {
        'tool_manifest': True, 'agent_config': {'max_iterations': 3, 'builtin_todo_tools': True}}
    # The agent-loop keys of extra_data move into the agent_config it gets.
    assert by_id(migrated, 'legacy')['data'] == {
        'extra_data': {'seed': 1}, 'tool_manifest': True,
        'agent_config': {'max_iterations': 5, 'per_tool_timeout': 2.5, 'builtin_todo_tools': True}}
    assert not [error for error in validate_spec(migrated) if error['code'] == 'UNKNOWN_DATA_FIELD']


def test_an_inner_flow_llm_declares_them_too():
    child = {'nodes': [{'id': 'l', 'type': 'llm', 'data': {}}], 'edges': []}
    spec = {'nodes': [{'id': 'sub', 'type': 'inner', 'data': {'magic_flow': child}}], 'edges': []}
    flow = by_id(migrate_v1_to_v2(spec), 'sub')['data']['flow']
    assert by_id(flow, 'l')['data'] == V1_AGENT_LOOP
