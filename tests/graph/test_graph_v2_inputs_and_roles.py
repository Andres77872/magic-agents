"""Graph JSON version 2 interface: named inputs, model roles and graph_interface().

Graphs run end to end against a scripted provider (no network); each test
checks what the provider received: messages, tools, request options and the
client the role was bound to.
"""
import asyncio
import copy

import pytest

from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.spec import GraphValidationError, graph_interface, validate_spec
from tests.support.scripted_llm import ScriptedProvider


def node(node_id, node_type, data=None):
    result = {'id': node_id, 'type': node_type}
    if data is not None:
        result['data'] = data
    return result


def edge(edge_id, source, source_port, target, target_port):
    return {'id': edge_id, 'source': source, 'sourceHandle': source_port, 'target': target, 'targetHandle': target_port}


def tool(name):
    return {'type': 'function', 'function': {'name': name, 'description': f'{name} tool',
                                             'parameters': {'type': 'object', 'properties': {}}}}


BINDING = {'engine': 'openai', 'model': 'model-a', 'api_info': {'api_key': 'test-key', 'base_url': 'http://models.test'}}


def prompt_graph():
    """Two named inputs (TEXT, JSON with a default) -> parser -> llm (role 'writer') -> end."""
    return {
        'schema_version': 2,
        'nodes': [
            node('topic', 'user_input', {'input': 'topic', 'port': 'TEXT'}),
            node('settings', 'user_input', {'input': 'settings', 'port': 'JSON', 'default': {'n': 2}}),
            node('fmt', 'parser', {'text': 'Write about {{ t }} x{{ s.n }}'}),
            node('model', 'client', {'ref': 'writer'}),
            node('llm', 'llm', {'stream': False}),
            node('out', 'end', {'output': 'reply'}),
        ],
        'edges': [
            edge('e1', 'topic', 'value', 'fmt', 't'),
            edge('e2', 'settings', 'value', 'fmt', 's'),
            edge('e3', 'fmt', 'text', 'llm', 'message'),
            edge('e4', 'model', 'client', 'llm', 'client'),
            edge('e5', 'llm', 'content', 'out', 'input'),
        ],
    }


def chat_graph(llm_data=None, chat_data=None):
    """The four-node agent loop: user_input -> chat -> llm (role 'writer') -> end."""
    return {
        'schema_version': 2,
        'nodes': [
            node('in', 'user_input'),
            node('model', 'client', {'ref': 'writer'}),
            node('chat', 'chat', chat_data if chat_data is not None else {}),
            node('llm', 'llm', llm_data if llm_data is not None else {}),
            node('out', 'end', {'output': 'reply'}),
        ],
        'edges': [
            edge('e1', 'in', 'message', 'chat', 'message'),
            edge('e2', 'chat', 'chat', 'llm', 'chat'),
            edge('e3', 'model', 'client', 'llm', 'client'),
            edge('e4', 'llm', 'content', 'out', 'input'),
        ],
    }


def run(spec, **build_kwargs):
    """Build and run ``spec``; return (provider, events, built graph)."""
    provider = ScriptedProvider(text='done')
    build_kwargs.setdefault('clients', {'writer': BINDING})

    async def go():
        with provider.installed():
            graph = build(copy.deepcopy(spec), **build_kwargs)
            return graph, [event async for event in run_agent(graph)]

    graph, events = asyncio.run(go())
    return provider, events, graph


def errors_of(spec, **build_kwargs):
    with pytest.raises(GraphValidationError) as raised:
        build(copy.deepcopy(spec), **build_kwargs)
    return raised.value.errors


def contents(messages):
    return [message['content'] for message in messages]


# ── named inputs ─────────────────────────────────────────────────────────

def test_a_text_input_and_a_json_default_reach_the_model():
    provider, _, _ = run(prompt_graph(), inputs={'topic': 'cats'})
    assert contents(provider.requests[0]['messages']) == ['Write about cats x2']


def test_a_json_input_value_replaces_its_default():
    provider, _, _ = run(prompt_graph(), inputs={'topic': 'cats', 'settings': {'n': 5}})
    assert contents(provider.requests[0]['messages']) == ['Write about cats x5']


def test_a_tool_list_input_feeds_the_llm_tools():
    spec = chat_graph()
    spec['nodes'].append(node('client_tools', 'user_input', {'input': 'client_tools', 'port': 'TOOL'}))
    spec['edges'].append(edge('e5', 'client_tools', 'value', 'llm', 'tools'))
    provider, _, _ = run(spec, message='hello', inputs={'client_tools': [tool('lookup'), tool('remember')]})
    assert provider.tool_names == [['lookup', 'remember']]
    assert provider.requests[0]['tools'] == [tool('lookup'), tool('remember')]


def test_a_tool_list_input_and_a_node_tool_share_the_tools_port():
    spec = chat_graph()
    spec['nodes'] += [node('client_tools', 'user_input', {'input': 'client_tools', 'port': 'TOOL'}),
                      node('fixed', 'node_tool', {'tool': tool('fixed')})]
    spec['edges'] += [edge('e5', 'client_tools', 'value', 'llm', 'tools'),
                      edge('e6', 'fixed', 'tool', 'llm', 'tools')]
    provider, _, _ = run(spec, message='hello', inputs={'client_tools': [tool('lookup')]})
    assert provider.tool_names == [['lookup', 'fixed']]


def test_an_env_placeholder_in_an_input_value_or_default_stays_text(monkeypatch):
    monkeypatch.setenv('MAGIC_AGENTS_TEST_INPUT_VAR', 'resolved')
    spec = prompt_graph()
    spec['nodes'][1]['data']['default'] = {'n': '{{env.MAGIC_AGENTS_TEST_INPUT_VAR}}'}
    provider, _, _ = run(spec, inputs={'topic': '{{env.MAGIC_AGENTS_TEST_INPUT_VAR}}'})
    assert contents(provider.requests[0]['messages']) == [
        'Write about {{env.MAGIC_AGENTS_TEST_INPUT_VAR}} x{{env.MAGIC_AGENTS_TEST_INPUT_VAR}}']


def test_a_missing_required_input_is_named():
    (error,) = errors_of(prompt_graph(), clients={'writer': BINDING})
    assert error['code'] == 'INPUT_MISSING'
    assert error['message'] == ("Required input 'topic' (TEXT, node 'topic') was not passed; "
                                "pass it as build(..., inputs={'topic': ...}).")


def test_an_unknown_input_name_is_named():
    (error,) = errors_of(prompt_graph(), inputs={'topic': 'cats', 'tone': 'dry'}, clients={'writer': BINDING})
    assert error['code'] == 'INPUT_UNKNOWN'
    assert error['message'] == "Input 'tone' is not declared by the graph; its inputs are: settings, topic."


@pytest.mark.parametrize(('name', 'value', 'reason'), [
    ('topic', 3, 'must be a string, got int'),
    ('settings', {1, 2}, 'is not a JSON value'),
])
def test_an_input_of_the_wrong_shape_is_named(name, value, reason):
    inputs = {'topic': 'cats', name: value}
    (error,) = errors_of(prompt_graph(), inputs=inputs, clients={'writer': BINDING})
    assert error['code'] == 'INPUT_SHAPE'
    assert error['input'] == name
    assert error['message'].startswith(f"Input '{name}' (")
    assert reason in error['message']


def test_a_tool_input_that_is_not_a_tool_list_is_named():
    spec = chat_graph()
    spec['nodes'].append(node('client_tools', 'user_input', {'input': 'client_tools', 'port': 'TOOL'}))
    spec['edges'].append(edge('e5', 'client_tools', 'value', 'llm', 'tools'))
    (error,) = errors_of(spec, message='hi', inputs={'client_tools': [{'type': 'function'}]},
                         clients={'writer': BINDING})
    assert error['code'] == 'INPUT_SHAPE'
    assert error['message'].startswith("Input 'client_tools' (TOOL, node 'client_tools') item 0 is not a valid tool")


def test_message_still_feeds_the_chat_input():
    provider, events, _ = run(chat_graph(), message='hello there')
    assert contents(provider.requests[0]['messages']) == ['hello there']
    assert [event['content'] for event in events if event['type'] == 'content']


# ── model roles ──────────────────────────────────────────────────────────

def test_a_role_binding_sets_the_client_and_the_llm_generation_settings():
    binding = {**BINDING, 'temperature': 0.2, 'max_tokens': 77, 'timeout': 12, 'reasoning_effort': 'low'}
    provider, _, graph = run(chat_graph(llm_data={'temperature': 0.9, 'top_p': 0.5}), message='hello',
                             clients={'writer': binding})
    (client,) = provider.clients
    assert (client['engine'], client['model'], client['base_url']) == ('openai', 'model-a', 'http://models.test')
    assert client['api_key'] == 'test-key'
    options = provider.requests[0]['options']
    assert options['temperature'] == 0.2       # the binding wins over the graph's 0.9
    assert options['max_tokens'] == 77
    assert options['timeout'] == 12.0
    assert options['top_p'] == 0.5             # the binding leaves top_p to the graph
    assert graph.timeout == 12.0               # no authored timeout: the bound llm timeouts


def test_a_role_binding_sets_the_budget_of_the_chat_feeding_its_llm():
    history = [{'role': 'user' if turn % 2 == 0 else 'assistant', 'content': f'turn {turn}'} for turn in range(8)]
    spec = chat_graph(chat_data={'max_messages': 50})
    unbounded, _, _ = run(spec, message='hello', history_messages=copy.deepcopy(history))
    assert len(unbounded.requests[0]['messages']) == 9
    bounded, _, _ = run(spec, message='hello', history_messages=copy.deepcopy(history),
                        clients={'writer': {**BINDING, 'max_messages': 3}})
    assert contents(bounded.requests[0]['messages']) == ['turn 6', 'turn 7', 'hello']


def test_a_concrete_client_still_builds_without_a_binding():
    spec = chat_graph()
    spec['nodes'][1] = node('model', 'client', {'engine': 'openai', 'model': 'model-b',
                                                'api_info': {'api_key': 'test-key'}})
    provider, _, _ = run(spec, message='hello', clients={})
    assert provider.clients[0]['model'] == 'model-b'


def test_an_unbound_role_is_named():
    (error,) = errors_of(chat_graph(), message='hi')
    assert error['code'] == 'CLIENT_ROLE_UNBOUND'
    assert error['message'] == ("Model role 'writer' (client node 'model') has no binding; pass it as "
                                "build(..., clients={'writer': {'engine': ..., 'model': ...}}).")


def test_an_invalid_binding_is_named_without_its_values():
    (error,) = errors_of(chat_graph(), message='hi',
                         clients={'writer': {'engine': 'openai', 'api_info': {'api_key': 'secret-value'}}})
    assert error['code'] == 'CLIENT_BINDING_INVALID'
    assert error['message'] == "The binding of model role 'writer' is invalid: model: Field required."
    assert 'secret-value' not in str(error)


def test_one_chat_feeding_roles_with_different_budgets_is_named():
    spec = chat_graph()
    spec['nodes'] += [node('model2', 'client', {'ref': 'critic'}), node('llm2', 'llm', {}),
                      node('out2', 'end', {'output': 'critique'})]
    spec['edges'] += [edge('f1', 'chat', 'chat', 'llm2', 'chat'), edge('f2', 'model2', 'client', 'llm2', 'client'),
                      edge('f3', 'llm2', 'content', 'out2', 'input')]
    clients = {'writer': {**BINDING, 'max_messages': 3}, 'critic': {**BINDING, 'max_messages': 9}}
    (error,) = errors_of(spec, message='hi', clients=clients)
    assert error['code'] == 'CHAT_BUDGET_CONFLICT'
    assert error['node_id'] == 'chat'
    assert "role 'critic' (llm2): {'max_messages': 9}" in error['message']
    assert "role 'writer' (llm): {'max_messages': 3}" in error['message']


def test_roles_inside_an_inner_flow_are_bound_too():
    spec = {'schema_version': 2,
            'nodes': [node('in', 'user_input'), node('sub', 'inner', {'flow': chat_graph()}),
                      node('out', 'end', {'output': 'reply'})],
            'edges': [edge('e1', 'in', 'message', 'sub', 'input'), edge('e2', 'sub', 'content', 'out', 'input')]}
    (error,) = validate_spec(spec, clients={})
    assert (error['code'], error['node_ids']) == ('CLIENT_ROLE_UNBOUND', ['sub/model'])
    assert validate_spec(spec, clients={'writer': BINDING}) == []
    provider, _, _ = run(spec, message='hello')
    assert provider.clients[0]['model'] == 'model-a'
    assert contents(provider.requests[0]['messages']) == ['hello']


# ── graph_interface ──────────────────────────────────────────────────────

def test_the_interface_lists_inputs_outputs_and_roles():
    spec = prompt_graph()
    spec['nodes'].append(node('in', 'user_input'))
    assert graph_interface(spec) == {
        'schema_version': 2,
        'inputs': [
            {'name': 'topic', 'port': 'TEXT', 'required': True, 'node_id': 'topic'},
            {'name': 'settings', 'port': 'JSON', 'required': False, 'node_id': 'settings', 'default': {'n': 2}},
        ],
        'chat_input': {'node_ids': ['in'], 'ports': ['message', 'files', 'images', 'extras', 'history']},
        'outputs': [{'name': 'reply', 'port': 'TEXT', 'node_id': 'out'}],
        'streams': [{'node': 'llm', 'type': 'llm', 'port': 'stream', 'event': 'content'},
                    {'node': 'llm', 'type': 'llm', 'port': 'reasoning_stream', 'event': 'reasoning'}],
        'client_roles': [{'role': 'writer', 'nodes': ['model']}],
        'refs': [],
    }


def test_the_interface_includes_roles_of_inner_flows_and_reads_version_1():
    v1_child = {'nodes': [{'id': 'm', 'type': 'client', 'data': {'client_binding': 'critic'}}], 'edges': []}
    spec = chat_graph()
    spec['nodes'].append(node('sub', 'inner', {'flow': {'schema_version': 2, 'nodes': [
        node('m2', 'client', {'ref': 'critic'})], 'edges': []}}))
    interface = graph_interface(spec)
    assert interface['client_roles'] == [{'role': 'critic', 'nodes': ['sub/m2']},
                                         {'role': 'writer', 'nodes': ['model']}]
    assert interface['chat_input'] == {'node_ids': ['in'], 'ports': ['message', 'files', 'images', 'extras', 'history']}
    v1 = graph_interface({'nodes': [{'id': 'sub', 'type': 'inner', 'data': {'magic_flow': v1_child}}], 'edges': []})
    assert v1['client_roles'] == [{'role': 'critic', 'nodes': ['sub/m']}]
    assert (v1['inputs'], v1['outputs'], v1['chat_input']) == ([], [], None)
