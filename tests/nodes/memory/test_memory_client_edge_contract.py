"""Memory's LLM client edge is a declared input, with a fixed public name."""
import pytest

from magic_agents.agt_flow import build


def memory_graph(client_handle='client', handles=None):
    memory_data = {'instructions': 'Extract key points'}
    if handles:
        memory_data['handles'] = handles
    return {
        'schema_version': 2,
        'nodes': [
            {'id': 'input', 'type': 'user_input', 'data': {}},
            {'id': 'client', 'type': 'client', 'data': {'engine': 'openai', 'api_info': {'api_key': 'test-only'}}},
            {'id': 'memory', 'type': 'memory', 'data': memory_data},
            {'id': 'chat', 'type': 'chat'},
            {'id': 'end', 'type': 'end'},
        ],
        'edges': [
            {'source': 'input', 'target': 'memory', 'sourceHandle': 'message', 'targetHandle': 'input'},
            {'source': 'client', 'target': 'memory', 'sourceHandle': 'client', 'targetHandle': client_handle},
            {'source': 'memory', 'target': 'chat', 'sourceHandle': 'output', 'targetHandle': 'message'},
            {'source': 'chat', 'target': 'end', 'sourceHandle': 'chat', 'targetHandle': 'input'},
        ],
    }


def unknown_targets(graph):
    return [d for d in graph._contract_report.diagnostics if d.get('code') == 'PORT_TARGET_HANDLE_UNKNOWN']


def test_memory_client_edge_is_a_known_input():
    graph = build(memory_graph(), message='hello')
    assert unknown_targets(graph) == []
    assert graph.nodes['memory'].CLIENT_HANDLE == 'handle-client-provider'


def test_memory_client_cannot_be_renamed():
    with pytest.raises(ValueError, match='UNKNOWN_DATA_FIELD'):
        build(memory_graph('private', {'client': 'private'}), message='hello')
