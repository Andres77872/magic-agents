"""Coordination is checked in subgraphs loaded by reference as in embedded ones, before any client exists."""
import pytest

from magic_agents.agt_flow import build
from magic_agents.spec import MappingGraphResolver
from magic_agents.util.coordination_validation import CoordinationValidationError


def talker(messaging):
    """A saved graph whose llm declares coordination messaging (its graph declares no coordination)."""
    return {'schema_version': 2, 'metadata': {'id': 'talker'}, 'nodes': [
        {'id': 'in', 'type': 'user_input'},
        {'id': 'model', 'type': 'client', 'data': {'engine': 'openai', 'model': 'm', 'api_info': {'api_key': 'k'}}},
        {'id': 'talk', 'type': 'llm', 'data': {'stream': False, **({'messaging': messaging} if messaging else {})}},
        {'id': 'out', 'type': 'end', 'data': {'output': 'reply'}},
    ], 'edges': [
        {'id': 'ask', 'source': 'in', 'sourceHandle': 'message', 'target': 'talk', 'targetHandle': 'message'},
        {'id': 'use', 'source': 'model', 'sourceHandle': 'client', 'target': 'talk', 'targetHandle': 'client'},
        {'id': 'say', 'source': 'talk', 'sourceHandle': 'content', 'target': 'out', 'targetHandle': 'input'},
    ]}


def parent():
    return {'schema_version': 2, 'nodes': [
        {'id': 'in', 'type': 'user_input'},
        {'id': 'sub', 'type': 'inner', 'data': {'ref': 'talker'}},
        {'id': 'out', 'type': 'end', 'data': {'output': 'reply'}},
    ], 'edges': [
        {'id': 'ask', 'source': 'in', 'sourceHandle': 'message', 'target': 'sub', 'targetHandle': 'input'},
        {'id': 'say', 'source': 'sub', 'sourceHandle': 'reply', 'target': 'out', 'targetHandle': 'input'},
    ]}


def test_a_participant_in_a_referenced_subgraph_without_coordination_is_refused_at_build(mock_magic_llm):
    graphs = MappingGraphResolver({('talker', None): talker({'enabled': True, 'role': 'talk', 'peers': []})})
    with pytest.raises(CoordinationValidationError) as refused:
        build(parent(), message='hi', graphs=graphs)
    assert refused.value.code == 'invalid_coordination_config'
    assert [list(item.node_path) for item in refused.value.diagnostics] == [['sub']]
    assert mock_magic_llm.call_count == 0  # refused before any client was constructed


def test_the_same_subgraph_without_messaging_builds():
    graphs = MappingGraphResolver({('talker', None): talker(None)})
    assert 'sub' in build(parent(), message='hi', graphs=graphs).nodes
