"""Reasoning effort is a provider string, with per-invocation graph overrides.

The node's effort (field or input) is sent as magic-llm's ``reasoning_config``;
provider-specific options remain separate from the graph settings.
"""
import copy

import pytest
from pydantic import ValidationError

from magic_agents.agt_flow import create_node
from magic_agents.models.factory.Nodes import LlmNodeModel
from magic_agents.node_system.NodeLLM import NodeLLM
from magic_agents.util.handle_registry import get_port_cardinality


@pytest.mark.parametrize('effort', ['none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'Vendor/Deep-v2'])
def test_factory_accepts_and_round_trips_provider_names(effort):
    data = LlmNodeModel(reasoning_effort=effort).model_dump(exclude_none=True)
    node = create_node({'id': 'llm', 'type': 'llm', 'data': data}, load_chat=None)
    assert node._build_runtime_extra_data()['reasoning_config'] == {'effort': effort}


@pytest.mark.parametrize('effort', [None, '', '  '])
def test_empty_is_omitted_and_old_graphs_keep_defaults(effort):
    for data in (LlmNodeModel(reasoning_effort=effort), LlmNodeModel()):
        options = NodeLLM(data, 'llm')._build_runtime_extra_data()
        assert 'reasoning_effort' not in options and 'reasoning_config' not in options


@pytest.mark.parametrize('effort', [False, 1, [], {}])
def test_non_string_names_are_rejected(effort):
    with pytest.raises(ValidationError, match='reasoning_effort'):
        LlmNodeModel(reasoning_effort=effort)
    node = NodeLLM(LlmNodeModel(), 'llm')
    node.inputs[node.INPUT_HANDLER_REASONING_EFFORT] = effort
    with pytest.raises(ValueError, match='reasoning_effort'):
        node._build_runtime_extra_data()


def test_runtime_then_node_precedence_and_no_loop_leakage():
    provider_options = {'reasoning': {'effort': 'low', 'summary': 'auto'}}
    original = copy.deepcopy(provider_options)
    node = NodeLLM(LlmNodeModel(reasoning_effort=' high ', extra_data=provider_options), 'llm', handles={'reasoning_effort': 'effort'})
    first = node._build_runtime_extra_data()
    assert first['reasoning_config'] == {'effort': 'high'} and 'reasoning_effort' not in first
    node.inputs['effort'] = ' Vendor/Deep-v2 '
    assert node._build_runtime_extra_data()['reasoning_config'] == {'effort': 'Vendor/Deep-v2'}
    node.inputs['effort'] = '   '
    cleared = node._build_runtime_extra_data()
    assert 'reasoning_effort' not in cleared and 'reasoning_config' not in cleared
    assert cleared['reasoning'] == {'summary': 'auto'}
    node.inputs.clear()
    assert node._build_runtime_extra_data()['reasoning_config'] == {'effort': 'high'}
    assert provider_options == original


@pytest.mark.parametrize('field', ['reasoning_effort', 'structured_output', 'max_iterations',
                                   'wall_clock_timeout', 'per_tool_timeout', 'max_parallel_tools', 'max_output_chars'])
def test_graph_settings_are_rejected_in_provider_options(field):
    with pytest.raises(ValidationError, match=field):
        LlmNodeModel(extra_data={field: 1})


def test_a_budget_joins_the_effort_in_the_reasoning_config():
    node = NodeLLM(LlmNodeModel(reasoning_effort='high', reasoning_budget_tokens=4096), 'llm')
    assert node._build_runtime_extra_data()['reasoning_config'] == {'effort': 'high', 'budget_tokens': 4096}
    with pytest.raises(ValidationError, match='reasoning_budget_tokens'):
        LlmNodeModel(reasoning_budget_tokens=0)


def test_reasoning_input_is_registered_as_exclusive():
    from magic_agents.util.handle_registry import CANONICAL_INPUT_HANDLES
    assert 'handle-llm-reasoning_effort' in CANONICAL_INPUT_HANDLES['llm']
    assert get_port_cardinality('llm', 'handle-llm-reasoning_effort').exclusive
