"""Hard-fail unit tests for create_node() and build().

Phase 2: All invalid node configs MUST raise exceptions (never return NodeEND stubs).
"""
import pytest
from pydantic import ValidationError

from magic_agents.agt_flow import create_node, build
from magic_agents.spec import GraphValidationError
from magic_agents.models.factory.Nodes import ModelAgentFlowTypesModel
from magic_agents.node_system import (
    NodeLLM,
)


class TestCreateNodeHardFailsOnExtraFields:
    """create_node() MUST raise on extra/unknown fields (not return stubs)."""

    def test_llm_node_with_model_field_fails(self):
        """The Client selects the model."""
        node_def = {
            "id": "llm-bad",
            "type": ModelAgentFlowTypesModel.LLM,
            "data": {"model": "gpt-4"},
        }
        with pytest.raises(ValidationError, match="model"):
            create_node(node_def, load_chat=None)

    def test_llm_node_with_extra_field_tool_inputs_raises(self):
        """LLM node with 'toolInputs' field raises ValidationError (not NodeEND stub)."""
        node_def = {
            "id": "llm-bad",
            "type": ModelAgentFlowTypesModel.LLM,
            "data": {"toolInputs": ["handle-tool-definition-0"]},
        }
        with pytest.raises(ValidationError):
            create_node(node_def, load_chat=None)

    def test_fetch_node_with_extra_field_raises(self):
        """Fetch node with unknown extra field raises ValidationError (not stub)."""
        node_def = {
            "id": "fetch-bad",
            "type": ModelAgentFlowTypesModel.FETCH,
            "data": {"bogus_field": "i-do-not-exist"},
        }
        with pytest.raises(ValidationError):
            create_node(node_def, load_chat=None)

    @pytest.mark.parametrize("ui_only_type", ["note", "section"])
    def test_ui_only_studio_node_types_raise_value_error(self, ui_only_type):
        """Studio-only node types must be filtered by API before magic-agents build."""
        node_def = {
            "id": f"{ui_only_type}-1",
            "type": ui_only_type,
            "data": {},
        }
        with pytest.raises(ValueError, match=f"Unsupported node type: {ui_only_type}"):
            create_node(node_def, load_chat=None)

    def test_conditional_node_with_extra_field_raises(self):
        """Conditional node with extra field raises ValidationError (not stub)."""
        node_def = {
            "id": "cond-bad",
            "type": ModelAgentFlowTypesModel.CONDITIONAL,
            "data": {"condition": "{{ value }}", "bogus_field": "nope"},
        }
        with pytest.raises(ValidationError):
            create_node(node_def, load_chat=None)

    def test_inner_node_with_extra_field_raises(self):
        """Inner node with extra field raises ValidationError (not stub)."""
        node_def = {
            "id": "inner-bad",
            "type": ModelAgentFlowTypesModel.INNER,
            "data": {"bogus_field": "nope"},
        }
        with pytest.raises(ValidationError):
            create_node(node_def, load_chat=None)

    def test_memory_node_with_extra_field_raises(self):
        """Memory node with extra field raises ValidationError (not stub)."""
        node_def = {
            "id": "mem-bad",
            "type": ModelAgentFlowTypesModel.MEMORY,
            "data": {"bogus_field": "nope"},
        }
        with pytest.raises(ValidationError):
            create_node(node_def, load_chat=None)

    def test_parser_node_with_extra_field_raises(self):
        """Parser node with extra field raises ValidationError (not stub)."""
        node_def = {
            "id": "parser-bad",
            "type": ModelAgentFlowTypesModel.PARSER,
            "data": {"text": "hello {{ input }}", "bogus_field": "nope"},
        }
        with pytest.raises(ValidationError):
            create_node(node_def, load_chat=None)


class TestBuildHardFails:
    """build() MUST fail on invalid node configs (validation names them before create_node())."""

    def test_build_rejects_llm_node_with_model_field(self):
        """build() rejects LLM model metadata."""
        graph_data = {
            "schema_version": 2,
            "nodes": [
                {"id": "client", "type": "client", "data": {"engine": "openai", "model": "scripted"}},
                {"id": "start", "type": ModelAgentFlowTypesModel.USER_INPUT},
                {"id": "llm-bad", "type": ModelAgentFlowTypesModel.LLM, "data": {"model": "gpt-4"}},
                {"id": "end", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [
                {"id": "model", "source": "client", "target": "llm-bad", "sourceHandle": "client", "targetHandle": "client"},
                {"id": "e1", "source": "start", "target": "llm-bad", "sourceHandle": "message", "targetHandle": "message"},
                {"id": "e2", "source": "llm-bad", "target": "end", "sourceHandle": "content", "targetHandle": "input"},
            ],
        }
        with pytest.raises(GraphValidationError, match="UNKNOWN_DATA_FIELD.*model"):
            build(graph_data, message="test")

    def test_build_raises_on_fetch_node_with_extra_field(self):
        """build() raises GraphValidationError naming the Fetch node's extra field."""
        graph_data = {
            "schema_version": 2,
            "nodes": [
                {"id": "start", "type": ModelAgentFlowTypesModel.USER_INPUT},
                {"id": "fetch-bad", "type": ModelAgentFlowTypesModel.FETCH, "data": {"bogus": "x"}},
                {"id": "end", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [
                {"id": "e1", "source": "start", "target": "fetch-bad", "sourceHandle": "message", "targetHandle": "input"},
                {"id": "e2", "source": "fetch-bad", "target": "end", "sourceHandle": "response", "targetHandle": "input"},
            ],
        }
        with pytest.raises(GraphValidationError, match=r"\[UNKNOWN_DATA_FIELD\] Node 'fetch-bad' \(fetch\) has unknown data field 'bogus'"):
            build(graph_data, message="test")

    def test_build_raises_on_unsupported_node_type(self):
        """build() raises ValueError for unsupported node type."""
        graph_data = {
            "schema_version": 2,
            "nodes": [
                {"id": "start", "type": ModelAgentFlowTypesModel.USER_INPUT},
                {"id": "weird", "type": "alien_type"},
                {"id": "end", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [
                {"id": "e1", "source": "start", "target": "weird", "sourceHandle": "message"},
                {"id": "e2", "source": "weird", "target": "end", "targetHandle": "input"},
            ],
        }
        with pytest.raises(GraphValidationError, match=r"\[UNKNOWN_NODE_TYPE\] Node 'weird' has unknown type 'alien_type'"):
            build(graph_data, message="test")

    def test_build_succeeds_with_clean_graph(self):
        """build() succeeds with a fully clean graph (no exceptions)."""
        graph_data = {
            "schema_version": 2,
            "nodes": [
                {"id": "client", "type": "client", "data": {"engine": "openai", "model": "scripted"}},
                {"id": "start", "type": ModelAgentFlowTypesModel.USER_INPUT},
                {"id": "llm-1", "type": ModelAgentFlowTypesModel.LLM, "data": {"temperature": 0.7}},
                {"id": "end", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [
                {"id": "model", "source": "client", "target": "llm-1", "sourceHandle": "client", "targetHandle": "client"},
                {"id": "e1", "source": "start", "target": "llm-1", "sourceHandle": "message", "targetHandle": "message"},
                {"id": "e2", "source": "llm-1", "target": "end", "sourceHandle": "content", "targetHandle": "input"},
            ],
        }
        # Should not raise
        flow = build(graph_data, message="test")
        assert flow is not None
        assert "llm-1" in flow.nodes
        assert isinstance(flow.nodes["llm-1"], NodeLLM)
