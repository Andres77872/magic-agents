"""
Unit tests for the create_node() factory function in agt_flow.py.

Tests cover:
- All 14 node type branches (including CODEX)
- Unsupported type stub
- Conditional validation stub
- Inner node recursive build
- Debug flag propagation
"""
from unittest.mock import patch

import pytest

from pydantic import ValidationError

from magic_agents.agt_flow import create_node
from magic_agents.models.factory.Nodes import ModelAgentFlowTypesModel
from magic_agents.node_system import (
    NodeChat, NodeCodex, NodeLLM, NodeMemory, NodeEND, NodeVoid, NodeText, NodeConstant, NodeUserInput,
    NodeFetch, NodeClientLLM, NodeSendMessage, NodeParser,
    NodeLoop, NodeInner, NodeConditional,
)
from magic_agents.vector_storage import InMemoryVectorDB


class TestCreateNodeAllTypes:
    """Test create_node() returns correct class for each node type."""

    @pytest.mark.parametrize("node_type,expected_class", [
        (ModelAgentFlowTypesModel.TEXT, NodeText),
        (ModelAgentFlowTypesModel.CONSTANT, NodeConstant),
        (ModelAgentFlowTypesModel.USER_INPUT, NodeUserInput),
        (ModelAgentFlowTypesModel.LLM, NodeLLM),
        (ModelAgentFlowTypesModel.CHAT, NodeChat),
        (ModelAgentFlowTypesModel.CLIENT, NodeClientLLM),
        (ModelAgentFlowTypesModel.PARSER, NodeParser),
        (ModelAgentFlowTypesModel.FETCH, NodeFetch),
        (ModelAgentFlowTypesModel.SEND_MESSAGE, NodeSendMessage),
        (ModelAgentFlowTypesModel.CONDITIONAL, NodeConditional),
        (ModelAgentFlowTypesModel.LOOP, NodeLoop),
        (ModelAgentFlowTypesModel.INNER, NodeInner),
        (ModelAgentFlowTypesModel.END, NodeEND),
        (ModelAgentFlowTypesModel.VOID, NodeVoid),
        (ModelAgentFlowTypesModel.CODEX, NodeCodex),
        (ModelAgentFlowTypesModel.MEMORY, NodeMemory),
    ])
    def test_create_node_type(self, node_type, expected_class):
        """Each node type returns the correct class."""
        node_def = {"id": f"test-{node_type}", "type": node_type}

        # Add required data for specific types
        if node_type == ModelAgentFlowTypesModel.PARSER:
            node_def["data"] = {"text": "hello {{ input }}"}
        elif node_type == ModelAgentFlowTypesModel.TEXT:
            node_def["data"] = {"text": "hello"}
        elif node_type == ModelAgentFlowTypesModel.CONSTANT:
            node_def["data"] = {"value_type": "int", "value": "42"}
        elif node_type == ModelAgentFlowTypesModel.CONDITIONAL:
            node_def["data"] = {"condition": "{{ value }}"}
        elif node_type == ModelAgentFlowTypesModel.INNER:
            node_def["data"] = {
                "forward_streams": True,
                "flow": {
                    "schema_version": 2,
                    "type": "graph",
                    "nodes": [
                        {"id": "ui", "type": ModelAgentFlowTypesModel.USER_INPUT},
                        {"id": "end", "type": ModelAgentFlowTypesModel.END},
                    ],
                    "edges": [{"id": "e1", "source": "ui", "target": "end", "sourceHandle": "message", "targetHandle": "input"}],
                }
            }
        elif node_type == ModelAgentFlowTypesModel.CODEX:
            node_def["data"] = {"codex_entries": [{"triggers": ["help"], "content": "Help"}]}
        elif node_type == ModelAgentFlowTypesModel.MEMORY:
            node_def["data"] = {"memory_entries": []}
        elif node_type == ModelAgentFlowTypesModel.CHAT:
            node_def["data"] = {}
            node = create_node(node_def, load_chat=lambda **kw: None)
            assert isinstance(node, expected_class)
            return
        elif node_type == ModelAgentFlowTypesModel.LLM:
            node_def["data"] = {"temperature": 0.7}

        node = create_node(node_def, load_chat=None)
        assert isinstance(node, expected_class), (
            f"Expected {expected_class.__name__} for type '{node_type}', "
            f"got {node.__class__.__name__}"
        )

    def test_create_node_codex_invalid_uuid(self):
        """CODEX type with invalid UUID raises ValidationError (no stub)."""
        node_def = {
            "id": "codex-bad",
            "type": ModelAgentFlowTypesModel.CODEX,
            "data": {
                "codex_entries": [{
                    "id": "not-a-valid-uuid",
                    "triggers": ["help"],
                    "content": "Help",
                }]
            },
        }
        with pytest.raises(ValidationError):
            create_node(node_def, load_chat=None)

    def test_create_node_memory_with_deps(self):
        """MEMORY node receives deps injection for vector_db."""
        mock_db = object()
        node_def = {
            "id": "mem-1",
            "type": ModelAgentFlowTypesModel.MEMORY,
            "data": {"memory_entries": []},
        }
        node = create_node(node_def, load_chat=None, deps={"mem-1": {"vector_db": mock_db}})
        assert isinstance(node, NodeMemory)
        assert node._vector_db is mock_db

    def test_create_node_memory_no_deps_auto_creates_vector_db(self):
        """MEMORY node without deps auto-creates ephemeral InMemoryVectorDB."""
        node_def = {
            "id": "mem-auto",
            "type": ModelAgentFlowTypesModel.MEMORY,
            "data": {"memory_entries": []},
        }
        node = create_node(node_def, load_chat=None)
        assert isinstance(node, NodeMemory)
        assert node._vector_db is not None
        assert isinstance(node._vector_db, InMemoryVectorDB)
        state = node._capture_internal_state()
        assert state["vector_db_backend"] == "ephemeral"

    def test_create_node_memory_rejects_manual_id(self):
        """Memory entry with manual id raises ValidationError (no stub)."""
        node_def = {
            "id": "mem-bad",
            "type": ModelAgentFlowTypesModel.MEMORY,
            "data": {
                "memory_entries": [{"id": "abc", "content": "x"}],
            },
        }
        with pytest.raises(ValidationError):
            create_node(node_def, load_chat=None)

class TestCreateNodeUnsupportedType:
    """Test create_node() handles unsupported node types."""

    def test_create_node_unsupported_type(self):
        """Unsupported type raises ValueError (no stub)."""
        node_def = {
            "id": "bad-node",
            "type": "nonexistent_type",
        }
        with pytest.raises(ValueError, match="Unsupported node type: nonexistent_type") as error:
            create_node(node_def, load_chat=None)
        # The message lists every supported type.
        for node_type in _declared_types():
            assert node_type in str(error.value)


# Minimal valid data for types whose model has required fields.
_REQUIRED_DATA = {
    "parser": {"text": "{{ x }}"},
    "conditional": {"condition": "{{ 'a' }}"},
    "mcp": {"servers": [{"command": "server"}]},
    "node_tool": {"tool": {"type": "function", "function": {
        "name": "lookup", "description": "d", "parameters": {"type": "object", "properties": {}}}}},
    "skills": {"schema_version": 1, "skills": [
        {"id": "s", "name": "S", "description": "d", "prompt": "p", "props": {}}]},
}


def _declared_types():
    # The constants come from the node registry; dir() lists them.
    types = [getattr(ModelAgentFlowTypesModel, name) for name in dir(ModelAgentFlowTypesModel) if name.isupper()]
    assert types, "ModelAgentFlowTypesModel lists no node types"
    return types


@pytest.mark.parametrize("node_type", _declared_types())
def test_every_declared_node_type_is_buildable(node_type):
    """Adding a type constant without wiring it into create_node() fails here."""
    node = create_node({"id": f"n-{node_type}", "type": node_type, "data": _REQUIRED_DATA.get(node_type, {})},
                       load_chat=None)

    assert node.node_id == f"n-{node_type}"


class TestCreateNodeConditionalValidation:
    """Test create_node() conditional validation."""

    def test_create_node_conditional_valid(self):
        """Valid conditional node is created successfully."""
        node_def = {
            "id": "cond-1",
            "type": ModelAgentFlowTypesModel.CONDITIONAL,
            "data": {
                "condition": "{{ value }}",
                "merge_strategy": "flat",
            },
        }
        node = create_node(node_def, load_chat=None)
        assert isinstance(node, NodeConditional)
        assert node.condition_template == "{{ value }}"
        assert node.merge_strategy == "flat"

    def test_create_node_conditional_invalid_config(self):
        """Invalid conditional config raises ValidationError (no stub)."""
        node_def = {
            "id": "cond-bad",
            "type": ModelAgentFlowTypesModel.CONDITIONAL,
            "data": {
                # Missing required 'condition' field
                "merge_strategy": "invalid_strategy",
            },
        }
        with pytest.raises(ValidationError):
            create_node(node_def, load_chat=None)

    def test_create_node_conditional_empty_condition(self):
        """Empty condition string raises ValidationError (no stub)."""
        node_def = {
            "id": "cond-empty",
            "type": ModelAgentFlowTypesModel.CONDITIONAL,
            "data": {"condition": ""},
        }
        with pytest.raises(ValidationError):
            create_node(node_def, load_chat=None)


class TestCreateNodeInnerRecursive:
    """Test create_node() with inner node type."""

    def test_create_node_inner_builds_inner_graph(self):
        """Inner node stores flow for later build()."""
        inner_flow = {
            "schema_version": 2,
            "type": "graph",
            "nodes": [
                {"id": "inner-ui", "type": ModelAgentFlowTypesModel.USER_INPUT},
                {"id": "inner-end", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [{"id": "e1", "source": "inner-ui", "target": "inner-end", "sourceHandle": "message", "targetHandle": "input"}],
        }
        node_def = {
            "id": "inner-1",
            "type": ModelAgentFlowTypesModel.INNER,
            "data": {"forward_streams": True, "flow": inner_flow},
        }
        node = create_node(node_def, load_chat=None)
        assert isinstance(node, NodeInner)
        # The flow should be stored (build() will process it later)
        assert node.flow is not None
        assert node.flow["nodes"] == inner_flow["nodes"]


class TestCreateNodeDebugFlag:
    """Test create_node() propagates debug flag."""

    def test_create_node_debug_flag_propagated(self):
        """debug=True is passed to all nodes."""
        node_def = {
            "id": "txt-1",
            "type": ModelAgentFlowTypesModel.TEXT,
            "data": {"text": "hello"},
        }
        node = create_node(node_def, load_chat=None, debug=True)
        assert node.debug is True

    def test_create_node_debug_false_by_default(self):
        """debug defaults to False."""
        node_def = {
            "id": "txt-1",
            "type": ModelAgentFlowTypesModel.TEXT,
            "data": {"text": "hello"},
        }
        node = create_node(node_def, load_chat=None)
        assert node.debug is False

    def test_create_node_debug_propagates_to_conditional(self):
        """debug=True propagates to conditional nodes."""
        node_def = {
            "id": "cond-1",
            "type": ModelAgentFlowTypesModel.CONDITIONAL,
            "data": {"condition": "{{ value }}"},
        }
        node = create_node(node_def, load_chat=None, debug=True)
        assert node.debug is True

    def test_create_node_debug_propagates_to_loop(self):
        """debug=True propagates to loop nodes."""
        node_def = {
            "id": "loop-1",
            "type": ModelAgentFlowTypesModel.LOOP,
            "data": {},
        }
        node = create_node(node_def, load_chat=None, debug=True)
        assert node.debug is True


class TestCreateNodeHandles:
    """Test create_node() handle configuration."""

    def test_create_node_parser_custom_output_handle(self):
        """Parser node respects custom output handle."""
        node_def = {
            "id": "parser-1",
            "type": ModelAgentFlowTypesModel.PARSER,
            "data": {
                "text": "hello",
                "handles": {"output": "custom_output"},
            },
        }
        node = create_node(node_def, load_chat=None)
        assert node.OUTPUT_HANDLE == "custom_output"

    def test_create_node_loop_custom_handles(self):
        """Loop node respects custom handle configuration."""
        node_def = {
            "id": "loop-1",
            "type": ModelAgentFlowTypesModel.LOOP,
            "data": {
                "handles": {
                    "input_list": "custom_list",
                    "output_item": "custom_item",
                },
            },
        }
        node = create_node(node_def, load_chat=None)
        assert node.INPUT_HANDLE_LIST == "custom_list"
        assert node.OUTPUT_HANDLE_ITEM == "custom_item"

    def test_create_node_conditional_custom_handles(self):
        """Conditional node respects custom handle configuration."""
        node_def = {
            "id": "cond-1",
            "type": ModelAgentFlowTypesModel.CONDITIONAL,
            "data": {
                "condition": "{{ value }}",
                "handles": {"input": "custom_input"},
            },
        }
        node = create_node(node_def, load_chat=None)
        assert node.INPUT_HANDLE_CTX == "custom_input"


class TestCreateNodeEnvResolution:
    """Tests env placeholder handling during client node creation."""

    def test_create_client_resolves_env_placeholders_before_magicllm(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "resolved-openai-key")
        captured = {}

        def fake_magic_llm(**kwargs):
            captured.update(kwargs)
            return object()

        node_def = {
            "id": "client-env",
            "type": ModelAgentFlowTypesModel.CLIENT,
            "data": {
                "engine": "openai",
                "model": "gpt-4o-mini",
                "api_info": {
                    "api_key": "{{env.OPENAI_API_KEY}}",
                    "base_url": "https://api.openai.com/v1",
                },
            },
        }

        with patch("magic_agents.node_system.NodeClientLLM.MagicLLM", side_effect=fake_magic_llm):
            node = create_node(node_def, load_chat=None)

        assert isinstance(node, NodeClientLLM)
        assert captured["api_key"] == "resolved-openai-key"
        assert captured["private_key"] == "resolved-openai-key"
