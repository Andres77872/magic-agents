"""
Unit tests for the build() function in agt_flow.py.

Tests cover:
- Flat structure building
- Nested content wrapper rejection
- Message injection into USER_INPUT and CHAT nodes
- Void sentinel node creation
- END node auto-edge creation
- Validation error preservation
- Inner graph recursive build
"""
import pytest
from unittest.mock import patch

from magic_agents.spec import GraphValidationError
from magic_agents.agt_flow import build
from magic_agents.models.factory.Nodes import ModelAgentFlowTypesModel
from magic_agents.models.factory.AgentFlowModel import AgentFlowModel
from magic_agents.node_system import NodeUserInput, NodeVoid, NodeInner
from magic_agents.util.const import HANDLE_VOID


class TestBuildFlatStructure:
    """Test build() with flat JSON structure."""

    def test_build_flat_structure_returns_agent_flow_model(self):
        """build() returns an AgentFlowModel with correct node count."""
        agt = {
            "schema_version": 2,
            "type": "graph",
            "nodes": [
                {"id": "ui", "type": ModelAgentFlowTypesModel.USER_INPUT},
                {"id": "end", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [
                {"id": "e1", "source": "ui", "target": "end", "sourceHandle": "message", "targetHandle": "input"},
            ],
        }
        result = build(agt, message="hello", load_chat=None)
        assert isinstance(result, AgentFlowModel)
        # Should have 3 nodes: user_input, end, + void sentinel
        assert len(result.nodes) == 3

    def test_build_flat_structure_preserves_graph_type(self):
        """build() preserves the graph type from input."""
        agt = {
            "schema_version": 2,
            "type": "chat",
            "nodes": [
                {"id": "ui", "type": ModelAgentFlowTypesModel.USER_INPUT},
                {"id": "end", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [{"id": "e1", "source": "ui", "target": "end", "sourceHandle": "message", "targetHandle": "input"}],
        }
        result = build(agt, message="hello", load_chat=None)
        assert result.type == "chat"

    def test_build_flat_structure_with_text_node(self):
        """build() handles text nodes in flat structure."""
        agt = {
            "schema_version": 2,
            "type": "graph",
            "nodes": [
                {"id": "ui", "type": ModelAgentFlowTypesModel.USER_INPUT},
                {"id": "txt", "type": ModelAgentFlowTypesModel.TEXT,
                 "data": {"text": "Hello {{ handle_parser_input }}"}},
                {"id": "end", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [
                {"id": "e1", "source": "ui", "target": "txt",
                 "sourceHandle": "message", "targetHandle": "input"},
                {"id": "e2", "source": "txt", "target": "end", "sourceHandle": "text", "targetHandle": "input"},
            ],
        }
        result = build(agt, message="test", load_chat=None)
        assert len(result.nodes) == 4  # ui, txt, end, void
        txt_node = result.nodes.get("txt")
        assert txt_node is not None
        assert txt_node.__class__.__name__ == "NodeText"


class TestBuildDocumentFormat:
    @pytest.mark.parametrize("wrapper, code", [
        ({}, "SCHEMA_VERSION"),
        ({"schema_version": 1}, "SCHEMA_VERSION"),
        ({"schema_version": 2, "nodes": [], "edges": []}, "UNKNOWN_GRAPH_FIELD"),
    ])
    def test_content_wrapper_cannot_bypass_flat_document_validation(self, wrapper, code):
        graph = {"schema_version": 2, "nodes": [{"id": "ui", "type": "user_input"}], "edges": []}
        with pytest.raises(GraphValidationError, match=code):
            build({**wrapper, "content": graph}, message="hello")

    def test_build_resolves_env_placeholders_without_touching_runtime_templates(self, monkeypatch):
        """build() resolves {{env.*}} while preserving runtime placeholders."""
        monkeypatch.setenv("OPENAI_API_KEY", "resolved-openai-key")

        agt = {
            "schema_version": 2,
            "type": "graph",
            "nodes": [
                {"id": "ui", "type": ModelAgentFlowTypesModel.USER_INPUT},
                {
                    "id": "client",
                    "type": ModelAgentFlowTypesModel.CLIENT,
                    "data": {
                        "engine": "openai",
                        "model": "gpt-4o-mini",
                        "api_info": {
                            "api_key": "{{env.OPENAI_API_KEY}}",
                            "base_url": "https://api.openai.com/v1",
                        },
                    },
                },
                {
                    "id": "txt",
                    "type": ModelAgentFlowTypesModel.TEXT,
                    "data": {"text": "Hello {{ handle_parser_input }}"},
                },
                {"id": "end", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [
                {"id": "e1", "source": "ui", "target": "txt", "sourceHandle": "message", "targetHandle": "input"},
                {"id": "e2", "source": "txt", "target": "end", "sourceHandle": "text", "targetHandle": "input"},
            ],
        }

        with patch("magic_agents.node_system.NodeClientLLM.MagicLLM", return_value=object()):
            result = build(agt, message="hello", load_chat=None)

        client_node = result.nodes.get("client")
        text_node = result.nodes.get("txt")

        assert client_node is not None
        assert client_node.client is not None
        assert text_node is not None
        assert text_node._text == "Hello {{ handle_parser_input }}"


    def test_build_never_resolves_env_placeholders_outside_connection_settings(self, monkeypatch):
        """Text, prompts and constants must not expose the server environment."""
        monkeypatch.setenv("SECRET_FOR_TEST", "server-secret")

        agt = {
            "schema_version": 2,
            "type": "graph",
            "nodes": [
                {"id": "ui", "type": ModelAgentFlowTypesModel.USER_INPUT},
                {"id": "txt", "type": ModelAgentFlowTypesModel.TEXT, "data": {"text": "{{env.SECRET_FOR_TEST}}"}},
                {
                    "id": "const",
                    "type": ModelAgentFlowTypesModel.CONSTANT,
                    "data": {"value": "{{env.SECRET_FOR_TEST}}", "value_type": "str"},
                },
                {"id": "end", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [
                {"id": "e1", "source": "ui", "target": "txt", "sourceHandle": "message", "targetHandle": "input"},
                {"id": "e2", "source": "txt", "target": "end", "sourceHandle": "text", "targetHandle": "input"},
            ],
        }

        result = build(agt, message="hello", load_chat=None)

        assert result.nodes["txt"]._text == "{{env.SECRET_FOR_TEST}}"
        assert "server-secret" not in repr(vars(result.nodes["const"]))

    def test_build_resolves_env_placeholders_in_mcp_connection_settings(self, monkeypatch):
        """MCP server URLs and headers may reference platform secrets."""
        monkeypatch.setenv("MCP_TOKEN_FOR_TEST", "mcp-token")
        agt = {
            "schema_version": 2,
            "type": "graph",
            "nodes": [
                {"id": "ui", "type": ModelAgentFlowTypesModel.USER_INPUT},
                {
                    "id": "mcp",
                    "type": ModelAgentFlowTypesModel.MCP,
                    "data": {"servers": [{
                        "transport": "http",
                        "url": "https://mcp.example.com/mcp",
                        "headers": {"Authorization": "Bearer {{env.MCP_TOKEN_FOR_TEST}}"},
                    }]},
                },
                {"id": "end", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [{"id": "e1", "source": "ui", "target": "end", "sourceHandle": "message", "targetHandle": "input"}],
        }

        result = build(agt, message="hello", load_chat=None)

        server = result.nodes["mcp"]._config.servers[0]
        assert server.headers == {"Authorization": "Bearer mcp-token"}
        # The caller's graph definition is left untouched.
        assert agt["nodes"][1]["data"]["servers"][0]["headers"]["Authorization"] == "Bearer {{env.MCP_TOKEN_FOR_TEST}}"


    def test_build_rejects_renamed_end_output(self):
        """The END output has one public name."""
        agt = {
            "schema_version": 2,
            "type": "graph",
            "nodes": [
                {"id": "ui", "type": ModelAgentFlowTypesModel.USER_INPUT},
                {"id": "end", "type": ModelAgentFlowTypesModel.END, "data": {"handles": {"output": "done"}}},
            ],
            "edges": [{"id": "e1", "source": "ui", "target": "end", "sourceHandle": "message", "targetHandle": "input"}],
        }

        with pytest.raises(GraphValidationError, match="UNKNOWN_DATA_FIELD.*handles"):
            build(agt, message="hello")


class TestBuildMessageInjection:
    """Test build() injects message into appropriate nodes."""

    def test_build_injects_message_into_user_input(self):
        """USER_INPUT node data has 'text' = message."""
        agt = {
            "schema_version": 2,
            "type": "graph",
            "nodes": [
                {"id": "ui", "type": ModelAgentFlowTypesModel.USER_INPUT},
                {"id": "end", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [{"id": "e1", "source": "ui", "target": "end", "sourceHandle": "message", "targetHandle": "input"}],
        }
        result = build(agt, message="test message", load_chat=None)
        ui_node = result.nodes.get("ui")
        assert ui_node is not None
        assert isinstance(ui_node, NodeUserInput)
        # Message is stored in _text (set via UserInputNodeModel)
        assert ui_node._text == "test message"

    @pytest.mark.asyncio
    async def test_build_gives_history_to_chat_nodes_only(self):
        """``history_messages`` becomes the Chat base; an llm without a chat gets none (MA-04)."""
        history = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "reply"}]
        agt = {
            "schema_version": 2,
            "type": "graph",
            "nodes": [
                {"id": "client", "type": "client", "data": {"engine": "openai", "model": "scripted"}},
                {"id": "ui", "type": ModelAgentFlowTypesModel.USER_INPUT},
                {"id": "chat", "type": ModelAgentFlowTypesModel.CHAT, "data": {"messages_append_mode": True}},
                {"id": "llm", "type": ModelAgentFlowTypesModel.LLM},
                {"id": "end", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [
                {"id": "model", "source": "client", "target": "llm", "sourceHandle": "client", "targetHandle": "client"},
                {"id": "e1", "source": "ui", "target": "chat",
                 "sourceHandle": "message", "targetHandle": "message"},
                {"id": "e2", "source": "chat", "target": "end", "sourceHandle": "chat", "targetHandle": "input"},
            ],
        }
        result = build(agt, message="now", load_chat=None, history_messages=history)
        chat_node = result.nodes["chat"]
        chat_node.inputs["handle_user_message"] = "now"

        events = [event async for event in chat_node.process(None)]

        chat = next(e["content"]["content"] for e in events if e["type"] == chat_node.OUTPUT_HANDLE)
        assert [m["content"] for m in chat.messages] == ["earlier", "reply", "now"]
        assert result.nodes["llm"]._history_messages == []
        assert history == [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "reply"}]

    def test_build_injects_images_into_user_input(self):
        """USER_INPUT node receives images list."""
        agt = {
            "schema_version": 2,
            "type": "graph",
            "nodes": [
                {"id": "ui", "type": ModelAgentFlowTypesModel.USER_INPUT},
                {"id": "end", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [{"id": "e1", "source": "ui", "target": "end", "sourceHandle": "message", "targetHandle": "input"}],
        }
        images = ["img1.png", "img2.png"]
        result = build(agt, message="test", images=images, load_chat=None)
        ui_node = result.nodes.get("ui")
        assert ui_node is not None
        assert ui_node.images == images


class TestBuildVoidSentinelNode:
    """Test build() creates void sentinel node."""

    def test_build_creates_void_sentinel_node(self):
        """Graph has one extra void node."""
        agt = {
            "schema_version": 2,
            "type": "graph",
            "nodes": [
                {"id": "ui", "type": ModelAgentFlowTypesModel.USER_INPUT},
                {"id": "end", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [{"id": "e1", "source": "ui", "target": "end", "sourceHandle": "message", "targetHandle": "input"}],
        }
        result = build(agt, message="hello", load_chat=None)
        # 2 user nodes + 1 void = 3
        assert len(result.nodes) == 3
        # Find the dedicated silent void sink.
        void_nodes = [
            nid for nid, n in result.nodes.items()
            if isinstance(n, NodeVoid)
        ]
        assert len(void_nodes) == 1

    def test_build_auto_connects_end_nodes_to_void(self):
        """END nodes get auto-edge to void sentinel."""
        agt = {
            "schema_version": 2,
            "type": "graph",
            "nodes": [
                {"id": "ui", "type": ModelAgentFlowTypesModel.USER_INPUT},
                {"id": "end1", "type": ModelAgentFlowTypesModel.END},
                {"id": "end2", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [
                {"id": "e1", "source": "ui", "target": "end1", "sourceHandle": "message", "targetHandle": "input"},
                {"id": "e2", "source": "ui", "target": "end2", "sourceHandle": "message", "targetHandle": "input"},
            ],
        }
        result = build(agt, message="hello", load_chat=None)
        # 3 user nodes + 1 void = 4
        assert len(result.nodes) == 4
        # Both END nodes should have auto-edges to void
        void_id = [
            nid for nid, n in result.nodes.items()
            if isinstance(n, NodeVoid)
        ][0]
        end_edges = [e for e in result.edges if e.source in ("end1", "end2")]
        void_edges = [e for e in end_edges if e.target == void_id]
        assert len(void_edges) == 2
        # Like every other void edge; a None handle becomes void.inputs[None].
        assert all(e.targetHandle == HANDLE_VOID for e in void_edges)

    def test_build_edges_must_specify_a_target_port(self):
        agt = {
            "schema_version": 2,
            "nodes": [{"id": "ui", "type": "user_input"}, {"id": "end", "type": "end"}],
            "edges": [{"id": "e1", "source": "ui", "target": "end", "sourceHandle": "message"}],
        }
        with pytest.raises(GraphValidationError, match="UNKNOWN_PORT.*targetHandle"):
            build(agt, message="hello")


class TestBuildValidationErrors:
    """Test build() preserves validation errors."""

    def test_build_preserves_validation_errors(self):
        """Invalid graph has _validation_errors populated."""
        agt = {
            "schema_version": 2,
            "type": "graph",
            "nodes": [
                # Missing USER_INPUT node — should fail validation
                {"id": "txt", "type": ModelAgentFlowTypesModel.TEXT,
                 "data": {"text": "hello"}},
                {"id": "end", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [{"id": "e1", "source": "txt", "target": "end", "sourceHandle": "text", "targetHandle": "input"}],
        }
        result = build(agt, message="hello", load_chat=None)
        assert result._validation_errors is not None
        assert len(result._validation_errors) > 0
        assert any("USER_INPUT" in e.get("error_message", "")
                   for e in result._validation_errors)

    def test_build_valid_graph_has_no_validation_errors(self):
        """Valid graph has no validation errors."""
        agt = {
            "schema_version": 2,
            "type": "graph",
            "nodes": [
                {"id": "ui", "type": ModelAgentFlowTypesModel.USER_INPUT},
                {"id": "end", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [{"id": "e1", "source": "ui", "target": "end", "sourceHandle": "message", "targetHandle": "input"}],
        }
        result = build(agt, message="hello", load_chat=None)
        assert result._validation_errors is None


class TestBuildInnerGraph:
    """Test build() recursively builds inner graphs."""

    def test_build_inner_graph_recursive(self):
        """Inner node's inner_graph is built recursively."""
        inner_flow = {
            "schema_version": 2,
            "type": "graph",
            "nodes": [
                {"id": "inner-ui", "type": ModelAgentFlowTypesModel.USER_INPUT},
                {"id": "inner-end", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [{"id": "e1", "source": "inner-ui", "target": "inner-end", "sourceHandle": "message", "targetHandle": "input"}],
        }
        agt = {
            "schema_version": 2,
            "type": "graph",
            "nodes": [
                {"id": "ui", "type": ModelAgentFlowTypesModel.USER_INPUT},
                {"id": "inner", "type": ModelAgentFlowTypesModel.INNER,
                 "data": {"forward_streams": True, "flow": inner_flow}},
                {"id": "end", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [
                {"id": "e1", "source": "ui", "target": "inner",
                 "sourceHandle": "message", "targetHandle": "input"},
                {"id": "e2", "source": "inner", "target": "end", "sourceHandle": "content", "targetHandle": "input"},
            ],
        }
        result = build(agt, message="hello", load_chat=None)
        inner_node = result.nodes.get("inner")
        assert inner_node is not None
        assert isinstance(inner_node, NodeInner)
        assert inner_node.inner_graph is not None
        assert isinstance(inner_node.inner_graph, AgentFlowModel)
        # Inner graph should have its own nodes built
        assert "inner-ui" in inner_node.inner_graph.nodes
        assert "inner-end" in inner_node.inner_graph.nodes

    def test_build_debug_flag_propagates_to_nodes(self):
        """debug=True is passed to all nodes."""
        agt = {
            "schema_version": 2,
            "type": "graph",
            "debug": True,
            "nodes": [
                {"id": "ui", "type": ModelAgentFlowTypesModel.USER_INPUT},
                {"id": "txt", "type": ModelAgentFlowTypesModel.TEXT,
                 "data": {"text": "hello"}},
                {"id": "end", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [
                {"id": "e1", "source": "ui", "target": "txt", "sourceHandle": "message", "targetHandle": "input"},
                {"id": "e2", "source": "txt", "target": "end", "sourceHandle": "text", "targetHandle": "input"},
            ],
        }
        result = build(agt, message="hello", load_chat=None)
        for node_id, node in result.nodes.items():
            assert node.debug is True, f"Node {node_id} should have debug=True"


class TestBuildEdgeConnectivityValidation:
    """Test that build() catches edge connectivity errors at build time."""

    @pytest.mark.parametrize("source, target, port, code", [
        ("nonexistent", "end", "message", "EDGE_UNKNOWN_NODE"),
        ("input", "nonexistent", "message", "EDGE_UNKNOWN_NODE"),
        ("text", "text", "text", "SELF_LOOP"),
    ])
    def test_invalid_edge_fails_at_build(self, source, target, port, code):
        agt = {
            "schema_version": 2,
            "nodes": [{"id": "input", "type": "user_input"}, {"id": "text", "type": "text"},
                      {"id": "end", "type": "end"}],
            "edges": [{"id": "e0", "source": source, "target": target,
                       "sourceHandle": port, "targetHandle": "input"}],
        }
        with pytest.raises(GraphValidationError, match=code) as exc:
            build(agt, message="test")
        assert exc.value.errors[0]["edge_id"] == "e0"

    def test_build_valid_graph_no_connectivity_errors(self):
        """build() has no connectivity errors for valid graph."""
        agt = {
            "schema_version": 2,
            "type": "graph",
            "nodes": [
                {"id": "input", "type": ModelAgentFlowTypesModel.USER_INPUT},
                {"id": "text", "type": ModelAgentFlowTypesModel.TEXT, "data": {"text": "hello"}},
                {"id": "end", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [
                {"id": "e0", "source": "input", "target": "text",
                 "sourceHandle": "message", "targetHandle": "input"},
                {"id": "e1", "source": "text", "target": "end",
                 "sourceHandle": "text", "targetHandle": "input"},
            ],
        }
        result = build(agt, message="test", load_chat=None)
        errors = result._validation_errors or []
        conn_errors = [
            e for e in errors
            if e.get("error_type") in ("InvalidEdgeSource", "InvalidEdgeTarget", "SelfLoopEdge")
        ]
        assert len(conn_errors) == 0


class TestBuildValidationFailFast:
    """Test that blocking validation errors prevent runtime execution."""

    @pytest.mark.asyncio
    async def test_missing_user_input_fails_fast_no_hang(self):
        """Graph with no USER_INPUT node yields errors and returns immediately, no hang."""
        from magic_agents import run_agent
        import asyncio

        agt = {
            "schema_version": 2,
            "type": "graph",
            "debug": True,
            "nodes": [
                {"id": "txt", "type": ModelAgentFlowTypesModel.TEXT, "data": {"text": "hello"}},
                {"id": "end", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [
                {"id": "e0", "source": "txt", "target": "end",
                 "sourceHandle": "text", "targetHandle": "input"},
            ],
        }
        result = build(agt, message="test", load_chat=None)
        assert result._validation_errors is not None
        assert any("USER_INPUT" in e.get("error_message", "") for e in result._validation_errors)

        # Run the agent — it should yield the validation error and return quickly
        # (not hang waiting for nodes that can never execute)
        start = asyncio.get_event_loop().time()
        events = []
        async with asyncio.timeout(10.0):
            async for item in run_agent(result):
                events.append(item)
        elapsed = asyncio.get_event_loop().time() - start

        # Should complete in under 1 second (fail-fast, not hang)
        # The 10 s guard above catches a hang; this only proves it failed fast.
        assert elapsed < 5.0, f"Should fail fast, took {elapsed:.2f}s"

        # Should have yielded the validation error as a debug event
        error_events = [
            e for e in events
            if e.get("type") == "debug"
            and e.get("content", {}).get("error_type") == "GraphValidationError"
        ]
        assert len(error_events) > 0, "Should have yielded validation error as debug event"

        # Should NOT have a debug_summary (execution was aborted before nodes ran)
        summary_events = [e for e in events if e.get("type") == "debug_summary"]
        assert len(summary_events) == 0, "Should not produce debug_summary when execution aborted"

    @pytest.mark.asyncio
    async def test_self_loop_blocks_before_runtime(self):
        """A self-loop cannot be dropped silently, even alongside valid edges."""
        agt = {
            "schema_version": 2,
            "type": "graph",
            "debug": True,
            "nodes": [
                {"id": "input", "type": ModelAgentFlowTypesModel.USER_INPUT},
                {"id": "node-a", "type": ModelAgentFlowTypesModel.TEXT,
                 "data": {"text": "hello"}},
                {"id": "end", "type": ModelAgentFlowTypesModel.END},
            ],
            "edges": [
                {"id": "e0", "source": "input", "target": "node-a",
                 "sourceHandle": "message", "targetHandle": "input"},
                {"id": "e-self", "source": "node-a", "target": "node-a",
                 "sourceHandle": "text", "targetHandle": "input"},
                {"id": "e1", "source": "node-a", "target": "end",
                 "sourceHandle": "text", "targetHandle": "input"},
            ],
        }
        with pytest.raises(GraphValidationError, match="SELF_LOOP.*e-self"):
            build(agt, message="test")
