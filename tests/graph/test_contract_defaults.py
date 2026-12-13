"""Default v2 graph wiring and internal port classification."""
import pytest

from magic_agents.spec import GraphValidationError
from magic_agents.agt_flow import build
from magic_agents.util.handle_registry import is_valid_target_handle, is_valid_source_handle


class TestGraphExecution:
    """The canonical ports lower to working internal handles."""

    def test_minimal_graph_builds(self):
        """
        Minimal graph (input → end) must build correctly.
        """
        graph_json = {
            'schema_version': 2,
            'nodes': [
                {'id': 'input', 'type': 'user_input', 'data': {}},
                {'id': 'end', 'type': 'end', 'data': {}},
            ],
            'edges': [
                {'source': 'input', 'target': 'end', 'sourceHandle': 'message', 'targetHandle': 'input'},
            ]
        }

        graph = build(graph_json, message="test")

        assert graph is not None
        assert len(graph.nodes) >= 2
        assert len(graph.edges) >= 1

    def test_graph_without_edge_ids_builds(self):
        """
        The runtime supplies missing edge identifiers.
        """
        graph_json = {
            'schema_version': 2,
            'nodes': [
                {'id': 'input', 'type': 'user_input', 'data': {}},
                {'id': 'text', 'type': 'text', 'data': {'text': 'hello'}},
                {'id': 'end', 'type': 'end', 'data': {}},
            ],
            'edges': [
                {'source': 'input', 'target': 'text', 'sourceHandle': 'message', 'targetHandle': 'input'},
                {'source': 'text', 'target': 'end', 'sourceHandle': 'text', 'targetHandle': 'input'},
            ]
        }

        graph = build(graph_json, message="test")

        assert graph is not None
        # Should have contract report attached (default mode)
        assert graph.contract_report is not None

    def test_graph_with_canonical_handles_builds(self):
        """
        Graph with canonical handles must build correctly.
        """
        graph_json = {
            'schema_version': 2,
            'nodes': [
                {'id': 'input', 'type': 'user_input', 'data': {}},
                {'id': 'client', 'type': 'client', 'data': {'engine': 'openai', 'model': 'scripted'}},
                {'id': 'llm', 'type': 'llm', 'data': {}},
                {'id': 'end', 'type': 'end', 'data': {}},
            ],
            'edges': [
                {'id': 'model', 'source': 'client', 'target': 'llm', 'sourceHandle': 'client', 'targetHandle': 'client'},
                {'id': 'e1', 'source': 'input', 'target': 'llm', 'sourceHandle': 'message', 'targetHandle': 'message'},
                {'id': 'e2', 'source': 'llm', 'target': 'end', 'sourceHandle': 'content', 'targetHandle': 'input'},
            ]
        }

        graph = build(graph_json, message="test")

        assert graph is not None
        assert len(graph.nodes) >= 3
        assert graph.contract_report is not None

    def test_graph_without_contract_config_uses_defaults(self):
        """
        V2 graphs always receive a strict validation report.
        """
        graph_json = {
            'schema_version': 2,
            'nodes': [
                {'id': 'input', 'type': 'user_input', 'data': {}},
                {'id': 'end', 'type': 'end', 'data': {}},
            ],
            'edges': [
                {'source': 'input', 'target': 'end', 'sourceHandle': 'message', 'targetHandle': 'input'},
            ]
            # No contract_config field
        }

        graph = build(graph_json, message="test")

        assert graph.contract_report.mode == "strict"
        assert graph.contract_report is not None

    def test_complex_graph_with_multiple_node_types(self):
        """
        Complex graph with LLM, Parser, Text, Conditional must build.
        """
        graph_json = {
            'schema_version': 2,
            'nodes': [
                {'id': 'input', 'type': 'user_input', 'data': {}},
                {'id': 'client', 'type': 'client', 'data': {'engine': 'openai', 'model': 'scripted'}},
                {'id': 'llm', 'type': 'llm', 'data': {}},
                {'id': 'parser', 'type': 'parser', 'data': {'text': '{{ handle_parser_input }}'}},
                {'id': 'text', 'type': 'text', 'data': {'text': 'result'}},
                {'id': 'end', 'type': 'end', 'data': {}},
            ],
            'edges': [
                {'id': 'model', 'source': 'client', 'target': 'llm', 'sourceHandle': 'client', 'targetHandle': 'client'},
                {'id': 'e1', 'source': 'input', 'target': 'llm', 'sourceHandle': 'message', 'targetHandle': 'message'},
                {'id': 'e2', 'source': 'llm', 'target': 'parser', 'sourceHandle': 'content', 'targetHandle': 'handle_parser_input'},
                {'id': 'e3', 'source': 'parser', 'target': 'text', 'sourceHandle': 'text', 'targetHandle': 'input'},
                {'id': 'e4', 'source': 'text', 'target': 'end', 'sourceHandle': 'text', 'targetHandle': 'input'},
            ]
        }

        graph = build(graph_json, message="test")

        assert graph is not None
        assert len(graph.nodes) >= 5


class TestHandleOnlyEdgesWork:
    """Tests that handle-only edges (no ports) still function."""

    def test_graph_with_only_handles_builds(self):
        """
        Graph with only handles (no ports anywhere) must build.
        """
        graph_json = {
            'schema_version': 2,
            'nodes': [
                {'id': 'input', 'type': 'user_input', 'data': {}},
                {'id': 'client', 'type': 'client', 'data': {'engine': 'openai', 'model': 'scripted'}},
                {'id': 'llm', 'type': 'llm', 'data': {}},
                {'id': 'end', 'type': 'end', 'data': {}},
            ],
            'edges': [
                {'id': 'model', 'source': 'client', 'target': 'llm', 'sourceHandle': 'client', 'targetHandle': 'client'},
                {'id': 'e1', 'source': 'input', 'target': 'llm', 'sourceHandle': 'message', 'targetHandle': 'message'},
                {'id': 'e2', 'source': 'llm', 'target': 'end', 'sourceHandle': 'content', 'targetHandle': 'input'},
            ]
            # No sourcePort/targetPort anywhere
        }

        graph = build(graph_json, message="test")

        assert graph is not None

        # All edges have None ports
        for edge in graph.edges:
            assert edge.sourcePort is None
            assert edge.targetPort is None


class TestHandleResolution:
    """Classify known handles and reject unknown inputs."""

    @pytest.mark.parametrize(("handle", "node_type", "reason"), [
        ("handle_user_message", "llm", "Canonical input handle"),
        ("handle-client-provider", "llm", "Canonical input handle"),
        ("handle_flow_input", "text", "Canonical input handle"),
        ("variable", "parser", "Port family member"),
        ("handle-tool-definition-0", "llm", "Dynamic pattern handle"),
        ("handle-tool-definition-5", "llm", "Dynamic pattern handle"),
    ])
    def test_known_target_handles_are_classified(self, handle, node_type, reason):
        assert is_valid_target_handle(handle, node_type) == (True, reason)

    @pytest.mark.parametrize("handle", ["some_random_handle_xyz", "handle_tool_definition-0"])
    def test_unknown_target_handles_fail(self, handle):
        is_valid, reason = is_valid_target_handle(handle, "llm")
        assert not is_valid and handle in reason

    @pytest.mark.parametrize(("handle", "node_type"), [
        ("handle_generated_content", "llm"),
        ("handle_text_output", "text"),
        ("handle_parser_output", "parser"),
    ])
    def test_canonical_source_handles_are_valid(self, handle, node_type):
        is_valid, reason = is_valid_source_handle(handle, node_type)
        assert is_valid and "Opaque" not in reason


def test_authored_graph_cannot_disable_validation():
    graph = {'schema_version': 2, 'nodes': [{'id': 'input', 'type': 'user_input'}],
             'edges': [], 'contract_config': {'mode': 'off'}}
    with pytest.raises(GraphValidationError, match="UNKNOWN_GRAPH_FIELD.*contract_config"):
        build(graph, message="test")
