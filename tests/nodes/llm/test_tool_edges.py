"""
Integration tests for the full tool path:
  graph build → propagation → NodeLLM._collect_tools

Tests cover:
- Slice 4: End-to-end tool_mode fetch → LLM tool collection
- Slice 5: Custom fetch output handle propagation
- Slice 6: Multiple tool inputs to single LLM node
"""
import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from magic_agents.agt_flow import build
from magic_agents.execution.event_dispatcher import GraphEventDispatcher
from magic_agents.models.factory.EdgeNodeModel import EdgeNodeModel
from magic_agents.models.factory.Nodes import ModelAgentFlowTypesModel
from magic_agents.node_system.NodeFetch import FetchToolCallable
from magic_agents.node_system.NodeLLM import NodeLLM
from magic_agents.node_system.NodeTool import NodeTool


def _make_mock_llm_node(node_id: str = "llm-1"):
    """Create a minimal mock LLM node with inputs dict."""
    class MockLLM:
        def __init__(self):
            self.node_id = node_id
            self.inputs = {}
            self.outputs = {}
            self._response = None
            self.generated = ""
            self.INPUT_TOOL_PREFIX = NodeLLM.DEFAULT_INPUT_TOOL_PREFIX
        def _collect_tools(self):
            """Use the real _collect_tools logic."""
            return NodeLLM._collect_tools(self)
    return MockLLM()


def _make_mock_fetch_node(node_id: str = "fetch-1", tool_mode: bool = True,
                          output_handle: str = "handle_fetch_output"):
    """Create a minimal mock fetch node that yields a FetchToolCallable."""
    class MockFetch:
        def __init__(self):
            self.node_id = node_id
            self.inputs = {}
            self._response = None
            self.generated = ""
            self._tool_mode = tool_mode
            self._output_handle = output_handle
            self._outputs = {}
        @property
        def outputs(self):
            if self._tool_mode:
                callable_tool = FetchToolCallable(
                    url_template="https://api.example.com/search?q={{query}}",
                    tool_name="search_api",
                )
                return {self._output_handle: {"content": callable_tool}}
            return self._outputs
    return MockFetch()


def _node_tool_graph(two_tools: bool = False):
    nodes = [
        {"id": "input", "type": "user_input", "data": {}},
        {"id": "client", "type": "client", "data": {"model": "mock-model", "engine": "openai", "api_info": {"api_key": "test"}}},
        {"id": "tool-1", "type": "node_tool", "data": {"tool": {
            "type": "function",
            "function": {
                "name": "client_lookup",
                "description": "Ask the client to look up data.",
                "parameters": {"type": "object", "properties": {}},
            },
        }}},
        {"id": "llm-1", "type": "llm", "data": {"stream": False, "json_output": False}},
    ]
    edges = [
        {"id": "e-input", "source": "input", "target": "llm-1", "sourceHandle": "message", "targetHandle": "message"},
        {"id": "e-client", "source": "client", "target": "llm-1", "sourceHandle": "client", "targetHandle": "client"},
        {"id": "e-tool", "source": "tool-1", "target": "llm-1", "sourceHandle": "tool", "targetHandle": "tools"},
    ]
    if two_tools:
        nodes.append({"id": "tool-2", "type": "node_tool", "data": {"tool": {
            "type": "function",
            "function": {
                "name": "client_search",
                "description": "Ask the client to search data.",
                "parameters": {"type": "object", "properties": {}},
            },
        }}})
        edges.append({"id": "e-tool-2", "source": "tool-2", "target": "llm-1", "sourceHandle": "tool", "targetHandle": "tools"})
    return {"schema_version": 2, "nodes": nodes, "edges": edges}


class TestEndToEndToolCollection:
    """Slice 4: Full path from graph build to NodeLLM._collect_tools."""

    def test_propagation_populates_llm_inputs(self):
        """Dispatcher propagation correctly populates LLM node inputs from fetch output."""
        nodes = {"fetch-1": _make_mock_fetch_node(), "llm-1": _make_mock_llm_node()}
        edges = [
            EdgeNodeModel(
                id="e1", source="fetch-1", target="llm-1",
                sourceHandle="handle_fetch_output",
                targetHandle="handle-tool-definition-0"
            ),
        ]
        dispatcher = GraphEventDispatcher(nodes, edges)

        async def _test():
            outputs = nodes["fetch-1"].outputs
            await dispatcher.propagate_outputs("fetch-1", outputs)
            assert "handle-tool-definition-0" in nodes["llm-1"].inputs

        asyncio.run(_test())


class TestNodeToolGraphWiring:

    @pytest.mark.parametrize("bad_handle", ["wrong", "handle-tool-definition", None])
    def test_invalid_tool_output_is_refused_instead_of_rewritten(self, bad_handle):
        from magic_agents.spec import GraphValidationError
        graph = _node_tool_graph()
        graph["edges"][-1]["sourceHandle"] = bad_handle
        with pytest.raises(GraphValidationError, match="UNKNOWN_PORT"):
            build(graph, message="hello")

    def test_build_instantiates_node_tool(self):
        graph = build(_node_tool_graph(), message="hello")

        assert isinstance(graph.nodes["tool-1"], NodeTool)

    def test_multiple_node_tools_fan_into_one_llm(self):
        graph_data = _node_tool_graph(two_tools=True)
        built = build(graph_data, message="hello")
        tool_edges = [edge for edge in built.edges if edge.source.startswith("tool-")]
        assert [(edge.source, edge.sourceHandle, edge.targetHandle) for edge in tool_edges] == [
            ("tool-1", "handle-tool-definition", "handle-tool-definition-0"),
            ("tool-2", "handle-tool-definition", "handle-tool-definition-1"),
        ]


class TestCustomFetchOutputHandle:
    """Slice 5: Custom fetch output handle propagation."""

    def test_custom_output_handle_propagation(self):
        """Custom output handle propagates correctly through dispatcher."""
        class MockFetchCustom:
            def __init__(self):
                self.node_id = "fetch-1"
                self.inputs = {}
                self._response = None
                self.generated = ""
            @property
            def outputs(self):
                callable_tool = FetchToolCallable(
                    url_template="https://api.example.com/data",
                    tool_name="custom_fetch",
                )
                return {"handle-custom-fetch": {"content": callable_tool}}

        nodes = {"fetch-1": MockFetchCustom(), "llm-1": _make_mock_llm_node()}
        edges = [
            EdgeNodeModel(
                id="e1", source="fetch-1", target="llm-1",
                sourceHandle="handle-custom-fetch",
                targetHandle="handle-tool-definition-0"
            ),
        ]
        dispatcher = GraphEventDispatcher(nodes, edges)

        async def _test():
            outputs = nodes["fetch-1"].outputs
            await dispatcher.propagate_outputs("fetch-1", outputs)

            tools_schemas, tool_functions, _ = await nodes["llm-1"]._collect_tools()

            assert len(tools_schemas) == 1
            assert "custom_fetch" in tool_functions
            assert isinstance(tool_functions["custom_fetch"], FetchToolCallable)

        asyncio.run(_test())


class TestMultipleToolInputs:
    """Slice 6: Multiple tool inputs to single LLM node."""

    def test_multiple_tools_collected_by_llm(self):
        """After propagation, _collect_tools returns both tool schemas and callables."""
        class MockFetch1:
            def __init__(self):
                self.node_id = "fetch-1"
                self.inputs = {}
                self._response = None
                self.generated = ""
            @property
            def outputs(self):
                return {"handle_fetch_output": {"content": FetchToolCallable(
                    url_template="https://api.example.com/search?q={{query}}",
                    tool_name="search_api",
                )}}

        class MockFetch2:
            def __init__(self):
                self.node_id = "fetch-2"
                self.inputs = {}
                self._response = None
                self.generated = ""
            @property
            def outputs(self):
                return {"handle_fetch_output": {"content": FetchToolCallable(
                    url_template="https://api.example.com/weather?city={{city}}",
                    tool_name="weather_api",
                )}}

        nodes = {
            "fetch-1": MockFetch1(),
            "fetch-2": MockFetch2(),
            "llm-1": _make_mock_llm_node(),
        }
        edges = [
            EdgeNodeModel(
                id="e1", source="fetch-1", target="llm-1",
                sourceHandle="handle_fetch_output",
                targetHandle="handle-tool-definition-0"
            ),
            EdgeNodeModel(
                id="e2", source="fetch-2", target="llm-1",
                sourceHandle="handle_fetch_output",
                targetHandle="handle-tool-definition-1"
            ),
        ]
        dispatcher = GraphEventDispatcher(nodes, edges)

        async def _test():
            # Propagate both fetch outputs
            await dispatcher.propagate_outputs("fetch-1", nodes["fetch-1"].outputs)
            await dispatcher.propagate_outputs("fetch-2", nodes["fetch-2"].outputs)

            tools_schemas, tool_functions, _ = await nodes["llm-1"]._collect_tools()

            assert len(tools_schemas) == 2
            assert len(tool_functions) == 2
            assert "search_api" in tool_functions
            assert "weather_api" in tool_functions
            assert isinstance(tool_functions["search_api"], FetchToolCallable)
            assert isinstance(tool_functions["weather_api"], FetchToolCallable)

        asyncio.run(_test())

    def test_mixed_fetch_and_python_exec_tools(self):
        """A fetch tool and a python_exec tool both collected by the same LLM."""
        from magic_llm.util.python_executor import PythonExecutor

        class MockFetch:
            def __init__(self):
                self.node_id = "fetch-1"
                self.inputs = {}
                self._response = None
                self.generated = ""
            @property
            def outputs(self):
                return {"handle_fetch_output": {"content": FetchToolCallable(
                    url_template="https://api.example.com/search?q={{query}}",
                    tool_name="search_api",
                )}}

        class MockPythonExec:
            def __init__(self):
                self.node_id = "py-1"
                self.inputs = {}
                self._response = None
                self.generated = ""
                self.executor = PythonExecutor(safety_mode='subprocess')
            @property
            def outputs(self):
                return {"handle-tool-definition": {"content": self.executor}}

        nodes = {
            "fetch-1": MockFetch(),
            "py-1": MockPythonExec(),
            "llm-1": _make_mock_llm_node(),
        }
        edges = [
            EdgeNodeModel(
                id="e1", source="fetch-1", target="llm-1",
                sourceHandle="handle_fetch_output",
                targetHandle="handle-tool-definition-0"
            ),
            EdgeNodeModel(
                id="e2", source="py-1", target="llm-1",
                sourceHandle="handle-tool-definition",
                targetHandle="handle-tool-definition-1"
            ),
        ]
        dispatcher = GraphEventDispatcher(nodes, edges)

        async def _test():
            await dispatcher.propagate_outputs("fetch-1", nodes["fetch-1"].outputs)
            await dispatcher.propagate_outputs("py-1", nodes["py-1"].outputs)

            tools_schemas, tool_functions, _ = await nodes["llm-1"]._collect_tools()

            assert len(tools_schemas) == 2
            assert len(tool_functions) == 2
            assert "search_api" in tool_functions
            assert "execute_python" in tool_functions

        asyncio.run(_test())


class TestPythonExecToolWrapper:
    """Tests for PythonExecToolWrapper dual-param tool schema."""

    class FakeCodeRunner:
        def __init__(self):
            self.calls = []

        async def execute(self, code, handler):
            self.calls.append({"code": code, "handler": handler})
            if "handler['x'] * 2" in code:
                return {"result": handler["x"] * 2}
            return {"result": handler}

    def test_tool_schema_has_code_and_handler_params(self):
        """PythonExecToolWrapper.tool_schema contains both code and handler params."""
        from magic_agents.node_system.NodePythonExec import PythonExecToolWrapper
        wrapper = PythonExecToolWrapper(executor=MagicMock())

        schema = wrapper.tool_schema
        params = schema['function']['parameters']['properties']

        assert 'code' in params, "Schema must have 'code' parameter"
        assert params['code']['type'] == 'string'
        assert 'handler' in params, "Schema must have 'handler' parameter"
        assert params['handler']['type'] == 'object'

    def test_tool_schema_description_contains_run_handler(self):
        """Tool schema description references run(handler) contract."""
        from magic_agents.node_system.NodePythonExec import PythonExecToolWrapper
        wrapper = PythonExecToolWrapper(executor=MagicMock())

        description = wrapper.tool_schema['function']['description']
        assert 'run(handler)' in description

    @pytest.mark.asyncio
    async def test_call_with_code_legacy_path(self):
        """__call__(code='...') delegates to PythonExecutor (legacy path)."""
        from magic_agents.node_system.NodePythonExec import PythonExecToolWrapper

        executor = AsyncMock()
        executor.side_effect = lambda code="", **kw: f"executed: {code}"
        wrapper = PythonExecToolWrapper(executor=executor)

        await wrapper(code="print('hello')")

        executor.assert_called_once_with(code="print('hello')")

    @pytest.mark.asyncio
    async def test_call_with_handler_uses_code_runner(self):
        """__call__(handler={'x': 1}) uses CodeRunner for execution."""
        from magic_agents.node_system.NodePythonExec import PythonExecToolWrapper

        executor = MagicMock()
        code_runner = self.FakeCodeRunner()
        wrapper = PythonExecToolWrapper(
            executor=executor,
            code_runner=code_runner,
            node_code="def run(handler): return handler['x'] * 2",
        )

        result = await wrapper(handler={"x": 5})

        import json
        parsed = json.loads(result)
        assert parsed == {"result": 10}
        assert code_runner.calls == [{
            "code": "def run(handler): return handler['x'] * 2",
            "handler": {"x": 5},
        }]

    @pytest.mark.asyncio
    async def test_call_both_code_and_handler_prefers_handler(self):
        """When both code and handler provided, handler takes precedence and warning logged."""
        import importlib
        from magic_agents.node_system.NodePythonExec import PythonExecToolWrapper

        executor = MagicMock()
        code_runner = self.FakeCodeRunner()
        wrapper = PythonExecToolWrapper(
            executor=executor,
            code_runner=code_runner,
            node_id='test-node',
        )
        node_python_exec_module = importlib.import_module("magic_agents.node_system.NodePythonExec")

        with patch.object(node_python_exec_module, 'logger') as mock_logger:
            result = await wrapper(code="print('ignored')", handler={"value": "test"})

            # Warning should be logged
            mock_logger.warning.assert_called_once()
            assert 'preferring handler' in mock_logger.warning.call_args[0][0]

        import json
        parsed = json.loads(result)
        assert isinstance(parsed, dict)

    def test_tool_callable_property(self):
        """tool_callable property returns self for tool_functions registration."""
        from magic_agents.node_system.NodePythonExec import PythonExecToolWrapper
        wrapper = PythonExecToolWrapper(executor=MagicMock())
        assert wrapper.tool_callable is wrapper

    def test_name_property(self):
        """__name__ returns 'execute_python' for tool registration."""
        from magic_agents.node_system.NodePythonExec import PythonExecToolWrapper
        wrapper = PythonExecToolWrapper(executor=MagicMock())
        assert wrapper.__name__ == 'execute_python'


# ═══════════════════════════════════════════════════════════════════════
# Task 4.8: Two PythonExec nodes with distinct tool_name wired to same LLM
# ═══════════════════════════════════════════════════════════════════════

class TestTwoPythonExecNodesDistinctToolNames:
    """Two PythonExec nodes with different tool_name values wired to same LLM."""

    @pytest.mark.asyncio
    async def test_both_tools_callable_by_name(self):
        """Both tools callable by their respective names."""
        from magic_agents.node_system.NodePythonExec import PythonExecToolWrapper
        from unittest.mock import AsyncMock

        executor_a = AsyncMock()
        executor_a.side_effect = lambda code="", **kw: "analyze result"
        executor_b = AsyncMock()
        executor_b.side_effect = lambda code="", **kw: "execute result"

        wrapper_a = PythonExecToolWrapper(executor=executor_a, tool_name="analyze")
        wrapper_b = PythonExecToolWrapper(executor=executor_b, tool_name="execute")

        result_a = await wrapper_a(code="print(1)")
        result_b = await wrapper_b(code="print(2)")

        assert result_a is not None
        assert result_b is not None


# ═══════════════════════════════════════════════════════════════════════
# Task 4.9: PythonExec edge wiring with custom tool_name
# ═══════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("reverse", [False, True])
def test_tool_slots_follow_edge_order_per_consumer_without_rewriting_the_graph(reverse):
    from copy import deepcopy

    spec = _node_tool_graph(two_tools=True)
    spec["nodes"].append({"id": "llm-2", "type": "llm"})
    for edge in list(spec["edges"]):
        if edge["source"] != "tool-1":
            spec["edges"].append({**edge, "id": edge["id"] + "-second", "target": "llm-2"})
    if reverse:
        spec["edges"].reverse()
    original = deepcopy(spec)
    graph = build(spec, message="hello")
    assert spec == original
    slots = {edge.id: edge.targetHandle for edge in graph.edges if edge.source.startswith("tool-")}
    assert slots == {
        "e-tool": f"handle-tool-definition-{int(reverse)}",
        "e-tool-2": f"handle-tool-definition-{int(not reverse)}",
        "e-tool-2-second": "handle-tool-definition-0",
    }


@pytest.mark.parametrize("field, port", [
    ("sourceHandle", None), ("sourceHandle", "handle-tool-definition"),
    ("targetHandle", None), ("targetHandle", "handle-tool-definition-0"),
    ("targetHandle", "tools/0"),
])
def test_tool_edge_requires_explicit_public_ports(field, port):
    from magic_agents.spec import GraphValidationError

    spec = _node_tool_graph()
    edge = spec["edges"][-1]
    if port is None:
        del edge[field]
    else:
        edge[field] = port
    with pytest.raises(GraphValidationError, match="UNKNOWN_PORT.*e-tool"):
        build(spec, message="hello")
