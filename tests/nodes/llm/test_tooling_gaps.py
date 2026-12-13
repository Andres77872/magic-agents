"""
Focused tests for the llm-tooling gap fixes identified by verification.

Tests cover:
1. FetchToolCallable __name__ for tool_functions registration
2. tool_parameters explicit schema support
3. handle-tool-calls output handle
"""
import pytest
from unittest.mock import AsyncMock, MagicMock

from magic_agents.models.factory.Nodes import ModelAgentFlowTypesModel
from magic_agents.node_system.NodeFetch import FetchToolCallable, NodeFetch
from magic_agents.node_system.NodeLLM import NodeLLM


def schema_tool(name: str = "client_lookup") -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": "Client-executed lookup",
            "parameters": {"type": "object", "properties": {}},
        },
    }


def make_llm_node(stream: bool = False) -> NodeLLM:
    from magic_agents.models.factory.Nodes.LlmNodeModel import LlmNodeModel

    return NodeLLM(data=LlmNodeModel(stream=stream), node_id="llm-1")


class TestSchemaOnlyNodeToolEnvelope:

    @pytest.mark.asyncio
    async def test_non_streaming_schema_only_uses_async_generate_and_client_envelope(self):
        tool_call = {"id": "call_1", "type": "function", "function": {"name": "client_lookup", "arguments": "{}"}}
        response = MagicMock()
        response.content = ""
        response.tool_calls = [tool_call]
        response.usage = None
        response.model = "mock-model"
        response.id = "resp-1"

        mock_client = MagicMock()
        mock_client.llm.model = "mock-model"
        mock_client.llm.async_generate = AsyncMock(return_value=response)
        mock_client.run_agent_async = AsyncMock()

        node = make_llm_node(stream=False)
        node.inputs = {
            "handle-client-provider": mock_client,
            "handle_user_message": "hello",
            "handle-tool-definition-0": schema_tool("client_lookup"),
        }

        outputs = [event async for event in node.process([])]

        mock_client.llm.async_generate.assert_awaited_once()
        mock_client.run_agent_async.assert_not_called()
        tool_output = next(event for event in outputs if event["type"] == "handle-tool-calls")
        assert tool_output["content"]["content"] == {
            "execution": "client",
            "source": "schema_only",
            "node_id": "llm-1",
            "tool_calls": [tool_call],
            # What the caller adds to its history before the tool result.
            "messages": [{"role": "assistant", "content": None, "tool_calls": [tool_call]}],
        }
        assert any(
            event["type"] == "debug" and event["content"].get("event_type") == "TOOL_CALL"
            and event["content"].get("data", {}).get("execution") == "client"
            for event in outputs
        )
        assert not any(event["type"] == "debug" and event["content"].get("event_type") == "TOOL_RESULT" for event in outputs)

    @pytest.mark.asyncio
    async def test_streaming_choice_tool_calls_fallback_uses_same_envelope_once(self):
        tool_call = {"id": "call_2", "type": "function", "function": {"name": "client_lookup", "arguments": "{}"}}
        chunk = MagicMock()
        chunk.choices = [MagicMock()]
        chunk.choices[0].delta.content = ""
        chunk.choices[0].delta.tool_calls = None
        chunk.choices[0].tool_calls = [tool_call]
        chunk.usage = None
        chunk.model = "mock-model"
        chunk.id = "chunk-1"

        async def stream(*args, **kwargs):
            yield chunk

        mock_client = MagicMock()
        mock_client.llm.model = "mock-model"
        mock_client.llm.async_stream_generate = stream
        mock_client.run_agent_stream_async = AsyncMock()

        node = make_llm_node(stream=True)
        node.inputs = {
            "handle-client-provider": mock_client,
            "handle_user_message": "hello",
            "handle-tool-definition-0": schema_tool("client_lookup"),
        }

        outputs = [event async for event in node.process([])]

        mock_client.run_agent_stream_async.assert_not_called()
        tool_outputs = [event for event in outputs if event["type"] == "handle-tool-calls"]
        assert len(tool_outputs) == 1
        assert tool_outputs[0]["content"]["content"] == {
            "execution": "client",
            "source": "schema_only",
            "node_id": "llm-1",
            "tool_calls": [tool_call],
            "messages": [{"role": "assistant", "content": None, "tool_calls": [tool_call]}],
        }

    @pytest.mark.asyncio
    async def test_streaming_schema_only_accumulates_tool_call_deltas_across_chunks(self):
        def chunk(tool_calls=None, *, finish_reason=None):
            stream_chunk = MagicMock()
            stream_chunk.choices = [MagicMock()]
            stream_chunk.choices[0].delta.content = ""
            stream_chunk.choices[0].delta.tool_calls = tool_calls
            stream_chunk.choices[0].tool_calls = None
            stream_chunk.choices[0].finish_reason = finish_reason
            stream_chunk.usage = None
            stream_chunk.model = "mock-model"
            stream_chunk.id = "chunk-1"
            return stream_chunk

        chunks = [
            chunk([
                {
                    "index": 0,
                    "id": "call_fragmented",
                    "type": "function",
                    "function": {"name": "client_lookup", "arguments": ""},
                }
            ]),
            chunk([{"index": 0, "function": {"arguments": "{\"query\":"}}]),
            chunk([{"index": 0, "function": {"arguments": "\"value\"}"}}]),
            chunk(None, finish_reason="tool_calls"),
        ]

        async def stream(*args, **kwargs):
            for item in chunks:
                yield item

        mock_client = MagicMock()
        mock_client.llm.model = "mock-model"
        mock_client.llm.async_stream_generate = stream
        mock_client.run_agent_stream_async = AsyncMock()

        node = make_llm_node(stream=True)
        node.inputs = {
            "handle-client-provider": mock_client,
            "handle_user_message": "hello",
            "handle-tool-definition-0": schema_tool("client_lookup"),
        }

        outputs = [event async for event in node.process([])]

        tool_outputs = [event for event in outputs if event["type"] == "handle-tool-calls"]
        assert len(tool_outputs) == 1
        assert tool_outputs[0]["content"]["content"] == {
            "execution": "client",
            "source": "schema_only",
            "node_id": "llm-1",
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call_fragmented",
                    "type": "function",
                    "function": {"name": "client_lookup", "arguments": "{\"query\":\"value\"}"},
                }
            ],
            # The assistant message carries the calls in OpenAI format (no stream index).
            "messages": [{"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_fragmented",
                "type": "function",
                "function": {"name": "client_lookup", "arguments": "{\"query\":\"value\"}"},
            }]}],
        }


# ─── Gap 1: FetchToolCallable __name__ for tool_functions registration ───────

class TestFetchToolCallableName:
    """FetchToolCallable must expose __name__ so _collect_tools registers it."""

    def test_fetch_tool_callable_has_name_property(self):
        """FetchToolCallable.__name__ returns the configured tool_name."""
        callable_tool = FetchToolCallable(
            url_template="https://api.example.com/search?q={{query}}",
            tool_name="search_api",
        )
        assert callable_tool.__name__ == "search_api"

    def test_fetch_tool_callable_default_name(self):
        """Default __name__ is 'fetch' when no tool_name provided."""
        callable_tool = FetchToolCallable(
            url_template="https://api.example.com/data",
        )
        assert callable_tool.__name__ == "fetch"

    @pytest.mark.asyncio
    async def test_collect_tools_registers_fetch_by_name(self):
        """NodeLLM._collect_tools registers FetchToolCallable in tool_functions."""
        callable_tool = FetchToolCallable(
            url_template="https://api.example.com/search?q={{query}}",
            tool_name="search_api",
        )

        # Create a minimal NodeLLM mock with tool inputs
        node = MagicMock(spec=NodeLLM)
        node.INPUT_TOOL_PREFIX = 'handle-tool-'
        node.inputs = {
            'handle-tool-definition-0': callable_tool,
            'handle-client-provider': MagicMock(),
        }

        # Call the real _collect_tools method bound to our mock
        tools_schemas, tool_functions, _ = await NodeLLM._collect_tools(node)

        assert len(tools_schemas) == 1
        assert "search_api" in tool_functions
        assert tool_functions["search_api"] is callable_tool


# ─── Gap 2: tool_parameters explicit schema support ─────────────────────────

class TestToolParametersSchema:
    """FetchToolCallable must honor explicit tool_parameters over template extraction."""

    def test_explicit_tool_parameters_used_in_schema(self):
        """When tool_parameters provided, schema uses them (not template vars)."""
        callable_tool = FetchToolCallable(
            url_template="https://api.example.com/weather?city={{city}}",
            tool_name="weather",
            tool_parameters={
                "city": {"type": "string", "description": "City name", "required": True},
                "days": {"type": "integer", "description": "Number of days", "required": False},
            },
        )
        schema = callable_tool.tool_schema

        func = schema["function"]
        assert func["name"] == "weather"
        props = func["parameters"]["properties"]
        assert "city" in props
        assert "days" in props
        assert props["city"]["type"] == "string"
        assert props["days"]["type"] == "integer"
        # Only explicitly required params are in required list
        assert "city" in func["parameters"]["required"]

    def test_tool_parameters_override_template_vars(self):
        """tool_parameters takes precedence even when template vars exist."""
        callable_tool = FetchToolCallable(
            url_template="https://api.example.com/search?q={{query}}&limit={{limit}}",
            tool_parameters={
                "query": {"type": "string", "description": "Search query"},
                "max_results": {"type": "integer", "description": "Max results"},
            },
        )
        schema = callable_tool.tool_schema
        props = schema["function"]["parameters"]["properties"]
        # Should have query and max_results (from tool_parameters), NOT limit
        assert "query" in props
        assert "max_results" in props
        assert "limit" not in props

    def test_fallback_to_template_vars_when_no_tool_parameters(self):
        """Without tool_parameters, schema auto-generates from template vars."""
        callable_tool = FetchToolCallable(
            url_template="https://api.example.com/weather?city={{city}}&units={{units}}",
        )
        schema = callable_tool.tool_schema
        props = schema["function"]["parameters"]["properties"]
        assert "city" in props
        assert "units" in props
        assert props["city"]["type"] == "string"

    def test_node_fetch_passes_tool_parameters(self):
        """NodeFetch passes tool_parameters to FetchToolCallable."""
        mock_data = MagicMock()
        mock_data.method = "GET"
        mock_data.url = "https://api.example.com/search?q={{query}}"
        mock_data.headers = {}
        mock_data.data = None
        mock_data.params = None
        mock_data.json_data = None
        mock_data.tool_mode = True
        mock_data.tool_name = "search"
        mock_data.tool_description = "Search the product catalog"
        mock_data.tool_parameters = {
            "query": {"type": "string", "description": "Search query"},
        }
        mock_data.debug = False

        node = NodeFetch(data=mock_data, node_id="fetch-1")
        assert node.tool_parameters == {"query": {"type": "string", "description": "Search query"}}
        assert node.tool_description == "Search the product catalog"


@pytest.mark.parametrize(("handles", "expected"), [
    (None, "handle-tool-calls"),
    ({"output_tool_calls": "handle-custom-tool-calls"}, "handle-custom-tool-calls"),
])
def test_tool_calls_output_handle_is_configurable(handles, expected):
    from magic_agents.models.factory.Nodes.LlmNodeModel import LlmNodeModel

    node = NodeLLM(data=LlmNodeModel(), node_id="llm-1", handles=handles)

    assert node.OUTPUT_HANDLE_TOOL_CALLS == expected
