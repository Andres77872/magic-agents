"""What the model reads when an MCP tool answers with more than text.

A graph (user input -> llm with an ``mcp`` node's tools) runs against a real
MCP 2.x server over the SDK's in-memory transport; the model is a real
MagicLLM ``openai`` client with a scripted HTTP client. The tool result is
the ``tool`` message of the model's second request.
"""
import json

import pytest
from mcp.client._memory import InMemoryTransport
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, EmbeddedResource, ImageContent, TextContent, TextResourceContents

from tests.support.openai_wire import OpenAIWire, call, failures, llm_graph, node, reply, run

pytestmark = pytest.mark.asyncio

IMAGE = {"type": "image", "data": "aGVsbG8=", "mimeType": "image/png"}


def _server() -> MCPServer:
    server = MCPServer("media")

    @server.tool()
    def chart() -> CallToolResult:
        """Structured data plus a rendered chart."""
        return CallToolResult(content=[TextContent(type="text", text='{"points": 3}'),
                                       ImageContent(type="image", data="aGVsbG8=", mime_type="image/png")],
                              structured_content={"points": 3})

    @server.tool()
    def stats() -> CallToolResult:
        """Structured data whose text block is its serialized copy."""
        return CallToolResult(content=[TextContent(type="text", text='{"points": 3}')],
                              structured_content={"points": 3})

    @server.tool()
    def summary() -> CallToolResult:
        """Structured data plus a text that says something else."""
        return CallToolResult(content=[TextContent(type="text", text="Three points.")],
                              structured_content={"points": 3})

    @server.tool()
    def picture() -> list:
        """Text, an image and an embedded resource."""
        return [TextContent(type="text", text="A picture:"),
                ImageContent(type="image", data="aGVsbG8=", mime_type="image/png"),
                EmbeddedResource(type="resource", resource=TextResourceContents(
                    uri="file:///notes.txt", mime_type="text/plain", text="notes"))]

    return server


@pytest.fixture(autouse=True)
def in_memory_stdio(monkeypatch):
    server = _server()
    monkeypatch.setattr("magic_agents.mcp.session.stdio_client", lambda params: InMemoryTransport(server))


def tool_result(request: dict) -> str:
    """The text the MCP tool returned (the tool message is its JSON string)."""
    (message,) = [message for message in request["messages"] if message["role"] == "tool"]
    return json.loads(message["content"])


async def result_of(monkeypatch, tool: str) -> str:
    wire = OpenAIWire(reply(None, calls=[call("c1", "media_" + tool, {})]), reply("Done.")).install(monkeypatch)
    spec = llm_graph({}, tools=[node("media", "mcp", {"servers": [
        {"command": "in-memory", "prefix": "media", "discovery_timeout": 5.0, "tool_timeout": 5.0}]})])
    built, events = await run(spec)
    assert failures(events) == []
    return tool_result(wire.requests[1])


async def test_structured_content_with_an_image_keeps_the_image(monkeypatch):
    result = json.loads(await result_of(monkeypatch, "chart"))
    assert result["structuredContent"] == {"points": 3}
    assert [{key: item[key] for key in IMAGE} for item in result["content"]] == [IMAGE]


async def test_structured_content_with_only_its_serialized_copy_is_the_structured_value(monkeypatch):
    assert json.loads(await result_of(monkeypatch, "stats")) == {"points": 3}


async def test_structured_content_with_a_different_text_keeps_the_text(monkeypatch):
    result = json.loads(await result_of(monkeypatch, "summary"))
    assert result["structuredContent"] == {"points": 3}
    assert [(item["type"], item["text"]) for item in result["content"]] == [("text", "Three points.")]


async def test_text_image_and_resource_content_all_reach_the_model(monkeypatch):
    text, image, resource = (await result_of(monkeypatch, "picture")).split("\n")
    assert text == "A picture:"
    assert {key: json.loads(image)[key] for key in IMAGE} == IMAGE
    assert json.loads(resource)["resource"]["text"] == "notes"
