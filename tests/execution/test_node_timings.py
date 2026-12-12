"""Node timings stay off the public content stream.

The content stream carries what the graph says to the user. How long each
node took reaches consumers through the lifecycle hooks (``on_node_end`` /
``on_node_error`` carry ``duration_ms``) and, with debug on, the observer's
NODE_END events.
"""
from __future__ import annotations

import pytest

from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.debug.events import DebugEventType
from magic_agents.hooks import RuntimeConfig
from tests.support import RecordingHook

pytestmark = pytest.mark.asyncio

NODES = ["input", "parser", "send", "end"]


def edge(identifier, source, target, source_handle, target_handle):
    return {"id": identifier, "source": source, "target": target,
            "sourceHandle": source_handle, "targetHandle": target_handle}


def four_node_graph(debug: bool):
    return build({
        "type": "graph",
        "debug": debug,
        "nodes": [
            {"id": "input", "type": "user_input"},
            {"id": "parser", "type": "parser", "data": {"text": "hello {{ value }}"}},
            {"id": "send", "type": "send_message", "data": {"message": "Done"}},
            {"id": "end", "type": "end"},
        ],
        "edges": [
            edge("input-parser", "input", "parser", "handle_user_message", "value"),
            edge("parser-send", "parser", "send", "handle_parser_output", "handle_send_extra"),
            edge("send-end", "send", "end", "handle_message_output", "handle_flow_input"),
        ],
    }, message="hi")


@pytest.mark.parametrize("debug", [False, True], ids=["debug_off", "debug_on"])
async def test_content_stream_holds_only_what_the_graph_sends(debug):
    graph = four_node_graph(debug)

    events = [event async for event in run_agent(graph)]

    content = [event for event in events if event.get("type") == "content"]
    assert [(event["source_node"], event["content"].choices[0].delta.content) for event in content] == [
        ("send", "Done")]
    assert content[0]["content"].extras == {"text": "hello hi"}


async def test_node_timings_reach_lifecycle_hooks_and_debug_events():
    graph = four_node_graph(debug=True)
    hook = RecordingHook()
    debug_events = []

    async def capture(event):
        debug_events.append(event)

    [_ async for _ in run_agent(graph, hooks=RuntimeConfig(graph_hooks=[hook]), debug_callback=capture)]

    ends = {inv["context"].node_id: inv["context"].duration_ms for inv in hook.get_invocations("on_node_end")}
    assert set(NODES) <= set(ends)
    assert all(isinstance(ends[node], float) and ends[node] >= 0 for node in NODES)

    node_ends = {event.node_id: event.payload["duration_ms"] for event in debug_events
                 if event.event_type == DebugEventType.NODE_END}
    assert set(NODES) <= set(node_ends)
    assert all(node_ends[node] >= 0 for node in NODES)
