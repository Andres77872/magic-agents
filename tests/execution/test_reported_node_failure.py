"""A node that reports an error and leaves a connected output undelivered has failed.

Reported and raised failures take one path: ``on_node_error``, the executor's
failure frame naming the node and its cause, and an ``upstream_error`` bypass of
every node that waited on the missing output. The run ends at once instead of
at the graph timeout. A diagnostic from a node that still delivers what its
consumers wait for, or that nothing waits on, is not a failure.
"""
from __future__ import annotations

import copy
import time
from unittest.mock import patch

import pytest

from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.hooks import RuntimeConfig
from magic_agents.node_system.NodeParser import NodeParser
from magic_agents.util.aio import wait_for
from tests.support import RecordingHook, debug_errors

pytestmark = pytest.mark.asyncio

# The graphs below keep the 60 s default graph timeout; before the fix their
# consumers waited for all of it. A run that ends at once is far below this.
PROMPT_S = 10


def edge(identifier, source, target, source_handle, target_handle):
    return {"id": identifier, "source": source, "target": target,
            "sourceHandle": source_handle, "targetHandle": target_handle}


LLM_FLOW = {
    "type": "chat",
    "nodes": [
        {"id": "input", "type": "user_input"},
        {"id": "client", "type": "client", "data": {"engine": "openai", "model": "gpt-4o-mini"}},
        {"id": "llm", "type": "llm", "data": {"json_output": True}},
        {"id": "end", "type": "end"},
    ],
    "edges": [
        edge("input-llm", "input", "llm", "handle_user_message", "handle_user_message"),
        edge("client-llm", "client", "llm", "handle-client-provider", "handle-client-provider"),
        edge("llm-end", "llm", "end", "handle_generated_content", "handle_flow_input"),
    ],
}


async def run(graph):
    hook = RecordingHook()

    async def collect():
        return [event async for event in run_agent(graph, hooks=RuntimeConfig(graph_hooks=[hook]))]

    started = time.monotonic()
    events = await wait_for(collect(), PROMPT_S)
    return events, hook, time.monotonic() - started


def streamed_text(events):
    return "".join(
        event["content"].choices[0].delta.content or ""
        for event in events
        if event.get("type") == "content" and getattr(event["content"], "choices", None)
    )


def bypassed(hook):
    return {inv["context"].node_id: inv["kwargs"]["reason"] for inv in hook.get_invocations("on_node_bypass")}


def node_ids(hook, name):
    return [inv["context"].node_id for inv in hook.get_invocations(name)]


@pytest.mark.parametrize("stream", [False, True], ids=["generate", "stream"])
async def test_unparseable_json_output_fails_the_llm_and_ends_the_run_at_once(mock_magic_llm, stream):
    # The fake provider answers "mocked LLM response": not JSON.
    flow = copy.deepcopy(LLM_FLOW)
    flow["nodes"][2]["data"]["stream"] = stream
    graph = build(flow, message="answer in JSON", load_chat=None)
    assert graph.timeout == 60

    events, hook, elapsed = await run(graph)

    assert elapsed < PROMPT_S
    errors = [(error["node_id"], error["error_type"], error.get("error_code")) for error in debug_errors(events)]
    assert errors == [("llm", "OperationFailure", "LLM_JSON_OUTPUT_INVALID")]
    assert "'llm'" in debug_errors(events)[0]["error_message"]

    # Same lifecycle as a raised failure.
    assert node_ids(hook, "on_node_error") == ["llm"]
    assert "llm" not in node_ids(hook, "on_node_end")
    assert bypassed(hook)["end"] == "upstream_error"
    assert hook.call_count("on_graph_error") == 1 and hook.call_count("on_graph_end") == 0
    assert graph.nodes["end"].inputs.get("handle_flow_input") is None
    # The reply the user already received stays in the stream.
    assert streamed_text(events) == "mocked LLM response"


async def test_client_configuration_error_ends_the_run_at_once():
    flow = copy.deepcopy(LLM_FLOW)
    flow["nodes"][2]["data"]["json_output"] = False
    with patch("magic_agents.node_system.NodeClientLLM.MagicLLM",
               side_effect=RuntimeError("provider rejected sk-secret")):
        graph = build(flow, message="hello", load_chat=None)
        events, hook, elapsed = await run(graph)

    assert elapsed < PROMPT_S
    errors = debug_errors(events)
    # As after a raised failure, only the client's edge is bypassed: the LLM
    # still has its message, runs with what arrived and fails on the missing
    # client; END, which only the LLM feeds, is bypassed.
    assert [(error["node_id"], error["error_type"]) for error in errors] == [
        ("client", "ConfigurationError"), ("client", "NodeReportedError"), ("llm", "ValueError")]
    assert "'client'" in errors[1]["error_message"] and "handle-client-provider" in errors[1]["error_message"]
    assert "sk-secret" not in str(errors)
    assert node_ids(hook, "on_node_error") == ["client", "llm"]
    assert bypassed(hook)["end"] == "upstream_error"
    assert hook.call_count("on_graph_error") == 1


PARSER_FLOW = {
    "type": "graph",
    "nodes": [
        {"id": "input", "type": "user_input"},
        {"id": "parser", "type": "parser", "data": {"text": "R-{{ value }}"}},
        {"id": "end", "type": "end"},
    ],
    "edges": [
        edge("input-parser", "input", "parser", "handle_user_message", "value"),
        edge("parser-end", "parser", "end", "handle_parser_output", "handle_flow_input"),
    ],
}


def chain_flow(loop: bool):
    """input -> echo -> after -> end, or the same chain as a loop iteration."""
    nodes = [
        {"id": "input", "type": "user_input"},
        {"id": "echo", "type": "parser", "data": {"text": "item={{ item }}"}},
        {"id": "after", "type": "parser", "data": {"text": "[{{ v }}]"}},
        {"id": "end", "type": "end"},
    ]
    chain = [edge("echo-after", "echo", "after", "handle_parser_output", "v")]
    if not loop:
        return {"type": "graph", "nodes": nodes, "edges": [
            edge("input-echo", "input", "echo", "handle_user_message", "item"), *chain,
            edge("after-end", "after", "end", "handle_parser_output", "handle_flow_input")]}
    return {"type": "graph", "nodes": [*nodes, {"id": "loop", "type": "loop"}], "edges": [
        edge("input-loop", "input", "loop", "handle_user_message", "handle_list"),
        edge("loop-echo", "loop", "echo", "handle_item", "item"), *chain,
        edge("after-loop", "after", "loop", "handle_parser_output", "handle_loop"),
        edge("loop-end", "loop", "end", "handle_end", "handle_flow_input")]}


@pytest.mark.parametrize("loop", [False, True], ids=["reactive", "loop"])
@pytest.mark.parametrize("mode", ["reported", "raised"])
async def test_a_reported_failure_takes_the_path_of_a_raised_one(monkeypatch, loop, mode):
    original = NodeParser.process

    async def fail_on_two(self, chat_log):
        if self.node_id == "echo" and str(self.inputs.get("item")) == "2":
            if mode == "raised":
                raise ConnectionError("item two unreachable")
            yield self.yield_debug_error(error_type="NetworkError", error_message="item two unreachable")
            return
        async for item in original(self, chat_log):
            yield item

    monkeypatch.setattr(NodeParser, "process", fail_on_two)
    flow = chain_flow(loop)
    authored = {node["id"] for node in flow["nodes"]}
    graph = build(flow, message="[1,2,3]" if loop else "2")

    events, hook, _ = await run(graph)

    failure = debug_errors(events)[-1]
    assert failure["node_id"] == "echo" and "item two unreachable" in failure["error_message"]
    assert node_ids(hook, "on_node_error") == ["echo"]
    assert {node: reason for node, reason in bypassed(hook).items() if node in authored} == (
        {"after": "upstream_error"} if loop else {"after": "upstream_error", "end": "upstream_error"})
    assert hook.call_count("on_graph_error") == 1 and hook.call_count("on_graph_end") == 0
    expected_end = ["[item=1]", None, "[item=3]"] if loop else None
    assert graph.nodes["end"].inputs.get("handle_flow_input") == expected_end


async def test_a_diagnostic_next_to_the_delivered_output_is_not_a_failure(monkeypatch):
    original = NodeParser.process

    async def diagnose_then_answer(self, chat_log):
        yield self.yield_debug_error(error_type="JSONParseError", error_message="not JSON")
        async for item in original(self, chat_log):
            yield item

    monkeypatch.setattr(NodeParser, "process", diagnose_then_answer)
    graph = build(copy.deepcopy(PARSER_FLOW), message="ok")

    events, hook, _ = await run(graph)

    assert [error["error_type"] for error in debug_errors(events)] == ["JSONParseError"]
    assert graph.nodes["end"].inputs["handle_flow_input"] == "R-ok"
    assert hook.call_count("on_node_error") == 0
    assert hook.call_count("on_graph_end") == 1 and hook.call_count("on_graph_error") == 0


async def test_a_diagnostic_from_a_node_nothing_waits_on_is_not_a_failure(monkeypatch):
    original = NodeParser.process

    async def report_only(self, chat_log):
        if self.node_id == "side":
            yield self.yield_debug_error(error_type="NetworkError", error_message="unreachable")
            return
        async for item in original(self, chat_log):
            yield item

    monkeypatch.setattr(NodeParser, "process", report_only)
    flow = copy.deepcopy(PARSER_FLOW)
    flow["nodes"].append({"id": "side", "type": "parser", "data": {"text": "{{ value }}"}})
    flow["edges"].append(edge("input-side", "input", "side", "handle_user_message", "value"))
    graph = build(flow, message="ok")

    events, hook, _ = await run(graph)

    assert [(error["node_id"], error["error_type"]) for error in debug_errors(events)] == [("side", "NetworkError")]
    assert graph.nodes["end"].inputs["handle_flow_input"] == "R-ok"
    assert hook.call_count("on_graph_end") == 1 and hook.call_count("on_graph_error") == 0


async def test_a_failing_edge_hook_stays_isolated():
    flow = copy.deepcopy(PARSER_FLOW)
    flow["nodes"].append({"id": "hook", "type": "hook", "data": {
        "function_template": "async def hook(context, chat_log):\n    raise ValueError('hook broke')"}})
    flow["edges"][0]["hooks"] = {"enabled": True, "hook_node_id": "hook"}
    graph = build(flow, message="ok")

    events, hook, _ = await run(graph)

    assert [(error["node_id"], error["error_type"]) for error in debug_errors(events)] == [("hook", "HookError")]
    assert graph.nodes["end"].inputs["handle_flow_input"] == "R-ok"
    assert hook.call_count("on_graph_end") == 1 and hook.call_count("on_graph_error") == 0
