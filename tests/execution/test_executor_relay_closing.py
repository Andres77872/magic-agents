"""Closing a run stops the node tasks it owns, in-task, loop iterations included.

``async for`` never closes its iterator on early exit; the run must close its
own tasks (the loop's body tasks too) before ``aclose()`` returns, not leave
them to be finalized later in another task.
"""
import asyncio

import pytest

from magic_agents.agt_flow import build
from magic_agents.execution import reactive_executor
from magic_agents.node_system.NodeParser import NodeParser


def loop_graph():
    edge = lambda source, target, sh, th: {'id': f'{source}-{target}-{th}', 'source': source, 'target': target,
                                           'sourceHandle': sh, 'targetHandle': th}
    return {'type': 'graph', 'debug': False, 'timeout': 2, 'nodes': [
        {'id': 'input', 'type': 'user_input'},
        {'id': 'loop', 'type': 'loop'},
        {'id': 'target', 'type': 'parser', 'data': {'text': '{{ handle_parser_input }}'}},
        {'id': 'end', 'type': 'end'},
    ], 'edges': [
        edge('input', 'loop', 'handle_user_message', 'handle_list'),
        edge('loop', 'target', 'handle_item', 'handle_parser_input'),
        edge('target', 'loop', 'handle_parser_output', 'handle_loop'),
        edge('loop', 'end', 'handle_end', 'handle_flow_input'),
    ]}


@pytest.mark.asyncio
async def test_closing_a_loop_graph_run_stops_the_running_iteration_first(monkeypatch):
    closed = []

    async def process(self, chat_log):
        try:
            await asyncio.Event().wait()
            yield  # pragma: no cover - generator marker
        finally:
            closed.append(self.node_id)

    monkeypatch.setattr(NodeParser, 'process', process)
    run = reactive_executor.execute_graph_reactive(build(loop_graph(), message='["a", "b"]'))
    async for event in run:
        content = event.get('content')
        if isinstance(content, dict) and content.get('event_type') == 'ITERATION_START':
            await asyncio.sleep(0.01)  # the body task is now waiting inside the parser
            break
    await run.aclose()
    assert closed == ['target']
