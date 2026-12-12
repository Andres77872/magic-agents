"""Node.__call__() reports its lifecycle to the debug observer it is given.

Success calls ``on_node_start`` then ``on_node_end``; a failing ``process()``
calls ``on_node_start`` then ``on_node_error`` and never ``on_node_end``.
"""

import pytest
from unittest.mock import AsyncMock

from magic_agents.node_system.Node import Node
from magic_agents.debug.observer import DebugObserver
from magic_agents.models.model_agent_run_log import ModelAgentRunLog


class _TestNode(Node):
    """Minimal concrete Node subclass for testing."""
    async def process(self, chat_log):
        yield self.yield_static("ok", content_type="end")


class _TestErrorNode(Node):
    """Node that raises during process."""
    async def process(self, chat_log):
        yield self.yield_static("before", content_type="end")
        raise ValueError("test node error")


class TestNodeObserverLifecycle:

    @pytest.mark.asyncio
    async def test_observer_sees_start_and_end_on_success(self):
        node = _TestNode(node_id="t2", node_type="text", debug=True)
        mock_observer = AsyncMock(spec=DebugObserver)

        results = [item async for item in node(ModelAgentRunLog(), observer=mock_observer)]

        assert results
        mock_observer.on_node_start.assert_awaited_once()
        mock_observer.on_node_end.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_observer_sees_start_and_error_on_failure(self):
        node = _TestErrorNode(node_id="t3", node_type="text", debug=True)
        mock_observer = AsyncMock(spec=DebugObserver)

        with pytest.raises(ValueError, match="test node error"):
            async for _ in node(ModelAgentRunLog(), observer=mock_observer):
                pass

        mock_observer.on_node_start.assert_awaited_once()
        mock_observer.on_node_error.assert_awaited_once()
        mock_observer.on_node_end.assert_not_called()
