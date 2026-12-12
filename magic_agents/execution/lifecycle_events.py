"""The ``node.*`` and ``run.*`` run events (magic_agents.events), when a caller asks for them.

``NodeLifecycleEvents`` is a FlowHooks: the executor registers it on the run's
hook registry, so a node's events come from the same lifecycle points that
call ``on_node_start`` / ``on_node_end`` / ``on_node_error`` /
``on_node_bypass``, and reach the run's stream in order with its output.
Sub-flows share it (``fork_for_child`` adds the inner node to the path).
"""
from __future__ import annotations

from typing import Any, Awaitable, Callable, Optional

from magic_agents.events import timestamp
from magic_agents.hooks.flow_hooks import FlowHooks


class NodeLifecycleEvents(FlowHooks):
    def __init__(self, put: Callable[[dict], Awaitable[Any]], path: tuple = ()):
        self._put = put
        self._path = tuple(path)

    def fork_for_child(self, *, child_run_id: str, parent_node_id: str) -> 'NodeLifecycleEvents':
        return NodeLifecycleEvents(self._put, (*self._path, parent_node_id))

    def _event(self, kind: str, context, **fields) -> dict:
        path = [*self._path, context.node_id]
        return {'type': kind, 'source_node': context.node_id, 'source_node_path': path, 'content': {
            'node_id': context.node_id, 'node_type': context.node_type, 'node_path': path,
            'run_id': context.run_id or None, 'timestamp': timestamp(), **fields}}

    async def on_node_start(self, context) -> None:
        await self._put(self._event('node.started', context))

    async def on_node_end(self, context) -> None:
        await self._put(self._event('node.completed', context, duration_ms=_duration(context)))

    async def on_node_error(self, context, error: Exception) -> None:
        from magic_agents.hooks.invocation_control import PolicySkipped, error_code, error_retryable
        if isinstance(error, PolicySkipped):
            # Its policy skips the failure: the node ends skipped and the run goes on.
            await self._put(self._event('node.skipped', context, reason='on_error_skip',
                                        error_code=error_code(error)))
            return
        await self._put(self._event('node.failed', context, duration_ms=_duration(context),
                                    error_type=type(error).__name__, error_code=error_code(error),
                                    retryable=error_retryable(error)))

    async def on_node_bypass(self, context, reason: str) -> None:
        await self._put(self._event('node.skipped', context, reason=reason))


def _duration(context) -> Optional[float]:
    value = getattr(context, 'duration_ms', None)
    return round(value, 3) if isinstance(value, (int, float)) else None
