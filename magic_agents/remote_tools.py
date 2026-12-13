"""Bind a graph's declared tools to a run-local service, outside the graph and checkpoint."""
from __future__ import annotations

import json
from typing import Any, Protocol

from magic_llm.agent.control import AgentControlError
from magic_llm.agent.tool_executor import CURRENT_TOOL_CALL


class ToolService(Protocol):
    """Injected into a single node. The host owns transport, credentials and endpoint resolution."""

    alias: str

    async def select(self, *, round_number: int, catalog: list[str]) -> dict: ...

    async def invoke(self, *, round_number: int, index: int, count: int,
                     call_id: str, name: str, arguments: dict) -> Any: ...


class RemoteToolPolicy:
    """The graph declares which of its schema tools execute, others return to the caller."""

    def __init__(self, spec, service: ToolService, catalog: frozenset[str]):
        if not catalog or service is None or service.alias != spec.connection:
            raise AgentControlError('Tool connection unavailable', 'TOOL_CONNECTION_UNAVAILABLE')
        self.service = service
        self.identity = json.dumps(spec.model_dump(), sort_keys=True, separators=(',', ':'))
        self.catalog = catalog
        self.executable = catalog.intersection(spec.execute)
        self.round_number = 0
        self.calls = {}

    async def select(self, iteration, names):
        if names != self.catalog:
            raise AgentControlError('Tool catalog changed', 'TOOL_POLICY_INVALID')
        self.round_number = iteration + 1
        selection = await self.service.select(round_number=self.round_number, catalog=sorted(names))
        self.calls = {}
        if not isinstance(selection, dict):
            raise AgentControlError('Invalid tool selection', 'TOOL_POLICY_INVALID')
        selected = selection.get('tools')
        parallel = selection.get('batchable', [])
        limit = selection.get('max_calls', 1)
        if (not isinstance(selected, list) or not isinstance(parallel, list)
                or not all(isinstance(name, str) for name in [*selected, *parallel])
                or not set(parallel) <= self.executable.intersection(selected)
                or type(limit) is not int or limit < 1):
            raise AgentControlError('Invalid tool selection', 'TOOL_POLICY_INVALID')
        self.parallel = frozenset(parallel)
        self.limit = limit
        return frozenset(selected)

    def check_batch(self, calls):
        if (len(calls) > self.limit or len(calls) > 1 and any(name not in self.parallel for _, name in calls)):
            raise AgentControlError('Batch exceeds the active tool contract', 'TOOL_CALL_NOT_ALLOWED')
        self.calls = {identity: (i, name) for i, (identity, name) in enumerate(calls)}

    def bind(self, name):
        async def execute(**arguments):
            call = CURRENT_TOOL_CALL.get()
            position = self.calls.get(getattr(call, 'id', None))
            if not position or position[1] != name or call.name != name:
                raise AgentControlError('Tool identity missing', 'TOOL_CALL_NOT_ALLOWED')
            try:
                return await self.service.invoke(round_number=self.round_number, index=position[0],
                    count=len(self.calls), call_id=call.id, name=name, arguments=arguments)
            except AgentControlError:
                raise
            except Exception:
                raise AgentControlError('Remote tool request failed', 'TOOL_CONNECTION_UNAVAILABLE') from None

        # The origin verifies authorization and idempotence for each call identity.
        execute._disable_dedup = True
        execute._require_complete_output = True
        return execute
