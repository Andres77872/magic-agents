"""
ReactiveExecutor - Event-based graph execution engine.

This module implements the main execution logic for the reactive
parallel execution model. Nodes execute automatically when their
inputs are ready, enabling natural parallelism based on graph topology.
"""

from __future__ import annotations

import asyncio
from anyio import CancelScope
from contextlib import aclosing
from contextvars import ContextVar
from dataclasses import dataclass, field
import logging
import os
import time
import uuid
from typing import Any, AsyncGenerator, Dict, List, Optional, Set, Tuple, Union
from datetime import datetime, UTC
from magic_agents.util.aio import wait_for


class InputWaitTimeout(asyncio.TimeoutError):
    """A node's inputs did not arrive within the graph (or coordination) budget.

    Distinct from a ``TimeoutError`` raised by the node's own work (an HTTP or
    tool timeout), which is an ordinary node failure with its own message,
    error code and retryability.
    """
DEFAULT_ITERATION_TIMEOUT_MS = 30000
DEFAULT_TOTAL_TIMEOUT_MS = 300000

from magic_llm.model.ModelChatStream import ChatCompletionModel

from magic_agents.execution.recorder import (recorded_graph, current_scope, CoreLoopCursor, loop_cursor_key, set_execution_phase,
                                             reset_execution_phase)
from magic_agents.execution.event_dispatcher import GraphEventDispatcher, NodeState
from magic_agents.execution.interrupts import InterruptError, InterruptPending
from magic_agents.execution.conditional_routing import ConditionalRouting
from magic_agents.models.factory.AgentFlowModel import AgentFlowModel
from magic_agents.models.model_agent_run_log import ModelAgentRunLog
from magic_agents.models.factory.Nodes.ConditionalNodeModel import ConditionalSignalTypes
from magic_agents.util.const import SYSTEM_EVENT_STREAMING, SYSTEM_EVENT_DEBUG, SYSTEM_EVENT_DEBUG_SUMMARY, SYSTEM_EVENT_TYPES, SYSTEM_EVENT_REASONING
from magic_agents.hooks.hook_registry import HookRegistry
from magic_agents.hooks.runtime_config import RuntimeConfig
from magic_agents.hooks.invocation_control import PolicySkipped
from magic_agents.debug.registry import ObserverRegistry
from magic_agents.debug.observer import DebugObserver
from magic_agents.util.coordination_capabilities import require_runtime_coordination

logger = logging.getLogger(__name__)


def _hook_reported(node: Any, error: BaseException) -> Dict[str, Any]:
    """Mark a failure frame whose error ``on_node_error`` hooks already reported.

    These frames echo the node's lifecycle failure for legacy consumers; hook
    consumers (e.g. debug SSE) use the flag to avoid reporting it twice.
    """
    return {"lifecycle_reported": True} if getattr(node, "_hook_reported_error", None) is error else {}


def _error_context(error: BaseException) -> Dict[str, Any]:
    """Sanitized diagnostic context carried by typed node failures (Fetch).

    Also for a Hook-controlled Fetch, whose failure is an ``OperationFailure``
    with the context in its outcome details. A reply that breaks its schema
    names where; a provider refusal names the provider and feature.
    """
    from magic_agents.node_system.fetch_request import error_context
    from magic_llm.exception.ChatException import StructuredOutputValidationError, UnsupportedFeatureError
    context = error_context(error)
    if isinstance(error, StructuredOutputValidationError):
        # Never ``detail``: the validator's message may quote the reply.
        context = {key: value for key in ('json_path', 'schema_path', 'validator')
                   if (value := getattr(error, key, None)) is not None}
    elif isinstance(error, UnsupportedFeatureError):
        context = {'provider': error.provider, 'feature': error.feature}
    return {"context": context} if context else {}


def _reasoning_event(node_id: str, item: Dict[str, Any]) -> Dict[str, Any]:
    """The run event of a reasoning chunk (an llm's ``reasoning_stream`` output).

    Marked for visible-output resume under its own response identity, so the
    offsets of a node's content events never count reasoning.
    """
    chunk = item["content"]["content"]
    core = current_scope()
    if core is not None:
        chunk = core.mark_output(node_id, chunk, stream=SYSTEM_EVENT_REASONING)
    return {
        "type": SYSTEM_EVENT_REASONING,
        "content": chunk,
        "source_node": node_id,
        "source_node_path": item.get("source_node_path", [node_id]),
    }


def _stream_chunk_text(chunk: Any, reasoning: bool) -> str:
    """The text a stream chunk carries (its reasoning text for a reasoning chunk)."""
    choices = getattr(chunk, 'choices', None)
    delta = getattr(choices[0], 'delta', None) if choices else None
    if delta is None:
        return ''
    if reasoning:
        return getattr(delta, 'reasoning_content', None) or getattr(delta, 'reasoning', None) or ''
    return getattr(delta, 'content', None) or ''


class _WiredStreams:
    """The text of a node's stream outputs that edges consume.

    A stream output's chunks go to the run, not over edges; an edge from it
    receives the whole text once the node completes.
    """

    def __init__(self, node: Any, edges: Any):
        handles = {edge.sourceHandle for edge in edges}
        self.content = getattr(node, 'OUTPUT_HANDLE_CONTENT', None)
        self.reasoning = getattr(node, 'OUTPUT_HANDLE_REASONING_STREAM', None)
        self.parts: Dict[str, List[str]] = {handle: [] for handle in (self.content, self.reasoning)
                                            if handle and handle in handles}

    def add(self, item_type: str, item: Dict[str, Any]) -> None:
        if item_type in self.parts:
            content = item.get('content')
            chunk = content.get('content') if isinstance(content, dict) else content
            self.parts[item_type].append(_stream_chunk_text(chunk, item_type == self.reasoning))

    def deliver(self, node: Any) -> None:
        for handle, parts in self.parts.items():
            node.outputs[handle] = ''.join(parts)


def _error_code(error: BaseException) -> Dict[str, Any]:
    """Typed outcome code of an ``OperationFailure`` (e.g. INNER_FLOW_FAILED)."""
    from magic_agents.hooks.invocation_control import error_code
    code = error_code(error)
    return {"error_code": code} if code else {}


def _failure_record(error: BaseException) -> Dict[str, Any]:
    """What a result sink keeps about one failed node (no message, no context).

    ``retryable`` is taken from a typed outcome when the failure has one (a
    Hook-controlled node, a sub-flow, a step-mode Fetch); otherwise it is None.
    A failed Inner Flow also reports which of its steps caused the failure
    (``cause_path``), so an enclosing Inner Flow names the same step.
    """
    from magic_agents.hooks.invocation_control import error_code, error_retryable
    record = {
        "error_type": type(error).__name__,
        "error_code": error_code(error),
        "retryable": error_retryable(error),
    }
    outcome = getattr(error, "outcome", None)
    error_info = outcome.get("error") if isinstance(outcome, dict) else None
    details = error_info.get("details") if isinstance(error_info, dict) else None
    if (record["error_code"] == "INNER_FLOW_FAILED" and isinstance(details, dict)
            and isinstance(details.get("cause_path"), list)):
        record["cause_path"] = [str(part) for part in details["cause_path"]]
    declared = getattr(error, "declared", None)
    if isinstance(declared, dict):
        # A failure the graph declared (an error end, or an inner node failing
        # with one): an enclosing inner node or tool fails with it.
        record["declared"] = declared
    return record


def _fill_result(
    result: Optional[Dict[str, Any]],
    *,
    has_errors: bool,
    summary: Optional[Dict[str, Any]],
    node_errors: Optional[Dict[str, Dict[str, Any]]] = None,
) -> None:
    """Report a finished execution to an optional caller-owned result sink.

    Sub-flow callers (Inner Flow step and tool mode) decide failure from this
    node state instead of from diagnostic frames, which may be non-fatal.
    """
    if result is None:
        return
    result.update({
        "has_errors": bool(has_errors),
        "failed_nodes": list((summary or {}).get("states", {}).get("error", [])),
        "summary": summary,
        "node_errors": dict(node_errors or {}),
    })


def _interrupting_nodes(nodes: Dict[str, Any]) -> List[str]:
    """Nodes that may stop the run for an answer: interrupt nodes, tools that declare
    approval, and inner flows holding either. One inside a tool call is refused."""
    found = []
    for node_id, node in nodes.items():
        if getattr(node, 'can_interrupt', False):
            found.append(node_id)
            continue
        inner = getattr(node, 'inner_graph', None)
        if inner is not None and _interrupting_nodes(inner.nodes):
            if getattr(node, 'tool_mode', False):
                raise InterruptError('interrupt_inside_tool_unsupported',
                                     f"Inner node '{node_id}' is a tool and its flow can interrupt; "
                                     f"declare approval on the tool instead")
            found.append(node_id)
    return found


def find_iteration_subgraph(
    loop_id: str,
    nodes: Dict[str, Any],
    edges: List[Any]
) -> Set[str]:
    """The body of one loop: nodes reachable from its item output, not across its feedback input."""
    from magic_agents.util.loop_topology import loop_bodies
    loop_node = nodes[loop_id]
    bodies = loop_bodies({loop_id: (loop_node.OUTPUT_HANDLE_ITEM, loop_node.INPUT_HANDLE_LOOP)},
                         [(edge.source, edge.sourceHandle, edge.target, edge.targetHandle) for edge in edges])
    return set(bodies[loop_id])


# The loop iterations enclosing the node task running in this context:
# ((loop id, item index), ...), outermost first; () outside any loop body.
_loop_frames: ContextVar[tuple] = ContextVar('magic_agents_loop_frames', default=())


def _hook_dependency_edges(nodes: Dict[str, Any], edges: List[Any]) -> List[Any]:
    """Virtual source-to-Hook edges of attached edge Hooks (scheduling only, never payload)."""
    from magic_agents.models.factory.EdgeNodeModel import EdgeNodeModel
    return [
        EdgeNodeModel(
            id=GraphEventDispatcher._hook_trigger_edge_id(edge.id, edge.hooks.hook_node_id),
            source=edge.source, sourceHandle=edge.sourceHandle, target=edge.hooks.hook_node_id,
            targetHandle=nodes[edge.hooks.hook_node_id].INPUT_HANDLE_HOOK_CONTEXT,
        )
        for edge in edges
        if edge.hooks and edge.hooks.enabled and edge.hooks.hook_node_id in nodes
        and hasattr(nodes[edge.hooks.hook_node_id], "INPUT_HANDLE_HOOK_CONTEXT")
    ]


@dataclass
class _LoopPlan:
    """Which nodes run once per item of which loop (magic_agents.util.loop_topology).

    A loop node is scheduled like any node. When it runs, it runs the nodes it
    owns (its body, minus the bodies of loops nested in it) once per item, as
    ordinary node tasks; a nested loop does the same for its own body.
    """

    loops: Dict[str, Any] = field(default_factory=dict)
    bodies: Dict[str, frozenset] = field(default_factory=dict)
    owner: Dict[str, str] = field(default_factory=dict)  # body node -> innermost loop
    owned: Dict[str, List[str]] = field(default_factory=dict)  # loop -> nodes it schedules per item
    feedback: Dict[str, str] = field(default_factory=dict)  # feedback edge id -> loop
    iteration_edges: Dict[str, List[Any]] = field(default_factory=dict)  # loop -> edges forgotten per item
    trigger_edges: Dict[str, Set[str]] = field(default_factory=dict)  # body node -> edges that make it run
    post_nodes: Set[str] = field(default_factory=set)  # top-level nodes after a loop's end
    downstream: Dict[str, Set[str]] = field(default_factory=dict)  # loop -> nodes its end reaches (not its body)

    @classmethod
    def of(cls, nodes: Dict[str, Any], edges: List[Any]) -> '_LoopPlan':
        """Raises LoopTopologyError when two loop bodies overlap without nesting."""
        from magic_agents.node_system import NodeLoop
        from magic_agents.util.loop_topology import loop_bodies, loop_owners
        loops = {node_id: node for node_id, node in nodes.items() if isinstance(node, NodeLoop)}
        plan = cls(loops=loops)
        if not loops:
            return plan
        wires = list(edges) + _hook_dependency_edges(nodes, edges)
        plan.bodies = loop_bodies(
            {loop_id: (loop.OUTPUT_HANDLE_ITEM, loop.INPUT_HANDLE_LOOP) for loop_id, loop in loops.items()},
            [(edge.source, edge.sourceHandle, edge.target, edge.targetHandle) for edge in wires])
        plan.owner = loop_owners(plan.bodies)
        plan.owned = {loop_id: [node_id for node_id in nodes if plan.owner.get(node_id) == loop_id]
                      for loop_id in loops}
        for edge in edges:
            loop = loops.get(edge.target)
            if (loop is not None and edge.targetHandle == loop.INPUT_HANDLE_LOOP
                    and edge.source in plan.bodies[edge.target]):
                plan.feedback[edge.id] = edge.target
        for loop_id in loops:
            body = plan.bodies[loop_id]
            plan.iteration_edges[loop_id] = [edge for edge in wires if edge.target in body
                                             and (edge.source in body or edge.source == loop_id)]
        for node_id, loop_id in plan.owner.items():
            triggers = {edge.id for edge in plan.iteration_edges[loop_id] if edge.target == node_id}
            if triggers:
                plan.trigger_edges[node_id] = triggers
        pending = [edge.target for edge in wires if edge.source in loops and edge.source not in plan.owner
                   and edge.sourceHandle == loops[edge.source].OUTPUT_HANDLE_END]
        while pending:
            node_id = pending.pop()
            if node_id in plan.post_nodes or node_id in plan.owner:
                continue
            plan.post_nodes.add(node_id)
            pending.extend(edge.target for edge in wires if edge.source == node_id)
        for loop_id, loop in loops.items():
            reached: Set[str] = set()
            pending = [edge.target for edge in wires
                       if edge.source == loop_id and edge.sourceHandle == loop.OUTPUT_HANDLE_END]
            while pending:
                node_id = pending.pop()
                if node_id in reached or node_id == loop_id or node_id in plan.bodies[loop_id]:
                    continue
                reached.add(node_id)
                pending.extend(edge.target for edge in wires if edge.source == node_id)
            plan.downstream[loop_id] = reached
        return plan


class _LoopLifecycle:
    """Lifecycle delivery of one loop run, as ``Node.__call__`` delivers it for other nodes.

    A loop is not invoked through ``Node.__call__`` (the executor runs its
    iterations), so hooks, observers and the durable cursor get its start,
    end and error here.
    """

    def __init__(self, loop_id: str, node: Any, *, hooks: Optional[HookRegistry], observer: Any,
                 cursor: Optional[CoreLoopCursor], execution_id: str, run_id: Optional[str],
                 parent_run_id: Optional[str]):
        self.loop_id, self.node, self.hooks, self.observer, self.cursor = loop_id, node, hooks, observer, cursor
        self.execution_id, self.run_id, self.parent_run_id = execution_id, run_id, parent_run_id
        self.hook_context = None
        self.started_at: Optional[datetime] = None
        self.finished = False

    @property
    def node_type(self) -> str:
        return getattr(self.node, 'node_type', 'unknown') or 'unknown'

    async def start(self) -> None:
        if self.started_at is not None:
            return
        cursor = self.cursor
        retained_start = cursor.value['started_at'] if cursor is not None else None
        self.started_at = datetime.fromisoformat(retained_start) if retained_start else datetime.now(UTC)
        if cursor is not None:
            await cursor.start()
            if retained_start is None:
                await cursor.save(started_at=self.started_at.isoformat())
        safe_inputs = self.node._safe_copy_dict(self.node.inputs)
        if self.hooks is not None and not self.hooks.is_empty():
            from magic_agents.hooks.context_factory import HookContextFactory
            self.hook_context = HookContextFactory.build_node_context(
                execution_id=self.execution_id, run_id=self.run_id or '', node_id=self.loop_id,
                node_type=self.node_type, node_class=type(self.node).__name__, inputs=safe_inputs,
                start_time=self.started_at, parent_run_id=self.parent_run_id)
            if cursor is None or cursor.value['lifecycle'] == 'new':
                if cursor is not None:
                    await cursor.before_lifecycle('start')
                await self.hooks.invoke("on_node_start", self.hook_context)
        if cursor is not None and cursor.value['lifecycle'] != 'new':
            return
        if self.observer is not None:
            await self.observer.on_node_start(node_id=self.loop_id, node_type=self.node_type,
                                              node_class=type(self.node).__name__, inputs=safe_inputs)
        if cursor is not None:
            await cursor.after_lifecycle('start')

    async def end(self) -> None:
        cursor = self.cursor
        if self.finished or (cursor is not None and cursor.value['lifecycle'] == 'ended'):
            return
        await self.start()
        if cursor is not None:
            await cursor.before_lifecycle('end')
        ended_at = datetime.now(UTC)
        duration_ms = (ended_at - self.started_at).total_seconds() * 1000
        safe_outputs = self.node._safe_copy_dict(self.node.outputs)
        if self.observer is not None:
            await self.observer.on_node_end(
                node_id=self.loop_id, node_type=self.node_type, node_class=type(self.node).__name__,
                outputs=safe_outputs, internal_state=self.node._capture_internal_state(),
                duration_ms=duration_ms, start_time=self.started_at.isoformat())
        if self.hook_context is not None:
            self.hook_context.timestamp = ended_at
            self.hook_context.end_time = ended_at
            self.hook_context.duration_ms = duration_ms
            self.hook_context.outputs = safe_outputs
            await self.hooks.invoke("on_node_end", self.hook_context)
        self.finished = True
        if cursor is not None:
            await cursor.after_lifecycle('end')

    async def error(self, error: BaseException) -> None:
        if self.finished:
            return
        await self.start()
        ended_at = datetime.now(UTC)
        duration_ms = (ended_at - self.started_at).total_seconds() * 1000
        if self.observer is not None:
            await self.observer.on_node_error(
                node_id=self.loop_id, node_type=self.node_type, node_class=type(self.node).__name__,
                error=str(error), error_type=type(error).__name__,
                inputs=self.node._safe_copy_dict(self.node.inputs),
                outputs=self.node._safe_copy_dict(self.node.outputs),
                duration_ms=duration_ms, start_time=self.started_at.isoformat())
        if self.hook_context is not None:
            self.hook_context.timestamp = ended_at
            self.hook_context.end_time = ended_at
            self.hook_context.duration_ms = duration_ms
            self.hook_context.error = error
            self.hook_context.error_type = type(error).__name__
            self.hook_context.error_message = str(error)
            await self.hooks.invoke("on_node_error", self.hook_context, error=error)
            # The failure frame says hooks already reported it (lifecycle_reported).
            self.node._hook_reported_error = error
        self.finished = True


def prepare_item_output(item: Any, index: int) -> Dict[str, Any]:
    """
    Prepare item for output preserving type information.
    
    Args:
        item: The item to prepare (can be any type)
        index: The iteration index
        
    Returns:
        Dictionary with node info, content, index, and type metadata
    """
    return {
        "node": "NodeLoop",
        "content": item,  # Original type preserved
        "index": index,
        "type": type(item).__name__
    }


def emit_loop_progress(
    loop_id: str,
    current_index: int,
    total_items: int,
    item: Any,
    elapsed_ms: float
) -> Dict:
    """
    Emit progress event for loop iteration.
    
    Args:
        loop_id: The loop node ID
        current_index: Current iteration index (0-based)
        total_items: Total number of items to iterate
        item: Current item being processed
        elapsed_ms: Time elapsed since loop started in milliseconds
        
    Returns:
        Progress event dictionary
    """
    def estimate_remaining(current: int, total: int, elapsed: float) -> float:
        """Estimate remaining time based on current progress."""
        if current == 0:
            return 0
        avg_per_item = elapsed / (current + 1)
        remaining_items = total - current - 1
        return round(avg_per_item * remaining_items, 2)
    
    return {
        "type": "loop_progress",
        "source_node": loop_id,
        "source_node_path": [loop_id],
        "content": {
            "loop_id": loop_id,
            "current": current_index,
            "total": total_items,
            "progress": round((current_index + 1) / total_items * 100, 1) if total_items > 0 else 0,
            "item_preview": str(item)[:100],
            "elapsed_ms": round(elapsed_ms, 2),
            "estimated_remaining_ms": estimate_remaining(current_index, total_items, elapsed_ms)
        }
    }


def _wire_hooks_to_registry(
    registry: HookRegistry,
    runtime_config: Optional[RuntimeConfig],
    graph: AgentFlowModel,
    id_chat: str,
    id_thread: str,
    id_user: str,
) -> None:
    """Wire persistence and debug hooks into existing HookRegistry.

    P1-3 + P1-4: Registers GraphPersistenceHook and DebugSSEHook as global-tier
    hooks on the existing HookRegistry. No new hook manager is created.

    Graph override takes precedence over RuntimeConfig for persistence:
      - graph.persistence_enabled=False → skip persistence entirely
      - graph.persistence_enabled=True → use graph-level value
      - graph.persistence_enabled=None (default) → fall back to RuntimeConfig

    Args:
        registry: Existing HookRegistry instance (must have execution_id/run_id set).
        runtime_config: Optional RuntimeConfig with persistence/SSE configuration.
        graph: AgentFlowModel with optional persistence_enabled override.
        id_chat: Chat/session identity.
        id_thread: Thread identity.
        id_user: User identity.
    """
    if runtime_config is None:
        return

    # === GraphPersistenceHook (P1-3) ===
    # Graph override wins if set; otherwise fall back to RuntimeConfig
    graph_persistence = getattr(graph, 'persistence_enabled', None)
    if graph_persistence is False:
        # Graph explicitly disabled persistence — skip entirely
        pass
    elif graph_persistence is True or runtime_config.is_persistence_enabled():
        hook = runtime_config.build_persistence_hook(
            id_chat=id_chat,
            id_thread=id_thread,
            id_user=id_user,
        )
        if hook is not None:
            registry.register_global(hook)

    # === DebugSSEHook (P1-4) ===
    if runtime_config.is_debug_sse_enabled():
        hook = runtime_config.build_debug_sse_hook(id_chat=id_chat)
        if hook is not None:
            registry.register_global(hook)


@recorded_graph
async def execute_graph_reactive(
    graph: AgentFlowModel,
    id_chat: Optional[Union[int, str]] = None,
    id_thread: Optional[Union[int, str]] = None,
    id_user: Optional[Union[int, str]] = None,
    extras: Optional[dict[str, Any]] = None,
    flow_state: Optional[dict[str, Any]] = None,
    run_id: Optional[str] = None,         # Phase 0: execution tree identity
    parent_run_id: Optional[str] = None,   # Phase 0: parent run identity
    hooks: Optional[HookRegistry] = None,  # Phase 4: hook registry for graph/node hooks
    runtime_config: Optional[RuntimeConfig] = None,  # Phase 4: runtime config for persistence/SSE auto-wiring
    debug_callback = None,  # Phase 1: optional async callback for debug events
    result: Optional[Dict[str, Any]] = None,  # Optional sink: has_errors, failed_nodes, summary
    lifecycle_events: bool = False,  # also yield node.* events (magic_agents.events)
) -> AsyncGenerator[ChatCompletionModel, None]:
    """
    Execute graph using reactive event-based model.

    Nodes execute automatically when all their inputs are ready.
    Parallel execution happens naturally based on the graph topology.

    When ``result`` is a dict, it is filled once the run finishes with
    ``has_errors`` (any node ended in ERROR, or blocking validation aborted
    the run), ``failed_nodes``, ``summary`` and ``node_errors``.

    Args:
        graph: The agent flow graph to execute
        id_chat: Optional chat ID
        id_thread: Optional thread ID
        id_user: Optional user ID
        extras: Optional client-provided contextual data (for consistency with entry points)
        flow_state: Optional per-flow volatile state (runtime-only, never persisted)
        run_id: Optional Phase 0 run identity for execution tree persistence
        parent_run_id: Optional Phase 0 parent run identity
        hooks: Optional HookRegistry for graph/node lifecycle hooks (Phase 4)
        runtime_config: Optional RuntimeConfig for persistence/SSE auto-wiring (Phase 4)
        
    Yields:
        Streaming content and final outputs from nodes
    """
    coordination_parent = getattr(runtime_config, "coordination", None)
    if coordination_parent is None:
        from magic_agents.coordination.invocation import invocation_runtime
        coordination_parent = invocation_runtime(graph)
    require_runtime_coordination(graph, coordination_parent)
    # Check for validation errors — fail fast on blocking errors before starting execution
    if hasattr(graph, '_validation_errors') and graph._validation_errors:
        # Only block on structural graph errors that make execution impossible.
        # Conditional routing errors (MissingConditionalEdge, etc.) are handled
        # at runtime via bypass propagation and should NOT block execution.
        blocking_types = {'GraphValidationError', 'HookValidationError', 'FetchTemplateValidationError'}
        blocking_errors = [
            e for e in graph._validation_errors
            if e.get('error_type') in blocking_types
            or e.get('type') in blocking_types
        ]
        for error in graph._validation_errors:
            yield {
                "type": SYSTEM_EVENT_DEBUG,
                "content": {
                    **error,
                    "timestamp": datetime.now(UTC).isoformat()
                }
            }
        if blocking_errors:
            logger.error("Aborting execution: %d blocking validation error(s)", len(blocking_errors))
            _fill_result(result, has_errors=True, summary=None)
            return

    # Loops: which nodes run once per item of which loop. build() rejects
    # overlapping loop bodies (LOOP_BODY_OVERLAP); a graph assembled without
    # build() is refused here, before anything runs.
    from magic_agents.util.loop_topology import LoopTopologyError
    try:
        loop_plan = _LoopPlan.of(graph.nodes, list(graph.edges))
    except LoopTopologyError as error:
        yield {"type": SYSTEM_EVENT_DEBUG, "content": {
            "error_type": "GraphValidationError", "code": error.code, "error_message": str(error),
            "node_ids": list(error.loop_ids), "timestamp": datetime.now(UTC).isoformat()}}
        _fill_result(result, has_errors=True, summary=None)
        return

    # Enter the coordination scope only once the graph can run: a blocking
    # validation error must not leave an admitted scope open.
    coordination_scope = None
    if coordination_parent is not None:
        from magic_agents.coordination.context import CoordinationRuntime
        if isinstance(coordination_parent, CoordinationRuntime):
            coordination_scope = coordination_parent.enter_graph(graph)
        else:
            coordination_scope = coordination_parent.runtime.enter_graph(
                graph, parent=coordination_parent, path=coordination_parent.path)

    retrying = sorted(node_id for node_id, node in graph.nodes.items()
                      if getattr(getattr(node, 'policy', None), 'retry', None) is not None)
    if coordination_scope is not None and retrying:
        from magic_agents.coordination.service import CoordinationError
        raise CoordinationError('unsupported_coordination_capability',
                                f"Node '{retrying[0]}' has a retry policy; a coordinated run repeats work only "
                                f"through its attempt control")
    # A node that can stop the run for an answer needs the run recorded, so a
    # continuation can replay it; coordinated runs cannot pause.
    interrupting = _interrupting_nodes(graph.nodes)
    if interrupting and coordination_scope is not None:
        from magic_agents.coordination.service import CoordinationError
        raise CoordinationError('unsupported_coordination_capability',
                                f"Node '{interrupting[0]}' can interrupt the run; a coordinated run cannot pause "
                                f"for an answer")
    if interrupting and current_scope() is None:
        raise InterruptError('interrupt_requires_execution_store',
                             f"Node '{interrupting[0]}' can interrupt the run; pass an execution store "
                             f"(RuntimeConfig execution_store and execution_snapshot) so the run can be continued")
    if coordination_scope is not None:
        participant = next((node_id for node_id in sorted(getattr(coordination_scope, 'roles', {}) or {})
                            if node_id in loop_plan.owner), None)
        if participant is not None:
            from magic_agents.coordination.service import CoordinationError
            raise CoordinationError('unsupported_coordination_topology',
                                    f"Participant '{participant}' is inside the body of loop node "
                                    f"'{loop_plan.owner[participant]}'")

    # Phase 4: Wire persistence and debug hooks into existing HookRegistry.
    if hooks is not None and runtime_config is not None:
        _wire_hooks_to_registry(
            registry=hooks,
            runtime_config=runtime_config,
            graph=graph,
            id_chat=str(id_chat) if id_chat is not None else '',
            id_thread=str(id_thread) if id_thread is not None else '',
            id_user=str(id_user) if id_user is not None else '',
        )

    if lifecycle_events:
        # node.* events come from the node lifecycle hooks, onto this run's stream.
        from magic_agents.execution.lifecycle_events import NodeLifecycleEvents
        if hooks is None:
            hooks = HookRegistry()
        hooks.register_global(NodeLifecycleEvents(lambda event: output_queue.put(event)))

    nodes = graph.nodes
    chat_log = ModelAgentRunLog(
        coordination=coordination_scope,
        id_chat=id_chat, id_thread=id_thread, id_user=id_user,
        id_app=getattr(graph, 'app_id', None) or getattr(graph, 'id_app', None),
        flow_state=flow_state or {},  # Initialize per-flow volatile state (isolated per flow)
        run_id=run_id,                  # Phase 0: execution tree identity
        parent_run_id=parent_run_id,    # Phase 0: parent run identity
    )
    
    # Inject extras into UserInput nodes if provided (for run_agent(graph, extras=...) path)
    # This handles the case where a graph was built without extras but run_agent passes extras
    from magic_agents.node_system import NodeUserInput
    if extras is not None:
        for node_id, node in nodes.items():
            if isinstance(node, NodeUserInput):
                # Update UserInput node's extras if it wasn't set during build
                if node._extras is None:
                    node._extras = extras
                    logger.debug("Injected extras into UserInput node '%s'", node_id)
    
    logger.info(
        "Starting reactive execution: nodes=%d edges=%d",
        len(nodes), len(graph.edges)
    )
    
    # GRAPH_START debug frame on the event stream.
    _graph_start_event = {
        "type": SYSTEM_EVENT_DEBUG,
        "content": {
            "event_type": "GRAPH_START",
            "run_id": run_id,
            "parent_run_id": parent_run_id,
            "graph_type": graph.type,
            "node_count": len(nodes),
            "edge_count": len(graph.edges),
            "timestamp": datetime.now(UTC).isoformat(),
        }
    }
    yield _graph_start_event
    
    # Generate execution ID for traceability (used by hooks and debug feedback)
    _execution_id = current_scope().execution_id if current_scope() is not None else uuid.uuid4().hex

    # Phase 4: Set execution identity on registry so Node.__call__ and
    # HookRelay can access real execution_id/run_id for HookContext construction.
    if hooks is not None:
        hooks.execution_id = _execution_id
        hooks.run_id = run_id or ''

    # === HOOK: on_graph_start (AFTER validation, BEFORE task creation, Phase 4) ===
    _graph_hook_context = None
    _graph_has_errors = False  # Track whether any node errored (for on_graph_error)
    _node_failures: Dict[str, Dict[str, Any]] = {}  # node_id -> _failure_record (result sink)
    if hooks is not None and not hooks.is_empty():
        from magic_agents.hooks.context_factory import HookContextFactory
        _graph_hook_context = HookContextFactory.build_graph_context(
            execution_id=_execution_id,
            run_id=run_id or '',
            metadata={
                "graph_id": getattr(graph, 'id', '') or '',
                "graph_type": graph.type,
                "node_count": len(nodes),
                "edge_count": len(graph.edges),
            },
        )
        await hooks.invoke("on_graph_start", _graph_hook_context)

    if coordination_scope is not None:
        run_id = coordination_scope.bind_execution(run_id=run_id, hooks=hooks)
        chat_log.run_id = run_id
        if hooks is not None:
            hooks.run_id = run_id

    # Initialize observer registry (replaces inline GraphDebugFeedback)
    _debug_enabled_global = os.environ.get('DEBUG_ENABLED', 'true').strip().lower() in {'1', 'true', 'yes', 'on'}
    _resolved_debug_config = getattr(graph, 'resolved_debug_config', None)
    observer_registry = ObserverRegistry.create(
        debug_enabled_global=_debug_enabled_global,
        graph_debug=graph.debug,
        graph_debug_config=_resolved_debug_config,
        execution_id=_execution_id,
        graph_type=graph.type,
        total_nodes=len(nodes),
        total_edges=len(graph.edges),
        callback=debug_callback,
    )
    
    # Capture execution start time for duration measurement
    _exec_start_time = datetime.now(UTC)
    
    # OBSERVER: on_graph_start (executor-owned hook)
    if observer_registry.is_active:
        await observer_registry.graph_observer.on_graph_start(
            graph_type=graph.type,
            execution_id=_execution_id,
            node_count=len(nodes),
            edge_count=len(graph.edges),
        )
    
    # Create event dispatcher with graph-level timeout
    dispatcher = GraphEventDispatcher(
        nodes, graph.edges,
        timeout=graph.timeout,
        execution_id=_execution_id,
        run_id=run_id or '',
    )
    
    # Output queue for collecting results from parallel tasks
    output_queue: asyncio.Queue = asyncio.Queue()
    bound_hook_ids = dispatcher.get_bound_hook_ids()

    # Loops: a loop waits for its list (never for its own feedback); a body
    # node runs once per item and only on what arrived for that item.
    feedback_values: Dict[str, Dict[str, Any]] = {}  # running loop -> {feedback edge id: value}
    running_loops: Dict[str, asyncio.Event] = {}  # loop iterating now -> set when its run ends

    async def collect_feedback(edge, content) -> None:
        loop_id = loop_plan.feedback[edge.id]
        bucket = feedback_values.get(loop_id)
        if bucket is not None:
            bucket[edge.id] = content
            # Also on the loop's input, like any delivery (hooks and observers read inputs).
            nodes[loop_id].inputs[edge.targetHandle] = content

    dispatcher.configure_loops(loop_plan.feedback, loop_plan.trigger_edges)
    dispatcher.feedback_sink = collect_feedback
    # Durable recording keeps a cursor per loop run (CoreLoopCursor, keyed by
    # loop_cursor_key: one per loop, one per enclosing iteration when nested),
    # and the attempts of a retried node (invocation_control._DurableAttempts).
    running_edge_hooks: Set[str] = set()
    edge_hooks_idle = asyncio.Event()
    edge_hooks_idle.set()
    edge_hooks_started_at: Optional[float] = None
    edge_hooks_elapsed = 0.0

    def hook_wait_duration() -> float:
        """Elapsed wall time owned by Hook invocation budgets, counted once."""
        active = (
            time.monotonic() - edge_hooks_started_at
            if edge_hooks_started_at is not None else 0.0
        )
        return edge_hooks_elapsed + active

    async def wait_for_node_inputs(tracker) -> bool:
        # Input-wait budgets must not expire targets or their descendants while
        # an attached Hook is still allowed to run under its own timeout.
        if tracker.is_ready:
            return tracker.should_execute
        started_at = time.monotonic()
        initial_hook_wait = hook_wait_duration()
        ready_task = asyncio.create_task(tracker.wait_ready())
        try:
            if coordination_scope is not None and tracker.node_id in coordination_scope.withheld_descendants:
                remaining = max(0, coordination_scope.budget.deadline - coordination_scope.budget.clock())
                try:
                    return await wait_for(asyncio.shield(ready_task), timeout=remaining)
                except asyncio.TimeoutError as exc:
                    raise InputWaitTimeout() from exc
            while True:
                if tracker.is_ready:
                    return tracker.should_execute
                elapsed = (
                    time.monotonic() - started_at
                    - (hook_wait_duration() - initial_hook_wait)
                )
                remaining = (
                    None if dispatcher.timeout is None
                    else max(0.0, dispatcher.timeout - elapsed)
                )
                done, _pending = await asyncio.wait({ready_task}, timeout=remaining)
                if ready_task in done:
                    return ready_task.result()
                if running_edge_hooks:
                    # Other branches may become ready while this Hook waits.
                    # Resume them immediately instead of waiting for every
                    # attached Hook to finish (which could depend on them).
                    idle_task = asyncio.create_task(edge_hooks_idle.wait())
                    try:
                        done, _pending = await asyncio.wait(
                            {ready_task, idle_task},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if ready_task in done:
                            return ready_task.result()
                    finally:
                        if not idle_task.done():
                            idle_task.cancel()
                        await asyncio.gather(idle_task, return_exceptions=True)
                elif dispatcher.timeout is not None and elapsed >= dispatcher.timeout:
                    iterating = [ended for loop_id, ended in running_loops.items()
                                 if tracker.node_id in loop_plan.downstream.get(loop_id, ())]
                    if not iterating:
                        raise InputWaitTimeout()
                    # A loop this node depends on is still iterating. Its run is
                    # bounded by its list or its max_iterations, not by this wait:
                    # the wait budget starts again when the loop ends.
                    watchers = [asyncio.create_task(ended.wait()) for ended in iterating]
                    try:
                        done, _pending = await asyncio.wait({ready_task, *watchers},
                                                            return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        for watcher in watchers:
                            watcher.cancel()
                        await asyncio.gather(*watchers, return_exceptions=True)
                    if ready_task in done:
                        return ready_task.result()
                    started_at = time.monotonic()
                    initial_hook_wait = hook_wait_duration()
        finally:
            if not ready_task.done():
                ready_task.cancel()
            await asyncio.gather(ready_task, return_exceptions=True)

    def _bypassed_node_ids() -> set[str]:
        """Snapshot nodes already marked bypassed by the dispatcher."""
        return {
            node_id
            for node_id in nodes
            if dispatcher.get_state(node_id) == NodeState.BYPASSED
        }

    async def _notify_conditional_bypasses(previously_bypassed: set[str]) -> None:
        """Emit observer/hook notifications for newly bypassed static nodes.

        Conditional propagation marks dispatcher state before waiting node tasks
        resume. Those tasks intentionally return early when they see BYPASSED,
        so the selecting node owns the single lifecycle notification.
        """
        newly_bypassed = _bypassed_node_ids() - previously_bypassed
        for bypassed_id in sorted(newly_bypassed):
            bypassed_node = nodes[bypassed_id]
            node_type = getattr(bypassed_node, 'node_type', 'unknown') or 'unknown'
            node_class = type(bypassed_node).__name__

            if observer_registry.is_active:
                bypass_observer = observer_registry.observer_for(
                    bypassed_id, bypassed_node
                )
                await bypass_observer.on_node_bypass(
                    node_id=bypassed_id,
                    node_type=node_type,
                    node_class=node_class,
                    reason="condition",
                )

            if hooks is not None and not hooks.is_empty():
                from magic_agents.hooks.context_factory import HookContextFactory

                bypass_context = HookContextFactory.build_bypass_context(
                    execution_id=_execution_id,
                    run_id=run_id or '',
                    node_id=bypassed_id,
                    node_type=node_type,
                    node_class=node_class,
                    reason="condition",
                    metadata={"bypass_path": "conditional", **(phase_metadata(bypassed_id) or {"phase": "static"})},
                )
                await hooks.invoke(
                    "on_node_bypass", bypass_context, reason="condition"
                )
    
    async def suspend_descendants(node_id: str) -> None:
        """Everything that depends on an interrupted node waits for the continuation.

        Its descendants are marked INTERRUPTED and released: each one returns
        without running (and without being recorded), so a continuation runs it
        with all its inputs. Loop feedback edges are not followed: the loop
        learns of an interrupted iteration from its body.
        """
        pending, seen = [node_id], {node_id}
        while pending:
            current = pending.pop()
            for edge in dispatcher._outgoing.get(current, []):
                if edge.id in loop_plan.feedback or edge.target in seen:
                    continue
                if dispatcher.get_state(edge.target) in (NodeState.COMPLETED, NodeState.ERROR, NodeState.BYPASSED):
                    continue
                seen.add(edge.target)
                dispatcher.set_state(edge.target, NodeState.INTERRUPTED)
                pending.append(edge.target)
        await dispatcher.bypass_outgoing_edges(node_id)

    async def execute_single_node(node_id: str, *, wait_for_inputs: bool = True):
        """Execute a single node when ready."""
        nonlocal _graph_has_errors
        node = nodes[node_id]
        tracker = dispatcher.get_tracker(node_id)
        
        if not tracker:
            logger.error("No tracker for node %s", node_id)
            return
        loop_lifecycle: Optional[_LoopLifecycle] = None
        
        try:
            # Wait for all inputs
            should_execute = (
                await wait_for_node_inputs(tracker)
                if wait_for_inputs else True
            )

            if dispatcher.get_state(node_id) == NodeState.INTERRUPTED:
                # It depends on a node waiting for an answer: it runs in the
                # continuation. Release its own consumers, which wait too.
                await dispatcher.bypass_outgoing_edges(node_id)
                return
            
            if not should_execute:
                if coordination_scope is not None:
                    await coordination_scope.terminate(node_id, state="bypassed", reason="inputs_not_ready")
                # GUARD: If error cascade already bypassed this node via
                # _propagate_error_bypass, the dispatcher state
                # is already BYPASSED and the hook was already fired with
                # reason="upstream_error". Skip redundant not_ready hook.
                if dispatcher.get_state(node_id) == NodeState.BYPASSED:
                    if node_id in loop_plan.loops:
                        await skip_body(node_id, "loop_bypassed", "not_ready", phase_metadata(node_id))
                    return
                
                # Node is bypassed
                dispatcher.set_state(node_id, NodeState.BYPASSED)
                logger.debug("Node %s bypassed", node_id)
                # It will never emit: release consumers waiting on its edges.
                await dispatcher.bypass_outgoing_edges(node_id)
                
                # Notify observer (executor-owned hook)
                if observer_registry.is_active:
                    _bypass_observer = observer_registry.observer_for(node_id, node)
                    await _bypass_observer.on_node_bypass(
                        node_id=node_id,
                        node_type=getattr(node, 'node_type', 'unknown') or 'unknown',
                        node_class=type(node).__name__,
                        reason="inputs_not_ready",
                    )
                
                # HOOK: on_node_bypass (Phase 4) — reason="not_ready"
                if hooks is not None and not hooks.is_empty():
                    from magic_agents.hooks.context_factory import HookContextFactory
                    _bypass_ctx = HookContextFactory.build_bypass_context(
                        execution_id=_execution_id,
                        run_id=run_id or '',
                        node_id=node_id,
                        node_type=getattr(node, 'node_type', 'unknown') or 'unknown',
                        node_class=type(node).__name__,
                        reason="not_ready",
                        metadata={"bypass_path": "single_node", **(phase_metadata(node_id) or {"phase": "static"})},
                    )
                    await hooks.invoke("on_node_bypass", _bypass_ctx, reason="not_ready")
                if node_id in loop_plan.loops:
                    await skip_body(node_id, "inputs_not_ready", "not_ready", phase_metadata(node_id))
                return
            
            # Execute the node
            dispatcher.set_state(node_id, NodeState.EXECUTING)
            logger.debug("Executing node %s (%s)", node_id, node.__class__.__name__)

            if node_id in loop_plan.loops:
                durable_loop_cursor = (CoreLoopCursor(current_scope(), node, loop_cursor_key(node_id, _loop_frames.get()))
                                       if current_scope() is not None else None)
                loop_lifecycle = _LoopLifecycle(
                    node_id, node, hooks=hooks,
                    observer=observer_registry.observer_for(node_id, node) if observer_registry.is_active else None,
                    cursor=durable_loop_cursor, execution_id=_execution_id, run_id=run_id,
                    parent_run_id=parent_run_id)
                await run_loop(node_id, loop_lifecycle)
                dispatcher.set_state(node_id, NodeState.COMPLETED)
                await dispatcher.propagate_outputs(node_id, node.outputs)
                for delivery_event in dispatcher._delivery_events:
                    await output_queue.put(delivery_event)
                dispatcher._delivery_events.clear()
                if coordination_scope is not None:
                    coordination_scope.record_completed(node)
                return
            
            conditional_selected_handle: Optional[str] = None
            bypass_all_signaled = False

            # Resolve observer for this node (allows per-node specialization)
            _node_observer = observer_registry.observer_for(node_id, node) if observer_registry.is_active else None

            source = (coordination_scope.run_node(node, chat_log, hooks=hooks, observer=_node_observer)
                      if coordination_scope is not None else node(chat_log, hooks=hooks, observer=_node_observer))
            wired_streams = _WiredStreams(node, dispatcher._outgoing.get(node_id, []))
            async with aclosing(source) as source:
                async for item in source:
                    item_type = item.get("type", "")
                    wired_streams.add(item_type, item)
                
                    # Check if this is a streaming content event (for immediate output)
                    # Nodes can use any handle name for streaming - check the output handle configuration
                    is_streaming = False
                    if hasattr(node, 'OUTPUT_HANDLE_CONTENT'):
                        is_streaming = item_type == node.OUTPUT_HANDLE_CONTENT
                    elif item_type == SYSTEM_EVENT_STREAMING:
                        is_streaming = True
                
                    if is_streaming:
                        # Queue streaming content for immediate output
                        core = current_scope()
                        chunk = item["content"]["content"]
                        if core is not None:
                            chunk = core.mark_output(node_id, chunk)
                        await output_queue.put({
                            "type": SYSTEM_EVENT_STREAMING,
                            "content": chunk,
                            "source_node": node_id,
                            "source_node_path": item.get("source_node_path", [node_id]),
                        })
                    elif item_type and item_type == getattr(node, 'OUTPUT_HANDLE_REASONING_STREAM', None):
                        await output_queue.put(_reasoning_event(node_id, item))
                    elif item_type in (SYSTEM_EVENT_DEBUG, SYSTEM_EVENT_DEBUG_SUMMARY, "loop_progress"):
                        # Queue debug info (legacy path — Node may still yield debug events
                        # for backward compatibility; these are forwarded through the queue)
                        await output_queue.put(item)
                    elif ConditionalSignalTypes.is_system_signal(item_type):
                        # Track BYPASS_ALL for post-loop handling
                        if item_type == ConditionalSignalTypes.BYPASS_ALL:
                            bypass_all_signaled = True
                        logger.debug("Node %s emitted system signal: %s", node_id, item_type)
                    else:
                        # Handle-specific output (conditional routing, etc.)
                        node.outputs[item_type] = item["content"]
                        # Track conditional selection (only non-system signals)
                        if isinstance(node, ConditionalRouting) and conditional_selected_handle is None:
                            if item_type not in (SYSTEM_EVENT_DEBUG, SYSTEM_EVENT_DEBUG_SUMMARY):
                                conditional_selected_handle = item_type
            
            if not bypass_all_signaled:
                wired_streams.deliver(node)
            # Mark completed
            dispatcher.set_state(node_id, NodeState.ERROR if bypass_all_signaled else NodeState.COMPLETED)
            if bypass_all_signaled:
                _graph_has_errors = True
                _node_failures.setdefault(node_id, {"error_type": "BypassAll", "error_code": None, "retryable": None})
                # A failed node delivers nothing: an output yielded next to
                # BYPASS_ALL is never a result (same as the loop executor).
                node.outputs.clear()
            logger.debug("Node %s completed", node_id)

            # Propagate outputs to downstream nodes
            await dispatcher.propagate_outputs(node_id, node.outputs)
            for delivery_event in dispatcher._delivery_events:
                await output_queue.put(delivery_event)
            dispatcher._delivery_events.clear()
            
            # Handle BYPASS_ALL from any node (conditional or non-conditional)
            if bypass_all_signaled:
                previously_bypassed = _bypassed_node_ids()
                await dispatcher.handle_bypass_all_signal(node_id)
                await _notify_conditional_bypasses(previously_bypassed)
            # Handle conditional bypass propagation (skip if BYPASS_ALL was already handled)
            elif isinstance(node, ConditionalRouting):
                selected_handle = conditional_selected_handle or getattr(node, 'selected_handle', None)
                if selected_handle:
                    # Verify edge exists for selected handle
                    outgoing = [e for e in graph.edges if e.source == node_id]
                    has_matching_edge = any(e.sourceHandle == selected_handle for e in outgoing)
                    
                    if not has_matching_edge:
                        # Selected handle has no matching edge — this is a routing error.
                        # The conditional emitted output on a handle that no downstream node
                        # is listening to. All downstream nodes must be bypassed to prevent
                        # them from hanging forever waiting for data that will never arrive.
                        #
                        # NOTE: We do NOT fall back to default_handle here. The default_handle
                        # is designed for when the condition evaluates to EMPTY (handled in
                        # NodeConditional.process()), not for when it evaluates to a
                        # non-existent handle. Falling back to default_handle would leave
                        # nodes on the default path in selected_targets (not bypassed) but
                        # without data, causing an indefinite hang.
                        await output_queue.put(node.yield_debug_error(
                            error_type="GraphRoutingError",
                            error_message=f"Conditional selected handle '{selected_handle}', but no outgoing edge matches.",
                            context={
                                "selected_handle": selected_handle,
                                "outgoing_handles": [e.sourceHandle for e in outgoing],
                                "node_id": node_id,
                                "default_handle": getattr(node, 'default_handle', None),
                                "suggestion": "Ensure the condition template evaluates to a handle name that has a corresponding outgoing edge."
                            }
                        ))
                        # A routing error is a node error, as in the loop
                        # executor: the graph (or the sub-flow) has failed.
                        dispatcher.set_state(node_id, NodeState.ERROR)
                        _graph_has_errors = True
                        _node_failures.setdefault(
                            node_id, {"error_type": "GraphRoutingError", "error_code": None, "retryable": None})
                        previously_bypassed = _bypassed_node_ids()
                        await dispatcher.handle_bypass_all_signal(node_id)
                        await _notify_conditional_bypasses(previously_bypassed)
                    else:
                        previously_bypassed = _bypassed_node_ids()
                        await dispatcher.propagate_conditional_bypass(node_id, selected_handle)
                        await _notify_conditional_bypasses(previously_bypassed)

            if dispatcher.get_state(node_id) == NodeState.COMPLETED:
                # An output the node completed without never arrives (a route not
                # taken, the error output of a node that routes its errors and
                # succeeded, tool_calls of an llm with no tools...): its edges are
                # bypassed, so their consumers run with what did arrive, or are
                # skipped, instead of waiting for the graph timeout
                # (docs/wiki/EXECUTION_MODEL.md).
                await dispatcher.bypass_outgoing_edges(node_id, emitted=node.outputs)
            if coordination_scope is not None and dispatcher.get_state(node_id) == NodeState.COMPLETED:
                coordination_scope.record_completed(node)
        
        except InterruptPending as pending:
            # The node waits for an answer (an interrupt node, a tool call that
            # needs approval, or such a node in its inner flow or loop body).
            dispatcher.set_state(node_id, NodeState.INTERRUPTED)
            interrupted_nodes.add(node_id)
            own_path = [*(current_scope().path if current_scope() is not None else ()), node_id]
            for request in pending.requests:
                interrupts.append(request)
                if request.get('node_path') == own_path:
                    await output_queue.put({"type": SYSTEM_EVENT_DEBUG, "content": {
                        "event_type": "INTERRUPTED", "node_id": node_id, "data": request,
                        "timestamp": datetime.now(UTC).isoformat()}})
            await suspend_descendants(node_id)

        except PolicySkipped as e:
            # The node failed and its policy skips it: it ends bypassed, its consumers
            # are released like a bypassed node's, and the run goes on.
            if coordination_scope is not None:
                await coordination_scope.terminate(node_id, state="bypassed", reason="on_error_skip")
            dispatcher.set_state(node_id, NodeState.BYPASSED)
            await output_queue.put({
                "type": SYSTEM_EVENT_DEBUG,
                "content": {
                    "node_id": node_id,
                    "error_type": type(e).__name__,
                    "error_message": str(e),
                    "on_error": "skip",
                    "timestamp": datetime.now(UTC).isoformat(),
                    **_error_code(e),
                    **_hook_reported(node, e),
                }
            })
            await dispatcher.bypass_outgoing_edges(node_id)

        except InputWaitTimeout as e:
            if coordination_scope is not None:
                await coordination_scope.terminate(node_id, state="timed_out", reason="input_deadline_exceeded")
            dispatcher.set_state(node_id, NodeState.ERROR)
            _graph_has_errors = True
            _node_failures[node_id] = {"error_type": "TimeoutError", "error_code": None, "retryable": None}
            logger.error("Node %s timed out", node_id)
            await output_queue.put({
                "type": SYSTEM_EVENT_DEBUG,
                "content": {
                    "node_id": node_id,
                    "error_type": "TimeoutError",
                    "error_message": f"Node timed out waiting for inputs after {dispatcher.timeout}s",
                    "timestamp": datetime.now(UTC).isoformat(),
                    **_hook_reported(node, e),
                }
            })
            await _propagate_error_bypass(node_id)
            if node_id in loop_plan.loops:
                await skip_body(node_id, "upstream_error", "upstream_error",
                                {"upstream_error_node": node_id, **phase_metadata(node_id)})
        
        except Exception as e:
            if coordination_scope is not None:
                await coordination_scope.terminate(node_id, reason=getattr(e, "code", type(e).__name__))
            dispatcher.set_state(node_id, NodeState.ERROR)
            _graph_has_errors = True
            _node_failures[node_id] = _failure_record(e)
            logger.error("Node %s failed: %s", node_id, str(e))
            if loop_lifecycle is not None:
                await loop_lifecycle.error(e)
            await output_queue.put({
                "type": SYSTEM_EVENT_DEBUG,
                "content": {
                    "node_id": node_id,
                    "error_type": type(e).__name__,
                    "error_message": str(e),
                    "timestamp": datetime.now(UTC).isoformat(),
                    **_error_code(e),
                    **_error_context(e),
                    **_hook_reported(node, e),
                }
            })
            await _propagate_error_bypass(node_id)
            if node_id in loop_plan.loops:
                await skip_body(node_id, "upstream_error", "upstream_error",
                                {"upstream_error_node": node_id, **phase_metadata(node_id)})
    
    async def _propagate_error_bypass(failed_node_id: str):
        """Always bypass downstream nodes; notify lifecycle hooks when present.
        
        Routing correctness cannot depend on whether a FlowHooks registry was
        supplied. Declarative edge hooks also rely on this cascade to release
        their virtual input dependency when the source edge cannot traverse.
        
        Args:
            failed_node_id: The node that encountered an error.
        """
        bypassed_nids = await dispatcher.propagate_error_bypass(failed_node_id)
        if coordination_scope is not None:
            for bid in bypassed_nids:
                await coordination_scope.terminate(bid, state="bypassed", reason="upstream_error")
        if hooks is None or hooks.is_empty():
            return

        from magic_agents.hooks.context_factory import HookContextFactory
        for bid in bypassed_nids:
            bnode = nodes.get(bid)
            bypass_ctx = HookContextFactory.build_bypass_context(
                execution_id=_execution_id,
                run_id=run_id or '',
                node_id=bid,
                node_type=bnode.node_type if bnode else None,
                node_class=bnode.__class__.__name__ if bnode else None,
                reason="upstream_error",
                metadata={"upstream_error_node": failed_node_id, **phase_metadata(failed_node_id)},
            )
            await hooks.invoke("on_node_bypass", bypass_ctx, reason="upstream_error")

    # Attached Hooks run inline during edge delivery, before the target can
    # become ready. They must not also race an ordinary scheduler task, or wait
    # for a real incoming edge that may be delivered later by the same source.
    async def execute_edge_hook(hook_node_id: str) -> None:
        nonlocal edge_hooks_started_at, edge_hooks_elapsed
        if hook_node_id in running_edge_hooks:
            logger.warning("Skipping recursive edge Hook %s", hook_node_id)
            return
        if not running_edge_hooks:
            edge_hooks_started_at = time.monotonic()
            edge_hooks_idle.clear()
        running_edge_hooks.add(hook_node_id)
        hook_node = nodes[hook_node_id]
        hook_node._response = None
        hook_node.outputs.clear()
        try:
            await execute_single_node(hook_node_id, wait_for_inputs=False)
        finally:
            running_edge_hooks.remove(hook_node_id)
            if not running_edge_hooks:
                edge_hooks_elapsed += time.monotonic() - edge_hooks_started_at
                edge_hooks_started_at = None
                edge_hooks_idle.set()

    dispatcher.edge_hook_runner = execute_edge_hook

    # ── loops ────────────────────────────────────────────────────────────
    def phase_label(node_id: str, frames: tuple) -> str:
        """The durable phase of a node invocation (recorded node state is matched on it)."""
        if frames:
            return 'loop:iteration:' + '/'.join(str(index) for _, index in frames)
        return 'loop:post' if node_id in loop_plan.post_nodes else 'loop:static'

    def phase_metadata(node_id: str) -> Dict[str, Any]:
        """Bypass hook metadata naming the loop phase (nothing in a graph without loops)."""
        if not loop_plan.loops:
            return {}
        frames = _loop_frames.get()
        if frames:
            metadata: Dict[str, Any] = {"phase": "iteration", "iteration": frames[-1][1]}
            if len(frames) > 1:
                metadata["iterations"] = [index for _, index in frames]
            return metadata
        return {"phase": "post_loop" if node_id in loop_plan.post_nodes else "static"}

    interruption: List[BaseException] = []
    # Requests waiting for an answer, and the nodes that raised them (or ran them).
    interrupts: List[Dict[str, Any]] = []
    interrupted_nodes: Set[str] = set()

    def interrupt(error: BaseException) -> None:
        """A node's own work was cancelled (the execution was stopped or interrupted): stop the run."""
        if interruption:
            return
        interruption.append(error)
        for task in tasks.values():
            if not task.done():
                task.cancel()

    def spawn(node_id: str, frames: tuple) -> asyncio.Task:
        """One node task; ``frames`` names the loop iterations it runs in."""
        async def run() -> None:
            _loop_frames.set(frames)
            # Set even without loops: an inner flow's nodes never take the phase of the node running them.
            set_execution_phase(phase_label(node_id, frames) if loop_plan.loops else None)
            try:
                await execute_single_node(node_id)
            except asyncio.CancelledError as error:
                if asyncio.current_task().cancelling() == 0:
                    # Raised by the node's work, not sent by this executor.
                    interrupt(error)
                raise
        return asyncio.create_task(run(), name=f"node_{node_id}")

    async def skip_body(loop_id: str, observer_reason: str, hook_reason: str, metadata: Dict[str, Any]) -> None:
        """A loop that does not iterate: its body nodes not yet settled are bypassed and reported."""
        for body_id in [node_id for node_id in nodes if node_id in loop_plan.bodies[loop_id]]:
            if dispatcher.get_state(body_id) in (NodeState.BYPASSED, NodeState.COMPLETED, NodeState.ERROR):
                continue
            dispatcher.set_state(body_id, NodeState.BYPASSED)
            body_node = nodes[body_id]
            node_type = getattr(body_node, 'node_type', 'unknown') or 'unknown'
            if observer_registry.is_active:
                await observer_registry.observer_for(body_id, body_node).on_node_bypass(
                    node_id=body_id, node_type=node_type, node_class=type(body_node).__name__,
                    reason=observer_reason)
            if hooks is not None and not hooks.is_empty():
                from magic_agents.hooks.context_factory import HookContextFactory
                context = HookContextFactory.build_bypass_context(
                    execution_id=_execution_id, run_id=run_id or '', node_id=body_id, node_type=node_type,
                    node_class=type(body_node).__name__, reason=hook_reason, metadata=dict(metadata))
                await hooks.invoke("on_node_bypass", context, reason=hook_reason)

    def reset_iteration(loop_id: str) -> None:
        """Before an item: the body forgets the previous item; inputs from before the loop stay."""
        edges = loop_plan.iteration_edges[loop_id]
        by_target: Dict[str, Set[str]] = {}
        for edge in edges:
            by_target.setdefault(edge.target, set()).add(edge.id)
        dispatcher.reset_iteration(loop_plan.bodies[loop_id], by_target)
        for body_id in loop_plan.bodies[loop_id]:
            body_node = nodes[body_id]
            body_node._response = None
            body_node.outputs.clear()
            if hasattr(body_node, 'selected_handle'):
                body_node.selected_handle = None
            if hasattr(body_node, 'generated'):
                body_node.generated = ''
        connections = dispatcher.invocation_control.connections
        for edge in edges:
            if edge.id in connections:
                continue
            target = nodes[edge.target]
            target.inputs.pop(edge.targetHandle, None)
            callers = getattr(target, "_control_callers", None)
            if callers:
                callers.pop(edge.id, None)

    def feedback_value(loop_id: str, values: Dict[str, Any]) -> Any:
        """The iteration's feedback: the value its feedback edge delivered, or None.

        With several feedback edges, the last one in graph order that delivered.
        """
        delivered = [values[edge.id] for edge in graph.edges if edge.id in values]
        value = delivered[-1] if delivered else None
        if isinstance(value, dict) and 'content' in value:
            value = value['content']
        return value

    async def run_iteration(loop_id: str, index: int, item: Any, total: int, start_time: float,
                            frames: tuple) -> Any:
        """Run the loop's body once on ``item``; return what was fed back (None when nothing was)."""
        loop_node = nodes[loop_id]
        await output_queue.put(emit_loop_progress(loop_id, index, total, item,
                                                  (time.time() - start_time) * 1000))
        iteration_start = time.time()
        await output_queue.put({"type": SYSTEM_EVENT_DEBUG, "content": {
            "event_type": "ITERATION_START", "loop_node_id": loop_id, "iteration": index,
            "total_items": total,
            "current_item_preview": str(item)[:100] if item is not None else None,
            "timestamp": datetime.now(UTC).isoformat()}})
        reset_iteration(loop_id)
        feedback_values[loop_id] = {}
        loop_node.inputs.pop(loop_node.INPUT_HANDLE_LOOP, None)
        loop_node._response = None
        loop_node.outputs.clear()
        loop_node.outputs[loop_node.OUTPUT_HANDLE_ITEM] = prepare_item_output(item, index)
        item_frames = frames + ((loop_id, index),)
        body_tasks = [spawn(node_id, item_frames) for node_id in loop_plan.owned[loop_id]
                      if node_id not in bound_hook_ids]
        try:
            frame_token = _loop_frames.set(item_frames)
            phase_token = set_execution_phase(phase_label(loop_id, item_frames))
            try:
                # Hooks attached to the item edges run in the iteration.
                await dispatcher.propagate_outputs(loop_id, loop_node.outputs)
            finally:
                reset_execution_phase(phase_token)
                _loop_frames.reset(frame_token)
            for delivery_event in dispatcher._delivery_events:
                await output_queue.put(delivery_event)
            dispatcher._delivery_events.clear()
            await asyncio.gather(*body_tasks)
        finally:
            for task in body_tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*body_tasks, return_exceptions=True)
        if interrupted_nodes & loop_plan.bodies[loop_id]:
            # The iteration waits for an answer: it is not complete, so a
            # continuation enters it again (the loop cursor stays on it).
            feedback_values.pop(loop_id, None)
            raise InterruptPending(())
        value = feedback_value(loop_id, feedback_values.pop(loop_id))
        await output_queue.put({"type": SYSTEM_EVENT_DEBUG, "content": {
            "event_type": "ITERATION_END", "loop_node_id": loop_id, "iteration": index,
            "duration_ms": round((time.time() - iteration_start) * 1000, 2),
            "timestamp": datetime.now(UTC).isoformat()}})
        return value

    async def run_loop(loop_id: str, lifecycle: _LoopLifecycle) -> None:
        """Run the loop's body once per item (or until its condition holds), then set its ``end`` output."""
        loop_node = nodes[loop_id]
        frames = _loop_frames.get()
        bound, delay = loop_node.run_settings()
        until = loop_node.until is not None
        if until:
            start = loop_node.start_value(bound)
        else:
            items = loop_node.items_to_iterate(bound)
        await lifecycle.start()
        cursor = lifecycle.cursor
        aggregate: List[Any] = []
        start_time = time.time()
        next_index = 0
        if cursor is not None:
            aggregate, start_time, next_index = await (
                cursor.prepare_until(start, bound, loop_node.until) if until else cursor.prepare(items, bound))
        iterated = next_index > 0
        running_loops[loop_id] = asyncio.Event()
        try:
            if until:
                logger.info("Loop %s repeating until its condition holds (at most %d iterations)", loop_id, bound)
                index = next_index
                item = aggregate[-1] if aggregate else start
                previous = (aggregate[-2] if len(aggregate) > 1 else start) if aggregate else None
                # A continuation keeps the decision the cursor recorded for the last
                # iteration (its condition may read the clock: now()).
                recorded = cursor.until_done() if cursor is not None and aggregate else None
                done = bool(aggregate) and (recorded if recorded is not None
                                            else loop_node.until_met(aggregate[-1], previous, index - 1))
                while not done:
                    if index >= bound:
                        dispatcher.settle(loop_plan.bodies[loop_id])
                        raise loop_node.unmet(index)
                    if index > 0 and delay:
                        # Cancelling the run cancels this task, which ends the wait.
                        await asyncio.sleep(delay)
                    if cursor is not None:
                        await cursor.iteration(index)
                    iterated = True
                    value = await run_iteration(loop_id, index, item, bound, start_time, frames)
                    aggregate.append(value)
                    try:
                        done = loop_node.until_met(value, item, index)
                    except Exception:
                        dispatcher.settle(loop_plan.bodies[loop_id])
                        raise
                    if cursor is not None:
                        await cursor.completed_iteration(index, aggregate, until_done=done)
                    item = value
                    index += 1
            else:
                logger.info("Loop %s iterating over %d items", loop_id, len(items))
                for index, item in enumerate(items):
                    if index < next_index:
                        continue
                    if index > 0 and delay:
                        await asyncio.sleep(delay)
                    if cursor is not None:
                        await cursor.iteration(index)
                    iterated = True
                    aggregate.append(await run_iteration(loop_id, index, item, len(items), start_time, frames))
                    if cursor is not None:
                        await cursor.completed_iteration(index, aggregate)
        finally:
            running_loops.pop(loop_id).set()
        if not iterated:
            await skip_body(loop_id, "loop_no_iterations", "not_ready", {"phase": "loop_no_iterations"})
        dispatcher.settle(loop_plan.bodies[loop_id])
        loop_node._response = None
        loop_node.outputs.clear()
        loop_node.outputs[loop_node.OUTPUT_HANDLE_END] = loop_node.prep(aggregate)
        await lifecycle.end()
        if cursor is not None:
            await cursor.post()

    # Ordinary node tasks wait for their inputs; attached Hooks are edge-owned;
    # loop body nodes are scheduled by their loop, once per item.
    tasks: Dict[str, asyncio.Task] = {}
    for node_id in nodes.keys():
        if node_id in bound_hook_ids or node_id in loop_plan.owner:
            continue
        tasks[node_id] = spawn(node_id, ())
    
    # Signal when all tasks complete
    all_done = asyncio.Event()
    
    async def wait_for_tasks():
        """Wait for all node tasks to complete."""
        nonlocal _graph_has_errors
        outcomes = await asyncio.gather(*tasks.values(), return_exceptions=True)
        if coordination_scope is not None and any(isinstance(outcome, BaseException) for outcome in outcomes):
            _graph_has_errors = True
        all_done.set()
        # Signal queue that no more items will be added
        await output_queue.put(None)
    
    # Start task waiter
    waiter = asyncio.create_task(wait_for_tasks())

    async def watch_coordination_failure():
        nonlocal _graph_has_errors
        try:
            await coordination_scope.watch_failure()
        except asyncio.CancelledError:
            raise
        except Exception as error:
            _graph_has_errors = True
            _node_failures['__coordination__'] = _failure_record(error)
            await output_queue.put({"type": SYSTEM_EVENT_DEBUG, "content": {
                "event_type": "COORDINATION_TERMINAL", "error_type": type(error).__name__,
                "error_code": getattr(error, 'code', 'coordination_failed'),
                "error_message": "Coordination admission closed; outstanding graph tasks were cancelled.",
            }})
            for task in tasks.values():
                if not task.done(): task.cancel()

    coordination_monitor = asyncio.create_task(watch_coordination_failure()) if coordination_scope is not None else None
    
    # Cancellation/closing the consumer must stop every owned node task.
    cancellation_error = None
    try:
        while True:
            try:
                item = await wait_for(output_queue.get(), timeout=1.0)
                if item is None:
                    break
                yield item
            except asyncio.TimeoutError:
                # Check if all done
                if all_done.is_set():
                    # Drain remaining queue items
                    while not output_queue.empty():
                        item = output_queue.get_nowait()
                        if item is not None:
                            yield item
                    break

        # Wait for waiter task
        await waiter
        if interruption:
            raise interruption[0]

    except (asyncio.CancelledError, GeneratorExit) as error:
        cancellation_error = error
        raise
    finally:
        # Keep cleanup in this task: nested generators own ContextVar tokens.
        # The HTTP disconnect scope may already be cancelled before the API
        # wrapper receives the exception, so protect the join at its source.
        with CancelScope(shield=True):
            owned_nodes = [*tasks.values(), *([coordination_monitor] if coordination_monitor else [])]
            for task in owned_nodes:
                if not task.done() and not task.cancelling():
                    task.cancel()
            # Do not cancel waiter as well: it awaits gather(*tasks), which
            # would send a second cancellation into each node's finally block.
            await asyncio.gather(waiter, *owned_nodes, return_exceptions=True)
            if coordination_scope is not None:
                await coordination_scope.close(cancelled=cancellation_error is not None or not all_done.is_set())
            if cancellation_error is not None and _graph_hook_context is not None:
                _graph_hook_context.timestamp = datetime.now(UTC)
                _graph_hook_context.duration_ms = (_graph_hook_context.timestamp - _exec_start_time).total_seconds() * 1000
                _graph_hook_context.error = cancellation_error
                _graph_hook_context.error_type = type(cancellation_error).__name__
                _graph_hook_context.error_message = str(cancellation_error)
                await hooks.invoke("on_graph_error", _graph_hook_context, error=cancellation_error)

    # === HOOK: on_graph_end / on_graph_error (AFTER all tasks complete, BEFORE return, Phase 4) ===
    # Spec requirement: on_graph_end fires for successful execution only.
    # on_graph_error fires when any node errored; on_graph_end is NOT invoked for failures.
    if _graph_hook_context is not None:
        _graph_hook_context.timestamp = datetime.now(UTC)
        _graph_hook_context.duration_ms = (_graph_hook_context.timestamp - _exec_start_time).total_seconds() * 1000
        _summary = dispatcher.get_execution_summary()
        _graph_hook_context.metadata["execution_summary"] = _summary
        if _graph_has_errors:
            _graph_hook_context.error_message = (
                f"Graph execution completed with {_summary['errors']} node error(s)"
            )
            _graph_hook_context.metadata["failed_nodes"] = _summary["states"].get("error", [])
            await hooks.invoke("on_graph_error", _graph_hook_context, error=RuntimeError(f"Graph execution failed: {_summary['errors']} node error(s)"))
        elif not interrupts:
            # A run waiting for answers has not ended: its continuation ends it.
            await hooks.invoke("on_graph_end", _graph_hook_context)
    
    # Finalize observer — emit graph_end event and summary
    _exec_end_time = datetime.now(UTC)
    _total_duration = (_exec_end_time - _exec_start_time).total_seconds() * 1000
    _summary = dispatcher.get_execution_summary()
    
    if observer_registry.is_active:
        await observer_registry.graph_observer.on_graph_end(
            graph_type=graph.type,
            execution_id=_execution_id,
            total_duration_ms=_total_duration,
            node_count=len(nodes),
            executed_count=_summary.get("completed", 0),
            bypassed_count=_summary.get("bypassed", 0),
            failed_count=_summary.get("errors", 0),
        )

    if coordination_scope is not None:
        coordination_scope.finish_graph(succeeded=not _graph_has_errors)
    _fill_result(result, has_errors=_graph_has_errors, summary=_summary, node_errors=_node_failures)
    if result is not None and interrupts:
        result["interrupts"] = [dict(request) for request in interrupts]

    logger.info(
        "Execution complete: %d completed, %d bypassed, %d errors",
        _summary.get("completed", 0),
        _summary.get("bypassed", 0),
        _summary.get("errors", 0),
    )
    
    logger.info("Finished reactive execution")
    if interrupts and not _graph_has_errors:
        # Raised to the graph's owner: the top run ends blocked (recorder), an
        # inner flow stops the node that runs it.
        raise InterruptPending(interrupts)
