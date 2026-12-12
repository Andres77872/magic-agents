"""
GraphEventDispatcher - Coordinates event flow between nodes.

This is the central coordinator that enables reactive parallel execution.
It manages:
- Input/output routing between nodes
- Bypass event propagation for conditional paths
- Node state tracking
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable, Dict, List, Set, Optional
from enum import Enum
from dataclasses import dataclass, field

from magic_agents.execution.input_tracker import NodeInputTracker, InputInfo
from magic_agents.models.factory.EdgeNodeModel import EdgeNodeModel

logger = logging.getLogger(__name__)


class NodeState(Enum):
    """State machine for node execution."""
    PENDING = "pending"       # Waiting for inputs
    READY = "ready"          # All inputs received, ready to execute
    EXECUTING = "executing"  # Currently running
    COMPLETED = "completed"  # Finished successfully
    BYPASSED = "bypassed"    # Skipped due to conditional bypass
    ERROR = "error"          # Execution failed
    INTERRUPTED = "interrupted"  # Waits for an answer (interrupt), or depends on a node that does


@dataclass
class NodeExecution:
    """Tracks execution state and outputs for a node."""
    node_id: str
    state: NodeState = NodeState.PENDING
    outputs: Dict[str, Any] = field(default_factory=dict)
    error: Optional[Exception] = None
    task: Optional[asyncio.Task] = None


class GraphEventDispatcher:
    """
    Coordinates event flow between nodes for reactive execution.
    
    This class builds dependency maps at initialization and provides
    methods to dispatch inputs, propagate bypasses, and track state.
    
    Key responsibilities:
    1. Build incoming/outgoing edge maps for quick lookup
    2. Create input trackers for each node
    3. Route outputs from completed nodes to downstream nodes
    4. Propagate bypass events through conditional paths
    5. Track overall execution state
    """
    
    def __init__(
        self,
        nodes: Dict[str, Any],
        edges: List[EdgeNodeModel],
        max_concurrent: int = 10,
        timeout: float = 60.0,
        execution_id: str = "",
        run_id: str = "",
        edge_hook_runner: Optional[Callable[[str], Awaitable[None]]] = None,
    ):
        """
        Initialize the event dispatcher.
        
        Args:
            nodes: Dictionary of node_id -> Node instance
            edges: List of EdgeNodeModel defining connections
            max_concurrent: Maximum concurrent node executions
            timeout: Timeout for waiting on inputs (seconds)
            execution_id: Graph execution ID for hook traceability.
            run_id: Run ID for hook traceability.
            edge_hook_runner: Executor callback that finishes an attached Hook
                before its edge's original input is delivered.
        """
        self.nodes = nodes
        self.edges = edges
        self.max_concurrent = max_concurrent
        self.timeout = timeout
        self._execution_id = execution_id
        self._run_id = run_id
        self._sequence_counter: int = 0
        self._delivery_events = []
        self.edge_hook_runner = edge_hook_runner
        # Loop feedback edges ({edge id: loop id}): their values go to
        # ``feedback_sink(edge, content)`` (the running iteration), never to a
        # tracker; the loop runs before they deliver.
        self._feedback: Dict[str, str] = {}
        self.feedback_sink: Optional[Callable[[EdgeNodeModel, Any], Awaitable[None]]] = None
        # Every state each node reached (a loop body node runs once per item).
        self._history: Dict[str, Set[NodeState]] = {}
        from magic_agents.hooks.invocation_control import InvocationControl
        self.invocation_control = InvocationControl(nodes, edges, timeout=timeout,
            execution_id=execution_id, run_id=run_id)
        
        # Build dependency maps
        self._incoming: Dict[str, List[EdgeNodeModel]] = {}
        self._outgoing: Dict[str, List[EdgeNodeModel]] = {}
        self._build_edge_maps()
        # What each node's consumers wait on. A node that reports an error and
        # leaves one of these undelivered fails like a raising node.
        for node_id, node in nodes.items():
            if hasattr(node, '_connected_outputs'):
                node._connected_outputs = frozenset(
                    edge.sourceHandle for edge in self._outgoing.get(node_id, []))

        # Create input trackers for each node
        self._trackers: Dict[str, NodeInputTracker] = {}
        self._build_trackers()
        
        # Track node execution state
        self._executions: Dict[str, NodeExecution] = {
            node_id: NodeExecution(node_id=node_id)
            for node_id in nodes.keys()
        }
        
        # Concurrency control
        self._semaphore = asyncio.Semaphore(max_concurrent)
        
        # Output queue for streaming results
        self._output_queue: asyncio.Queue = asyncio.Queue()
        
        logger.debug(
            "GraphEventDispatcher initialized: %d nodes, %d edges",
            len(nodes), len(edges)
        )
    
    def _build_edge_maps(self):
        """Build incoming and outgoing edge maps for quick lookup."""
        for edge in self.edges:
            if edge.id in self.invocation_control.connections:
                continue
            # Incoming edges (edges where this node is the target)
            self._incoming.setdefault(edge.target, []).append(edge)
            # Outgoing edges (edges where this node is the source)
            self._outgoing.setdefault(edge.source, []).append(edge)
    
    def _build_trackers(self):
        """
        Create input trackers for each node based on incoming edges.
        
        CRITICAL FIX: Passes edge.id to InputInfo, enabling edge-level tracking
        for fan-in scenarios. Each edge gets tracked independently.
        """
        for node_id in self.nodes.keys():
            incoming = self._incoming.get(node_id, [])
            
            # Build expected inputs from incoming edges - KEY CHANGE: include edge.id
            expected_inputs = [
                InputInfo(
                    edge_id=edge.id,           # PRIMARY KEY for tracking
                    handle=edge.targetHandle,  # Routing key
                    source_node=edge.source,
                    source_handle=edge.sourceHandle
                )
                for edge in incoming
            ]

            # A declarative edge hook is not a normal graph edge targeting the
            # NodeHook.  Without an explicit dependency, an otherwise unconnected
            # hook node is treated as a source and may execute before the edge is
            # traversed.  Track each configured hook trigger as a virtual incoming
            # edge so the hook waits for its HookContext instead of racing the
            # source node.
            hook_node = self.nodes.get(node_id)
            hook_context_handle = getattr(
                hook_node, "INPUT_HANDLE_HOOK_CONTEXT", None
            )
            if hook_context_handle:
                expected_inputs.extend(
                    InputInfo(
                        edge_id=self._hook_trigger_edge_id(edge.id, node_id),
                        handle=hook_context_handle,
                        source_node=edge.source,
                        source_handle=edge.sourceHandle,
                    )
                    for edge in self.edges
                    if edge.hooks
                    and edge.hooks.enabled
                    and edge.hooks.hook_node_id == node_id
                )
            
            self._trackers[node_id] = NodeInputTracker(
                node_id=node_id,
                expected_inputs=expected_inputs
            )
            # Context inputs (registry ports declared ``context``) never make the node run on their own.
            context_handles = getattr(hook_node, 'CONTEXT_INPUTS', None) or ()
            if context_handles:
                self._trackers[node_id].set_context_edges(
                    [edge.id for edge in incoming if edge.targetHandle in context_handles])

            logger.debug(
                "Node %s tracker: expects %d inputs from edges %s",
                node_id,
                len(expected_inputs),
                [i.edge_id for i in expected_inputs]
            )

    @staticmethod
    def _hook_trigger_edge_id(edge_id: str, hook_node_id: str) -> str:
        """Return the tracker key for one declarative edge-hook trigger."""

        return f"__edge_hook__:{edge_id}:{hook_node_id}"

    def get_bound_hook_ids(self) -> Set[str]:
        """Hooks scheduled by an enabled edge instead of as ordinary nodes."""
        return self.invocation_control.hook_ids | self.invocation_control.on_demand | {
            edge.hooks.hook_node_id
            for edge in self.edges
            if edge.hooks
            and edge.hooks.enabled
            and edge.hooks.hook_node_id in self.nodes
            and hasattr(self.nodes[edge.hooks.hook_node_id], "INPUT_HANDLE_HOOK_CONTEXT")
        }

    def get_hook_dependency_edges(self) -> List[EdgeNodeModel]:
        """Virtual source-to-Hook edges for scheduling, never payload routing."""
        bound_hook_ids = self.get_bound_hook_ids()
        return [
            EdgeNodeModel(
                id=self._hook_trigger_edge_id(edge.id, edge.hooks.hook_node_id),
                source=edge.source,
                sourceHandle=edge.sourceHandle,
                target=edge.hooks.hook_node_id,
                targetHandle=self.nodes[edge.hooks.hook_node_id].INPUT_HANDLE_HOOK_CONTEXT,
            )
            for edge in self.edges
            if edge.hooks and edge.hooks.enabled
            and edge.hooks.hook_node_id in bound_hook_ids
        ]

    async def _bypass_edge_hook_trigger(
        self,
        edge_id: Optional[str],
    ) -> Optional[str]:
        """Account for a hook whose edge was bypassed and return its node ID."""

        if edge_id is None:
            return None
        edge = next((candidate for candidate in self.edges if candidate.id == edge_id), None)
        if not edge or not edge.hooks or not edge.hooks.enabled:
            return None
        hook_node_id = edge.hooks.hook_node_id
        if not hook_node_id:
            return None
        tracker = self._trackers.get(hook_node_id)
        if tracker is not None:
            await tracker.receive_bypass(
                edge_id=self._hook_trigger_edge_id(edge.id, hook_node_id)
            )
            if (
                tracker.is_bypassed
                and self.get_state(hook_node_id)
                not in (NodeState.BYPASSED, NodeState.COMPLETED, NodeState.ERROR)
            ):
                self.set_state(hook_node_id, NodeState.BYPASSED)
                return hook_node_id

        return None
    
    def get_source_nodes(self) -> List[str]:
        """Get nodes with no incoming edges (entry points)."""
        return [
            node_id for node_id in self.nodes.keys()
            if not self._incoming.get(node_id)
        ]
    
    def get_tracker(self, node_id: str) -> Optional[NodeInputTracker]:
        """Get the input tracker for a node."""
        return self._trackers.get(node_id)
    
    def get_state(self, node_id: str) -> NodeState:
        """Get the current state of a node."""
        if node_id in self._executions:
            return self._executions[node_id].state
        return NodeState.PENDING
    
    def set_state(self, node_id: str, state: NodeState):
        """Set the state of a node."""
        if node_id in self._executions:
            old_state = self._executions[node_id].state
            self._executions[node_id].state = state
            self._history.setdefault(node_id, set()).add(state)
            logger.debug("Node %s: %s -> %s", node_id, old_state.value, state.value)

    # ── loops ────────────────────────────────────────────────────────────
    def configure_loops(self, feedback: Dict[str, str], trigger_edges: Dict[str, Set[str]]) -> None:
        """Loop feedback edges leave their loop's tracker; body nodes get their trigger edges."""
        self._feedback = dict(feedback)
        for loop_id in set(feedback.values()):
            tracker = self._trackers.get(loop_id)
            if tracker is not None:
                tracker.exclude_edges([edge_id for edge_id, owner in feedback.items() if owner == loop_id])
        for node_id, edge_ids in trigger_edges.items():
            tracker = self._trackers.get(node_id)
            if tracker is not None:
                tracker.set_trigger_edges(edge_ids)

    def reset_iteration(self, node_ids, edge_ids_by_target: Dict[str, Set[str]]) -> None:
        """Make a loop body ready for its next item: pending state, the iteration's edges forgotten."""
        for node_id in node_ids:
            if node_id in self._executions:
                self._executions[node_id].state = NodeState.PENDING
            tracker = self._trackers.get(node_id)
            if tracker is not None:
                tracker.reset_edges(edge_ids_by_target.get(node_id, ()))

    def settle(self, node_ids) -> None:
        """After a loop: a body node failed if it failed for any item, else completed if it ran for any."""
        for node_id in node_ids:
            history = self._history.get(node_id, set())
            for state in (NodeState.ERROR, NodeState.COMPLETED, NodeState.BYPASSED):
                if state in history:
                    self._executions[node_id].state = state
                    break
    
    async def dispatch_input(
        self,
        target_node_id: str,
        handle: str,
        content: Any,
        edge_id: Optional[str] = None,
    ):
        """
        Deliver input to a node's handle.
        
        Args:
            target_node_id: ID of the receiving node
            handle: Target handle name
            content: The content to deliver
            edge_id: Exact incoming graph edge, when known.
        """
        if target_node_id not in self._trackers:
            logger.warning("Unknown target node: %s", target_node_id)
            return
        
        tracker = self._trackers[target_node_id]
        node = self.nodes.get(target_node_id)
        
        from magic_agents.execution.recorder import current_scope
        core = current_scope()
        if core is not None:
            await core.record('delivery', {'edge_id': edge_id or target_node_id + ':' + handle,
                'target_node_id': target_node_id, 'handle': handle,
                'value': core.recorder.encode(content)})

        # Record each edge before assembling variadic tool inputs. Assigning
        # directly by handle would silently replace another tool on that slot.
        await tracker.receive_input(handle, content, edge_id=edge_id)
        if node:
            edge = next((value for value in self.edges if value.id == edge_id), None)
            if edge is not None:
                callers = getattr(node, "_control_callers", {})
                callers[edge.id] = {"node_id": edge.source, "edge_id": edge.id}
                node._control_callers = callers
            tool_prefix = getattr(node, 'INPUT_TOOL_PREFIX', '')
            if getattr(node, 'INPUT_HANDLER_SKILLS', None) is not None and handle == node.INPUT_HANDLER_SKILLS:
                received = tracker.get_all_inputs_by_edge()
                values = [received[edge.id] for edge in self._incoming.get(target_node_id, [])
                          if edge.targetHandle == handle and edge.id in received
                          and edge.id not in tracker.bypassed_edges]
                node.inputs[handle] = values[0] if len(values) == 1 else tuple(values)
            elif handle in (getattr(node, 'collected_inputs', None) or ()):
                # An input that takes every connected edge: the list of their values, in edge order.
                received = tracker.get_all_inputs_by_edge()
                node.inputs[handle] = [received[edge.id] for edge in self._incoming.get(target_node_id, [])
                                       if edge.targetHandle == handle and edge.id in received
                                       and edge.id not in tracker.bypassed_edges]
            elif getattr(node, 'node_type', None) == 'llm' and tool_prefix and handle.startswith(tool_prefix):
                received = tracker.get_all_inputs_by_edge()
                values = [received[edge.id] for edge in self._incoming.get(target_node_id, [])
                          if edge.targetHandle == handle and edge.id in received]
                if values:
                    node.inputs[handle] = values[0] if len(values) == 1 else values
            else:
                node.inputs[handle] = content
    
    async def dispatch_bypass(self, target_node_id: str, handle: str = None):
        """
        Notify a node that an input is bypassed.
        
        Args:
            target_node_id: ID of the receiving node
            handle: Specific handle to bypass, or None for all
        """
        if target_node_id not in self._trackers:
            return
        
        node = self.nodes.get(target_node_id)
        skills_handle = getattr(node, 'INPUT_HANDLER_SKILLS', None)
        if skills_handle is not None and (handle is None or handle == skills_handle):
            node.inputs.pop(skills_handle, None)
        await self._trackers[target_node_id].receive_bypass(handle)

    async def dispatch_edge_hook(
        self,
        edge: EdgeNodeModel,
        source_node_id: str,
        content: Any,
        *,
        notify_tracker: bool = True,
    ) -> Optional[str]:
        """Deliver one traversed edge context to its configured NodeHook.

        The normal reactive executor notifies the hook's virtual input tracker.
        The loop executor owns scheduling explicitly and therefore only needs
        the fresh context placed on the hook node for each traversal.

        Returns:
            The hook node ID when a valid enabled hook was dispatched, else None.
        """

        if not edge.hooks or not edge.hooks.enabled or not edge.hooks.hook_node_id:
            return None

        hook_node_id = edge.hooks.hook_node_id
        if hook_node_id in self.invocation_control.hook_ids:
            return None
        hook_node = self.nodes.get(hook_node_id)
        if not hook_node or not hasattr(hook_node, "INPUT_HANDLE_HOOK_CONTEXT"):
            return None

        self._sequence_counter += 1
        source_node = self.nodes.get(source_node_id)
        from magic_agents.hooks.context_factory import HookContextFactory

        hook_context = HookContextFactory.build_edge_context(
            execution_id=self._execution_id,
            run_id=self._run_id,
            node_id=source_node_id,
            node_type=(
                getattr(source_node, "node_type", "unknown")
                if source_node
                else "unknown"
            ),
            node_class=source_node.__class__.__name__ if source_node else "",
            sequence_number=self._sequence_counter,
            source=source_node_id,
            target=edge.target,
            content=source_node._safe_value(content) if source_node and getattr(source_node, 'node_type', None) == 'skills' else content,
            source_handle=edge.sourceHandle,
            target_handle=edge.targetHandle,
        )
        if edge.hooks.timeout_override is not None:
            hook_context.metadata['timeout_override'] = edge.hooks.timeout_override
        hook_node.inputs[hook_node.INPUT_HANDLE_HOOK_CONTEXT] = hook_context

        if notify_tracker:
            await self.dispatch_input(
                hook_node_id,
                hook_node.INPUT_HANDLE_HOOK_CONTEXT,
                hook_context,
                edge_id=self._hook_trigger_edge_id(edge.id, hook_node_id),
            )

        return hook_node_id
    
    async def propagate_outputs(self, source_node_id: str, outputs: Dict[str, Any]):
        """
        Propagate a node's outputs to all downstream nodes.
        
        An attached Hook receives the traversal context first. The executor
        finishes its callback before the original input reaches the target.
        Hook return values are separate outputs and do not replace this input.
        
        Args:
            source_node_id: ID of the node that produced outputs
            outputs: Dictionary of output handle -> content
        """
        for edge in self._outgoing.get(source_node_id, []):
            source_handle = edge.sourceHandle
            
            if source_handle in outputs:
                output = outputs[source_handle]
                # Extract content from prep() wrapper if present
                if isinstance(output, dict) and 'content' in output:
                    content = output['content']
                else:
                    content = output
                
                hook_node_id = await self.dispatch_edge_hook(edge, source_node_id, content)
                if hook_node_id is not None and self.edge_hook_runner is not None:
                    await self.edge_hook_runner(hook_node_id)

                assign, content, record = await self.invocation_control.prepare_delivery(edge, content)
                if record is not None:
                    self._delivery_events.append({"type": "debug", "content": {"event_type": "HOOK_RESULT",
                        "node_id": edge.target, "data": {"execution": record}}})
                if edge.id in self._feedback:
                    if assign and self.feedback_sink is not None:
                        await self.feedback_sink(edge, content)
                    continue
                if not assign:
                    self._clear_bypassed_skills_input(edge.target, edge.id)
                    await self._trackers[edge.target].receive_bypass(edge_id=edge.id)
                    continue
                await self.dispatch_input(
                    edge.target,
                    edge.targetHandle,
                    content,
                    edge_id=edge.id,
                )
                
                logger.debug(
                    "Propagated %s.%s -> %s.%s",
                    source_node_id, source_handle,
                    edge.target, edge.targetHandle
                )
    
    async def propagate_conditional_bypass(
        self,
        conditional_node_id: str,
        selected_handle: str
    ) -> Dict[str, Any]:
        """
        Enhanced bypass propagation with fan-out support.
        
        When a conditional selects a handle:
        1. All edges with selected_handle -> targets EXECUTE
        2. All edges with other handles -> targets get BYPASS signal
        
        Handles fan-out correctly: if multiple edges share the same
        sourceHandle, all their targets will be treated the same way.
        
        Args:
            conditional_node_id: ID of the conditional node
            selected_handle: The handle that was selected (not bypassed)
            
        Returns:
            Dict with selected_handle, active_targets, and bypassed_targets
        """
        outgoing = self._outgoing.get(conditional_node_id, [])
        
        # Group targets by their selection status
        selected_targets = set()
        bypassed_targets = set()
        
        for edge in outgoing:
            if edge.sourceHandle == selected_handle:
                selected_targets.add(edge.target)
                logger.debug(
                    "Active path: %s.%s -> %s",
                    conditional_node_id, edge.sourceHandle, edge.target
                )
            else:
                bypassed_targets.add(edge.target)
                logger.debug(
                    "Bypass path: %s.%s -> %s",
                    conditional_node_id, edge.sourceHandle, edge.target
                )
        
        # Handle special case: target appears in both selected and bypassed
        # (shouldn't happen in well-formed graphs, but be defensive)
        # If a target is reachable via selected handle, don't bypass it
        bypassed_targets -= selected_targets
        
        # Account for each non-selected edge independently. A target may also
        # receive a selected edge (fan-in convergence), in which case only the
        # inactive edge is bypassed and the target remains eligible to execute.
        for edge in outgoing:
            if edge.sourceHandle != selected_handle:
                await self._recursive_bypass(edge.target, edge_id=edge.id)
        
        return {
            "selected_handle": selected_handle,
            "active_targets": list(selected_targets),
            "bypassed_targets": list(bypassed_targets)
        }
    
    async def bypass_outgoing_edges(self, node_id: str, *, emitted: Optional[Dict[str, Any]] = None,
                                    only: Optional[Set[str]] = None) -> None:
        """Mark every outgoing edge of a node skipped for lack of inputs as bypassed.

        Such a node never emits, so none of its edges can deliver. Targets are
        left to their own scheduling: each becomes ready once all its inputs are
        accounted for and then reports (and propagates) its own bypass. Without
        this, consumers of a skipped node waited until the graph timeout.

        With ``emitted`` (the outputs of a node that completed), only the edges
        from outputs it did not emit: they will never deliver either. ``only``
        limits it to these edge ids.
        """
        for edge in self._outgoing.get(node_id, []):
            if emitted is not None and edge.sourceHandle in emitted:
                continue
            if only is not None and edge.id not in only:
                continue
            bypassed_hook_id = await self._bypass_edge_hook_trigger(edge.id)
            if bypassed_hook_id is not None:
                for hook_edge in self._outgoing.get(bypassed_hook_id, []):
                    await self._recursive_bypass(hook_edge.target, edge_id=hook_edge.id)
            if edge.id in self._feedback:
                continue  # the iteration's feedback slot stays empty
            if self.get_state(edge.target) in (NodeState.BYPASSED, NodeState.COMPLETED, NodeState.ERROR):
                continue
            tracker = self._trackers.get(edge.target)
            if tracker is None:
                continue
            self._clear_bypassed_skills_input(edge.target, edge.id)
            await tracker.receive_bypass(edge_id=edge.id)

    async def handle_bypass_all_signal(self, node_id: str):
        """
        Handle BYPASS_ALL signal from conditional (error case).
        
        When a conditional emits BYPASS_ALL, all its downstream
        nodes should be bypassed regardless of the handle.
        
        Args:
            node_id: ID of the node that emitted BYPASS_ALL
        """
        logger.warning("Node %s emitted BYPASS_ALL signal, bypassing all downstream", node_id)
        for edge in self._outgoing.get(node_id, []):
            await self._recursive_bypass(edge.target, edge_id=edge.id)
    
    async def _recursive_bypass(
        self,
        node_id: str,
        edge_id: Optional[str] = None,
    ):
        """
        Recursively bypass a node and all its downstream nodes.
        
        A node is bypassed if ALL its incoming edges are bypassed. When an
        originating edge is known, only that edge is marked; this preserves
        active fan-in paths that converge on the same downstream node.
        """
        bypassed_hook_id = await self._bypass_edge_hook_trigger(edge_id)
        if bypassed_hook_id is not None:
            for hook_edge in self._outgoing.get(bypassed_hook_id, []):
                await self._recursive_bypass(
                    hook_edge.target,
                    edge_id=hook_edge.id,
                )
        if edge_id in self._feedback:
            return  # the iteration's feedback slot stays empty

        if self.get_state(node_id) in (NodeState.BYPASSED, NodeState.COMPLETED):
            return
        
        tracker = self._trackers.get(node_id)
        if not tracker:
            return
        
        self._clear_bypassed_skills_input(node_id, edge_id)
        await tracker.receive_bypass(edge_id=edge_id)
        
        # If the node should bypass (all inputs bypassed)
        if tracker.is_bypassed:
            self.set_state(node_id, NodeState.BYPASSED)
            
            # Recursively bypass downstream
            for edge in self._outgoing.get(node_id, []):
                await self._recursive_bypass(edge.target, edge_id=edge.id)
    
    async def propagate_error_bypass(
        self,
        source_node_id: str,
    ) -> List[str]:
        """Propagate BYPASS along the failed node's edges after an upstream error.
        
        When a node fails, its outgoing edges will never deliver, so each of
        them is marked bypassed (edge-scoped, like conditional and BYPASS_ALL
        bypass) to prevent indefinite hangs. A downstream node is bypassed
        only once ALL its incoming edges are bypassed; a fan-in node keeps
        waiting for its other in-flight inputs and runs once with what
        arrived, whatever the order in which its producers finish. Bypassed
        nodes recurse the same way to their own targets.
        
        This differs from _recursive_bypass in that it's triggered by node
        ERROR (not conditional routing), also stops at nodes that already
        failed, and returns the list of bypassed node IDs for hook
        invocation (reason ``upstream_error``) by the executor.
        
        Args:
            source_node_id: The node that encountered an error. Each of its
                          outgoing edges is bypassed; reachable nodes are
                          bypassed once none of their inputs can arrive.
                          
        Returns:
            List of node IDs that were marked as BYPASSED.
        """
        bypassed: List[str] = []
        
        # Start from direct downstream of the error source
        for edge in self._outgoing.get(source_node_id, []):
            await self._error_bypass_collect(
                edge.target, bypassed, edge_id=edge.id
            )
        
        return bypassed
    
    async def _error_bypass_collect(
        self,
        node_id: str,
        bypassed: List[str],
        edge_id: Optional[str] = None,
    ) -> None:
        """Bypass one edge into ``node_id``; recurse when the node is fully bypassed.
        
        Args:
            node_id: Target of the edge that can no longer deliver.
            bypassed: Accumulator list for bypassed node IDs.
            edge_id: The edge to bypass. Other, still in-flight edges into the
                same target are left alone so their values are not lost.
        """
        bypassed_hook_id = await self._bypass_edge_hook_trigger(edge_id)
        if bypassed_hook_id is not None and bypassed_hook_id not in bypassed:
            bypassed.append(bypassed_hook_id)
            for hook_edge in self._outgoing.get(bypassed_hook_id, []):
                await self._error_bypass_collect(
                    hook_edge.target,
                    bypassed,
                    edge_id=hook_edge.id,
                )
        if edge_id in self._feedback:
            return  # the iteration's feedback slot stays empty

        if self.get_state(node_id) in (NodeState.BYPASSED, NodeState.COMPLETED, NodeState.ERROR):
            return
        
        tracker = self._trackers.get(node_id)
        if not tracker:
            return
        
        self._clear_bypassed_skills_input(node_id, edge_id)
        # Only the edge from the failed (or bypassed) source can no longer
        # deliver; a fan-in sibling that is still running keeps its slot.
        await tracker.receive_bypass(edge_id=edge_id)
        
        if tracker.is_bypassed:
            self.set_state(node_id, NodeState.BYPASSED)
            
            bypassed.append(node_id)
            
            # Recurse downstream
            for edge in self._outgoing.get(node_id, []):
                await self._error_bypass_collect(
                    edge.target, bypassed, edge_id=edge.id
                )
    
    def _clear_bypassed_skills_input(self, node_id, edge_id):
        node = self.nodes.get(node_id)
        edge = next((item for item in self.edges if item.id == edge_id), None)
        if node is not None and edge is not None and getattr(node, 'INPUT_HANDLER_SKILLS', None) is not None and edge.targetHandle == node.INPUT_HANDLER_SKILLS:
            from magic_agents.skills import SkillPromptBundle
            value = node.inputs.get(edge.targetHandle)
            bundles = list(value) if isinstance(value, (tuple, list)) else [value]
            retained = [bundle for bundle in bundles if not isinstance(bundle, SkillPromptBundle)
                        or bundle.source_node_id != edge.source]
            if retained:
                node.inputs[edge.targetHandle] = retained[0] if len(retained) == 1 else tuple(retained)
            else:
                node.inputs.pop(edge.targetHandle, None)

    def get_ready_nodes(self) -> List[str]:
        """Get list of nodes that are ready to execute."""
        ready = []
        for node_id, tracker in self._trackers.items():
            state = self.get_state(node_id)
            if state == NodeState.PENDING and tracker.is_ready:
                if tracker.should_execute:
                    ready.append(node_id)
        return ready
    
    def all_completed(self) -> bool:
        """Check if all nodes have completed or been bypassed."""
        for node_id in self.nodes.keys():
            state = self.get_state(node_id)
            if state not in (NodeState.COMPLETED, NodeState.BYPASSED, NodeState.ERROR):
                return False
        return True
    
    def get_execution_summary(self) -> Dict[str, Any]:
        """Get a summary of execution state."""
        states = {}
        for state in NodeState:
            states[state.value] = []
        
        for node_id, execution in self._executions.items():
            states[execution.state.value].append(node_id)
        
        return {
            "total": len(self.nodes),
            "states": states,
            "completed": len(states[NodeState.COMPLETED.value]),
            "bypassed": len(states[NodeState.BYPASSED.value]),
            "errors": len(states[NodeState.ERROR.value]),
            "pending": len(states[NodeState.PENDING.value]),
        }
