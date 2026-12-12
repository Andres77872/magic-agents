from typing import Callable, Optional, TYPE_CHECKING, Any
import copy
import json
from contextlib import aclosing
import logging
import uuid
from datetime import datetime, UTC

# from magic_agents.agt_flow import build, execute_graph
from magic_agents.models.factory.Nodes import InnerNodeModel
from magic_agents.models.factory.Nodes.ConditionalNodeModel import ConditionalSignalTypes
from magic_agents.node_system.Node import Node
from magic_agents.registry import (NodeDefinition, NodeMode, Port, PortFamily, PortType as T, field_truthy,
                                   register_node)
from magic_agents.spec.subgraph import (INPUT_HANDLE_PREFIX, NOT_ARGUMENT_TYPES, OUTPUT_HANDLE_PREFIX,
                                        collected_inputs, derive_inner_ports, named_inputs, named_outputs)

if TYPE_CHECKING:
    from magic_agents.models.factory.AgentFlowModel import AgentFlowModel

logger = logging.getLogger(__name__)

INNER_FLOW_FAILED = 'INNER_FLOW_FAILED'
_MAX_CHILD_ERRORS = 20
_MAX_ERROR_MESSAGE = 500


class SubFlowOutcome:
    """Decides whether one sub-flow run failed, and builds its typed failure.

    Failure comes from child node STATE, reported by the executor's result
    sink: a child node that raised, timed out waiting for inputs or signalled
    BYPASS_ALL. A diagnostic frame alone (for example a JSONParseError that a
    Hook recovered) is not a failure. The child's error frames only describe
    the failure. The root cause is the first frame, after the child's
    GRAPH_START, from a step that actually failed (never from a step that
    recovered); input-wait timeouts are effects, so when they are the only
    failures the first frame of the run (typically the silent producer's
    diagnostic) is the cause.
    """

    def __init__(self):
        self.result: dict = {}
        self._started = False
        self._errors: list = []  # (after_graph_start, node_path, error_type, error_message, error_code)

    @property
    def failed(self) -> bool:
        return bool(self.result.get('has_errors'))

    def observe(self, content: Any, node_path: list) -> None:
        """Record one child debug frame (``node_path`` relative to the sub-flow)."""
        if not isinstance(content, dict):
            return
        if content.get('event_type') == 'GRAPH_START':
            # The child's own GRAPH_START always comes first; validation
            # warnings are yielded before it and are never the root cause.
            self._started = True
            return
        if not content.get('error_type'):
            return
        self._errors.append((
            self._started,
            [str(part) for part in node_path if part is not None],
            str(content.get('error_type')),
            str(content.get('error_message') or '')[:_MAX_ERROR_MESSAGE],
            content.get('error_code') if isinstance(content.get('error_code'), str) else None,
        ))

    def _cause(self, ordered: list, failed_nodes: list, node_errors: dict):
        """The frame naming the step that failed first, or None."""
        def from_failed_step(entry) -> bool:
            after_start, path, *_ = entry
            if not after_start or not path or path[0] not in failed_nodes:
                return False
            if len(path) > 1:
                # Forwarded from a failed nested Inner Flow: only the frame it
                # named as its own cause (a recovered grandchild is not one).
                cause_path = (node_errors.get(path[0]) or {}).get('cause_path')
                return cause_path is None or path[1:] == list(cause_path)
            return True

        def input_timeout(node_id: str) -> bool:
            record = node_errors.get(node_id) or {}
            return record.get('error_type') == 'TimeoutError' and not record.get('error_code')

        candidates = [entry for entry in ordered if from_failed_step(entry)]
        primary = [entry for entry in candidates if not input_timeout(entry[1][0])]
        if primary:
            return primary[0]
        if failed_nodes and all(input_timeout(node_id) for node_id in failed_nodes) and ordered:
            # Only waits timed out: what happened first explains them.
            return ordered[0]
        if candidates:
            return candidates[0]
        if not failed_nodes and ordered:
            # A run stopped before any step ran (blocking validation).
            return ordered[0]
        return None

    def failure(self, *, partial_content: str, child_run_id: str, tool: bool = False):
        """The typed failure of a failed run: ``OperationFailure('INNER_FLOW_FAILED')``, or the
        ``GraphFailure`` the sub-flow declared when the step that failed first is an error end (or an
        inner node failing with one). As a tool, that failure's class is named after its type."""
        from magic_agents.hooks.invocation_control import (GraphFailure, OperationFailure,
                                                           declared_tool_failure)
        ordered = [e for e in self._errors if e[0]] + [e for e in self._errors if not e[0]]
        failed_nodes = [str(node_id) for node_id in self.result.get('failed_nodes') or []]
        node_errors = self.result.get('node_errors') or {}
        cause = self._cause(ordered, failed_nodes, node_errors)
        declared = (node_errors.get(cause[1][0]) or {}).get('declared') if cause is not None and cause[1] else None
        if isinstance(declared, dict):
            if tool:
                return declared_tool_failure(declared)
            return GraphFailure(declared['code'], declared['message'], error_type=declared['type'],
                                retryable=declared['retryable'], details=declared['details'])
        if cause is not None:
            _, cause_path, error_type, error_message, code = cause
            text = f"sub-flow step '{'/'.join(cause_path) or '?'}' failed: {code or error_type}: {error_message}"
        else:
            cause_path = None
            text = f"sub-flow failed: {', '.join(failed_nodes) or 'a step'} ended in error"
        message = f"Inner tool failed: {text}" if tool else text[0].upper() + text[1:]
        # Retryable only when the failed step's own typed outcome says so (e.g.
        # a Fetch HTTP 429/5xx, or a nested Inner Flow inheriting it).
        retryable = False
        for node_id in [cause_path[0]] if cause_path else failed_nodes:
            value = (node_errors.get(node_id) or {}).get('retryable')
            if value is not None:
                retryable = value
                break
        return OperationFailure(
            INNER_FLOW_FAILED,
            message,
            retryable=retryable,
            details={
                'failed_nodes': failed_nodes,
                # Never the frames' context dicts (URLs, headers, previews).
                'child_errors': [
                    {'node_path': path, 'error_type': error_type, 'error_message': error_message,
                     **({'error_code': code} if code else {})}
                    for _, path, error_type, error_message, code in ordered[:_MAX_CHILD_ERRORS]
                ],
                # Path (relative to the sub-flow) of the step the message names.
                'cause_path': cause_path,
                'partial_content': partial_content,
                'child_run_id': child_run_id,
            },
        )


class NodeInner(Node):
    """
    Node to execute a nested agent flow graph.
    Handle names are configurable via JSON data.handles.
    JSON is the source of truth for all handle names.
    
    Supports:
    - Streaming forwarding from child flow to parent executor in real-time
    - Client extras propagation from parent flow to child flow
    - Parent state exposure via static key-path mapping or default full-state
    - Flow state isolation between parent and child flows
    """
    # Default handle names - can be overridden by JSON data.handles
    DEFAULT_INPUT_HANDLE = 'handle_user_message'
    DEFAULT_OUTPUT_CONTENT = 'handle_execution_content'
    DEFAULT_OUTPUT_EXTRAS = 'handle_execution_extras'
    DEFAULT_INPUT_CLIENT_EXTRAS = 'handle_client_extras'
    # The subgraph's conversation before this turn (its chat input's history,
    # and the base of its chat nodes); empty when not connected.
    DEFAULT_INPUT_HISTORY = 'handle_inner_history'
    # Streaming output handle - follows NodeLLM pattern
    OUTPUT_HANDLE_CONTENT = 'handle_content_stream'
    # The child graph's 'reasoning' events, forwarded as this node's own
    OUTPUT_HANDLE_REASONING_STREAM = 'handle_reasoning_stream'

    def __init__(self, data: InnerNodeModel, load_chat: Callable, handles: Optional[dict] = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.magic_flow = data.magic_flow
        self._tool_data = data
        self.tool_mode = data.tool_mode
        # data.approval: each call of this tool waits for a person's approval.
        self._approval = getattr(data, 'approval', None)
        self.can_interrupt = self._approval is not None
        self._tool_graph_factory = None
        self._load_chat = load_chat
        self.inner_graph: 'AgentFlowModel' = None  # Will be set by build()
        # Allow JSON to override handle names
        handles = handles or {}
        self.INPUT_HANDLE = handles.get('input', handles.get('user_message', self.DEFAULT_INPUT_HANDLE))
        self.HANDLER_EXECUTION_CONTENT = handles.get('output_content', handles.get('content', self.DEFAULT_OUTPUT_CONTENT))
        self.HANDLER_EXECUTION_EXTRAS = handles.get('output_extras', handles.get('extras', self.DEFAULT_OUTPUT_EXTRAS))
        self.HANDLER_CLIENT_EXTRAS = handles.get('client_extras', self.DEFAULT_INPUT_CLIENT_EXTRAS)
        self.INPUT_HISTORY = handles.get('history', self.DEFAULT_INPUT_HISTORY)
        self.OUTPUT_HANDLE_TOOL = handles.get('tool', 'handle-tool-definition')
        # Visibility: the child's content / reasoning events reach the run only
        # when build() says so (the port is wired, or forward_streams). A node
        # constructed without build() forwards them, as before.
        self.forward_content = True if data.forward_content is None else data.forward_content
        self.forward_reasoning = True if data.forward_reasoning is None else data.forward_reasoning
        # The subgraph's interface: {name: child user_input id} and {name: child end id}.
        flow = self.magic_flow if isinstance(self.magic_flow, dict) else {}
        self.named_inputs = named_inputs(flow)
        self.named_outputs = named_outputs(flow)
        # Handles that take every connected edge (TOOL inputs): the dispatcher
        # delivers the list of their values, in edge order.
        self.collected_inputs = frozenset(INPUT_HANDLE_PREFIX + name for name in collected_inputs(flow))
        # The generic 'input' port exists for a chat-input subgraph or one without named inputs.
        has_chat_input = any(node.get('type') == 'user_input' and (node.get('data') or {}).get('input') is None
                             for node in flow.get('nodes', []) if isinstance(node, dict))
        self.takes_message = has_chat_input or not self.named_inputs
        self._named_defaults: Optional[dict] = None

    def named_input_values(self) -> dict:
        """``{input name: value}`` of the named inputs wired to this node."""
        return {name: self.inputs[INPUT_HANDLE_PREFIX + name] for name in self.named_inputs
                if INPUT_HANDLE_PREFIX + name in self.inputs}

    def _set_named_inputs(self, graph, values: dict) -> None:
        """Give the child's named inputs this run's values (a wired port's value, else the default)."""
        if self._named_defaults is None:
            self._named_defaults = {child_id: getattr(graph.nodes.get(child_id), '_value', None)
                                    for child_id in self.named_inputs.values()}
        for name, child_id in self.named_inputs.items():
            child = graph.nodes.get(child_id)
            if child is None:
                continue
            child._value = (_copy_value(values[name], getattr(child, '_input_port', None)) if name in values
                            else copy.deepcopy(self._named_defaults.get(child_id)))

    def _named_output_values(self, graph) -> dict:
        """``{output name: value}``: what reached each named end node of the child (None when nothing did)."""
        values = {}
        for name, child_id in self.named_outputs.items():
            inputs = getattr(graph.nodes.get(child_id), 'inputs', {}) or {}
            value = inputs['handle_flow_input'] if 'handle_flow_input' in inputs else next(iter(inputs.values()), None)
            values[name] = value
        return values

    def rebuilds_outputs_on_restore(self) -> bool:
        """In tool mode its output is a tool built from config and inputs, without effects:
        a continued run builds it again instead of reading it from the record."""
        return bool(self.tool_mode)

    async def process(self, chat_log):
        if self.tool_mode:
            from magic_agents.node_system.authored_tools import GraphTool
            from magic_agents.execution.interrupts import mark_approval
            yield self.yield_static(mark_approval(GraphTool(self, chat_log), self._approval),
                                    content_type=self.OUTPUT_HANDLE_TOOL)
            return
        input_message = self.inputs.get(self.INPUT_HANDLE)
        if input_message is None and self.takes_message:
            yield self.yield_debug_error(
                error_type="InputError",
                error_message=f"NodeInner requires input '{self.INPUT_HANDLE}'",
                context={
                    "available_inputs": list(self.inputs.keys()),
                    "required_input": self.INPUT_HANDLE
                }
            )
            yield {"type": ConditionalSignalTypes.BYPASS_ALL, "content": None}
            return
        
        if self.inner_graph is None:
            # Provide clear error message based on why inner_graph wasn't built
            if self.magic_flow is None:
                error_message = "NodeInner requires magic_flow configuration (embedded child flow JSON)."
            elif not isinstance(self.magic_flow, dict):
                error_message = f"NodeInner magic_flow must be a dict, got {type(self.magic_flow).__name__}."
            else:
                magic_flow_keys = set(self.magic_flow.keys()) if isinstance(self.magic_flow, dict) else set()
                required_keys = {'nodes', 'edges'}
                missing_keys = required_keys - magic_flow_keys
                if missing_keys:
                    error_message = f"NodeInner magic_flow is malformed — missing required keys: {sorted(missing_keys)}."
                else:
                    error_message = "NodeInner inner_graph build failed. Check inner flow configuration."
            
            yield self.yield_debug_error(
                error_type="ConfigurationError",
                error_message=error_message,
                context={
                    "has_magic_flow": self.magic_flow is not None,
                    "magic_flow_type": type(self.magic_flow).__name__ if self.magic_flow else None,
                    "magic_flow_keys": list(self.magic_flow.keys()) if isinstance(self.magic_flow, dict) else None
                }
            )
            yield {"type": ConditionalSignalTypes.BYPASS_ALL, "content": None}
            return
        
        # Retrieve client extras from inputs (backward compatible - defaults to {} if not provided)
        client_extras = self.inputs.get(self.HANDLER_CLIENT_EXTRAS, {})
        
        # The child's chat input carries the extras this node received, as they are.
        child_extras = self._prepare_child_extras(client_extras)
        
        # A child graph is a fresh invocation, even when this INNER node is
        # reused by a parent loop. Preserve configured services/history, but
        # discard cached outputs and routed inputs from the previous invocation.
        # Descendant INNER nodes reset their own children when they execute.
        for child_node in self.inner_graph.nodes.values():
            child_node._response = None
            child_node.inputs.clear()
            child_node.outputs.clear()
            if hasattr(child_node, 'generated'):
                child_node.generated = ''
            if hasattr(child_node, 'selected_handle'):
                child_node.selected_handle = None

        # Update input nodes in the inner graph with the current message, and
        # the named inputs with the values wired to this node's ports.
        self._set_named_inputs(self.inner_graph, self.named_input_values())
        from magic_agents.models.factory.Nodes import ModelAgentFlowTypesModel
        for node_id, node in self.inner_graph.nodes.items():
            if getattr(node, '_input_name', None) is None and \
                    getattr(node, 'node_type', None) == ModelAgentFlowTypesModel.USER_INPUT:
                node._text = input_message  # Update the internal text directly
                node._extras = child_extras
        # The subgraph's conversation is what this node's history input carries
        # (none when it is not connected), never the parent run's.
        set_subgraph_conversation(self.inner_graph, self.inputs.get(self.INPUT_HISTORY))

        # Execute the inner graph with extras and isolated flow_state.
        # We call execute_graph_reactive directly (rather than execute_graph) so we
        # can pass our HookRegistry natively — execute_graph's `hooks` param expects
        # a RuntimeConfig, which doesn't match self._hooks (a HookRegistry).
        from magic_agents.execution.reactive_executor import execute_graph_reactive
        from magic_agents.util.const import SYSTEM_EVENT_DEBUG, SYSTEM_EVENT_DEBUG_SUMMARY, SYSTEM_EVENT_REASONING
        content = ''
        extras = []
        outcome = SubFlowOutcome()

        # Phase 0: generate child run_id for execution tree persistence
        child_run_id = f"run-{uuid.uuid4().hex}"
        # Execution and run identities are different correlation domains.  The
        # active registry carries the executor's real execution ID; chat_log
        # only carries run IDs and must not be mislabeled as an execution span.
        parent_execution_id = (
            getattr(self._hooks, 'execution_id', None)
            if self._hooks is not None
            else None
        ) or None
        parent_run_id = (
            getattr(self._hooks, 'run_id', None)
            if self._hooks is not None
            else None
        ) or getattr(chat_log, 'run_id', None) or None
        
        # NOTE: We intentionally do NOT mutate chat_log.run_id / parent_run_id here.
        # The child graph receives a brand-new ModelAgentRunLog built from the
        # explicit run_id=/parent_run_id= kwargs below (lines below in execute_graph_reactive),
        # so the parent's chat_log is never read by the child. Mutating it would also
        # create a forward-looking race when sibling NodeInner instances share the
        # same parent chat_log concurrently.
        
        # Phase 0: yield SUBGRAPH_START debug event
        yield {
            "type": SYSTEM_EVENT_DEBUG,
            "content": {
                "event_type": "SUBGRAPH_START",
                "parent_execution_id": parent_execution_id,
                "child_run_id": child_run_id,
                "node_id": self.node_id,
                "timestamp": datetime.now(UTC).isoformat(),
            }
        }
        
        # Phase 8.3: propagate parent hooks into the inner sub-graph and merge with
        # any graph-level hooks declared on the inner_graph itself. Mirrors the merge
        # pattern in agt_flow.execute_graph (priority: parent registry first, then
        # inner_graph.hooks registered on top).
        #
        # NOTE: debug_callback is intentionally NOT propagated to the child graph.
        # Child debug events already reach the parent's callback via the manual
        # `yield evt` forwarding in the loop below — propagating debug_callback
        # would cause every child debug event to be delivered twice (once via the
        # callback, once via the forwarded yield). See P0_REGRESSION_ANALYSIS.md
        # (Option γ) for full rationale.
        from magic_agents.hooks.hook_registry import HookRegistry
        _child_hooks = (
            self._hooks.fork_for_child(
                child_run_id=child_run_id,
                parent_node_id=self.node_id,
            )
            if self._hooks is not None
            else HookRegistry()
        )
        if self._hooks is not None:
            _child_hooks.execution_id = self._hooks.execution_id
            _child_hooks.run_id = self._hooks.run_id
        if self.inner_graph.hooks is not None:
            _child_hooks.register_graph(self.inner_graph.hooks)
        
        child_runtime = None
        if getattr(chat_log, "coordination", None) is not None:
            from copy import copy
            from magic_agents.hooks.runtime_config import RuntimeConfig
            parent_scope = copy(chat_log.coordination)
            parent_scope.path = (*parent_scope.path, self.node_id)
            child_runtime = RuntimeConfig(coordination=parent_scope)

        async with aclosing(execute_graph_reactive(
                self.inner_graph,
                id_chat=chat_log.id_chat,
                id_thread=chat_log.id_thread,
                id_user=chat_log.id_user,
                extras=child_extras,
                flow_state=None,  # the child run's own (hook) state starts empty
                run_id=child_run_id,           # Phase 0
                parent_run_id=parent_run_id,   # Phase 0
                hooks=_child_hooks,
                runtime_config=child_runtime,
                result=outcome.result,
        )) as child_events:
            async for evt in child_events:
                # Legacy diagnostics and progress travel through the generator,
                # while FlowHooks use their shared sink directly. Prefix only these
                # child-relative events; never mutate a child's original envelope.
                if evt.get('type') in (SYSTEM_EVENT_DEBUG, SYSTEM_EVENT_DEBUG_SUMMARY, 'loop_progress'):
                    evt_content = evt.get('content') or {}
                    child_path = evt.get('source_node_path')
                    if child_path is None:
                        child_id = (evt.get('source_node') or evt_content.get('node_id')
                                    or evt_content.get('loop_node_id') or evt_content.get('loop_id'))
                        child_path = [child_id] if child_id else []
                    yield {**evt, 'source_node_path': [self.node_id, *child_path]}
                    if evt.get('type') == SYSTEM_EVENT_DEBUG:
                        outcome.observe(evt_content, child_path)
                    continue
                if evt.get('type') == SYSTEM_EVENT_REASONING:
                    if not self.forward_reasoning:
                        continue  # reasoning_stream not wired: the child's reasoning stays inside
                    # A child llm's reasoning stays reasoning: never this node's content.
                    forwarded = self.yield_static(evt['content'], content_type=self.OUTPUT_HANDLE_REASONING_STREAM)
                    forwarded['source_node_path'] = [self.node_id, *(evt.get('source_node_path')
                                                                     or [evt.get('source_node')])]
                    yield forwarded
                    continue

                event = evt['content']
                # Check if event is a ChatCompletionModel
                if hasattr(event, 'choices') and event.choices:
                    # It's a ChatCompletionModel
                    event_content = event
                    child_path = evt.get('source_node_path') or [evt.get('source_node')]
                    if self.forward_content:
                        # Preserve the child origin through arbitrary nesting. Consumers
                        # can distinguish terminal output from internal child steps.
                        forwarded = self.yield_static(event_content, content_type=self.OUTPUT_HANDLE_CONTENT)
                        forwarded['source_node_path'] = [self.node_id, *child_path]
                        # Usage-only terminal chunks are part of the stream contract too.
                        yield forwarded
                    else:
                        # stream not wired: the text stays inside; its usage is
                        # reported the way an inner tool's is (TOOL_USAGE).
                        usage = hidden_usage_event(evt, self.node_id)
                        if usage is not None:
                            yield {'type': SYSTEM_EVENT_DEBUG, 'content': {
                                'event_type': 'TOOL_USAGE', 'node_id': self.node_id, 'data': usage}}
                    if event_content.choices[0].delta.content:
                        content += event_content.choices[0].delta.content
                    if hasattr(event_content, 'extras') and event_content.extras:
                        extras.append(event_content.extras)
                else:
                    # It's some other type of output - try to convert to string
                    if self.debug:
                        logger.debug("NodeInner:%s received non-ChatCompletionModel: %s", self.node_id, type(event))
                    # For now, we'll skip non-ChatCompletionModel outputs
                    # In a full implementation, you might want to handle these differently
                    pass

        # A child graph may terminate with a non-streaming value (for example
        # Text -> END). The child executor routes that value into the END node,
        # while END itself intentionally emits only an empty terminal marker.
        # Use those terminal inputs as the aggregate when no streaming content
        # was produced so the public handle_execution_content contract does not
        # silently discard valid child results.
        if not content:
            terminal_values = []
            for child_node_id in sorted(self.inner_graph.nodes):
                child_node = self.inner_graph.nodes[child_node_id]
                if getattr(child_node, 'node_type', None) != 'end':
                    continue
                inputs = getattr(child_node, 'inputs', {}) or {}
                values = (
                    [inputs['handle_flow_input']]
                    if 'handle_flow_input' in inputs
                    else list(inputs.values())
                )
                terminal_values.extend(value for value in values if value is not None)

            def terminal_text(value: Any) -> str:
                if isinstance(value, str):
                    return value
                if isinstance(value, bytes):
                    return value.decode('utf-8', errors='replace')
                if hasattr(value, 'choices') and value.choices:
                    delta = getattr(value.choices[0], 'delta', None)
                    return getattr(delta, 'content', '') or ''
                if isinstance(value, (dict, list, tuple, bool, int, float)):
                    return json.dumps(value, ensure_ascii=False, default=str)
                return str(value)

            content = "\n".join(
                text for value in terminal_values if (text := terminal_text(value))
            )

        # Phase 0: yield SUBGRAPH_END debug event
        yield {
            "type": SYSTEM_EVENT_DEBUG,
            "content": {
                "event_type": "SUBGRAPH_END",
                "parent_execution_id": parent_execution_id,
                "child_run_id": child_run_id,
                "node_id": self.node_id,
                "status": "error" if outcome.failed else "completed",
                "timestamp": datetime.now(UTC).isoformat(),
            }
        }

        # A child node ended in ERROR: the Inner Flow node itself fails with a
        # typed outcome (lifecycle Hooks see it; the executor bypasses
        # downstream). The partial Result is never delivered; it is kept in
        # the error details for a Hook that wants to adopt it.
        if outcome.failed:
            logger.warning("NodeInner:%s sub-flow failed (nodes in error: %s)",
                           self.node_id, outcome.result.get('failed_nodes'))
            raise outcome.failure(partial_content=content, child_run_id=child_run_id)

        yield self.yield_static(content, content_type=self.HANDLER_EXECUTION_CONTENT)
        if extras:
            yield self.yield_static(extras, content_type=self.HANDLER_EXECUTION_EXTRAS)
        for name, value in self._named_output_values(self.inner_graph).items():
            yield self.yield_static(value, content_type=OUTPUT_HANDLE_PREFIX + name)

    @staticmethod
    def _prepare_child_extras(client_extras: dict) -> dict:
        """The extras of the child flow's chat input: a copy of the ones this node received."""
        return dict(client_extras) if client_extras else {}

    def _capture_internal_state(self):
        """Capture Inner-specific internal state for debugging."""
        state = super()._capture_internal_state()
        
        # Add Inner-specific variables as documented
        state['has_magic_flow'] = self.magic_flow is not None
        state['has_inner_graph'] = self.inner_graph is not None
        state['client_extras_received'] = self.inputs.get(self.HANDLER_CLIENT_EXTRAS)
        
        # Capture magic_flow summary if available
        if isinstance(self.magic_flow, dict):
            state['magic_flow'] = {
                'nodes_count': len(self.magic_flow.get('nodes', [])),
                'edges_count': len(self.magic_flow.get('edges', [])),
                'type': self.magic_flow.get('type', 'unknown')
            }
        
        # Capture inner graph info if available
        if self.inner_graph:
            state['inner_graph'] = f"<AgentFlowModel with {len(self.inner_graph.nodes)} nodes>"
        
        return state


def set_subgraph_conversation(graph: Any, history: Any) -> None:
    """Give a subgraph its conversation: its chat input emits it on ``history`` and
    its chat nodes take it as their base. ``history`` is the inner node's history
    input (None when it is not connected: the subgraph has no conversation)."""
    from magic_agents.models.factory.Nodes import ModelAgentFlowTypesModel
    if not isinstance(history, (list, tuple)):
        history = getattr(history, 'messages', None)  # a chat node's ModelChat
    messages = list(history) if isinstance(history, (list, tuple)) else []
    for node in graph.nodes.values():
        node_type = getattr(node, 'node_type', None)
        if node_type == ModelAgentFlowTypesModel.USER_INPUT and getattr(node, '_input_name', None) is None:
            node._history = copy.deepcopy(messages)
        elif node_type == ModelAgentFlowTypesModel.CHAT:
            node._history_messages = copy.deepcopy(messages)


def _copy_value(value: Any, port: Any) -> Any:
    """A private copy of a value for a child named input (a model client, skills and tools are shared)."""
    if port in NOT_ARGUMENT_TYPES:
        return value
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


def hidden_usage_event(event: dict, node_id: str) -> Optional[dict]:
    """The ``tool_usage`` record of a child content event that is not forwarded, or None.

    Same shape as an inner tool's usage (``TOOL_USAGE`` debug events), so a
    caller that counts provider usage still sees every call of the sub-flow.
    """
    chunk = event.get('content')
    usage = getattr(chunk, 'usage', None)
    if usage is None:
        return None
    usage = usage.model_dump(exclude_none=True) if hasattr(usage, 'model_dump') else usage
    if not isinstance(usage, dict) or not any(usage.get(k) for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')):
        return None
    return {
        'type': 'tool_usage',
        'data': {'id': getattr(chunk, 'id', None), 'usage': usage,
                 'provider': getattr(chunk, 'provider', None), 'model': getattr(chunk, 'model', None)},
        'source_node': event.get('source_node'),
        'source_node_path': [node_id, *(event.get('source_node_path') or [event.get('source_node')])],
    }


def _create_inner(data, extra, context):
    return NodeInner(load_chat=context.load_chat, **extra, data=InnerNodeModel(**data))


_HISTORY_DESCRIPTION = ("The child graph's conversation before this turn (a subgraph with a chat input or without "
                        "named inputs): its chat input emits it on history and its chat nodes take it as their "
                        "base. Not connected: the child graph has no conversation (never the parent run's). A context input: "
                        "it never makes the node run on its own.")

_DERIVED_INPUTS = PortFamily(
    'inputs', T.ANY, "One input per named input of the subgraph (a user_input node with data.input): its name, "
    "port type and required flag. In tool mode the llm's call supplies them; a wired one is fixed for every call.",
    prefix=INPUT_HANDLE_PREFIX, derived_from='flow')
_DERIVED_OUTPUTS = PortFamily(
    'outputs', T.ANY, "One output per named output of the subgraph (an end node with data.output), typed as what "
    "feeds that end node; null when the sub-flow did not reach it.",
    prefix=OUTPUT_HANDLE_PREFIX, derived_from='flow')

register_node(NodeDefinition(
    type='inner',
    title='Inner flow',
    category='composition',
    description=('Runs a child graph as one node (a custom node), or offers it to an llm node as a tool '
                 '(tool_mode). The child is embedded (flow) or a saved graph (ref); its named inputs and '
                 'outputs are the node\'s ports.'),
    node_class=NodeInner,
    config_model=InnerNodeModel,
    factory=_create_inner,
    inputs=(
        Port(NodeInner.DEFAULT_INPUT_HANDLE, T.ANY, "The child graph's chat message (a subgraph with a chat input "
             "or without named inputs).", required=True,
             cardinality='one', rename=('input', 'user_message'), name='input'),
        Port(NodeInner.DEFAULT_INPUT_CLIENT_EXTRAS, T.JSON, 'Client extras for the child graph.',
             cardinality='one', rename=('client_extras',), name='extras'),
        Port(NodeInner.DEFAULT_INPUT_HISTORY, T.MESSAGES, _HISTORY_DESCRIPTION,
             cardinality='one', rename=('history',), name='history', context=True),
    ),
    outputs=(
        Port(NodeInner.OUTPUT_HANDLE_CONTENT, T.TEXT, "The child graph's stream: forwarded to the run only when "
             "this output is wired (or forward_streams); a wired edge receives the whole text.", stream=True,
             name='stream'),
        Port(NodeInner.DEFAULT_OUTPUT_CONTENT, T.TEXT, "The child graph's content.",
             rename=('output_content', 'content'), name='content'),
        Port(NodeInner.DEFAULT_OUTPUT_EXTRAS, T.JSON, "Extras of the child graph's chunks, as a list.",
             rename=('output_extras', 'extras'), name='extras'),
        Port(NodeInner.OUTPUT_HANDLE_REASONING_STREAM, T.TEXT,
             "The child graph's reasoning as it streams (its 'reasoning' events): forwarded to the run only "
             "when this output is wired (or forward_streams).", stream=True,
             name='reasoning_stream'),
    ),
    input_families=(_DERIVED_INPUTS,),
    output_families=(_DERIVED_OUTPUTS,),
    modes=(
        NodeMode('tool', field_truthy('tool_mode'), 'tool_mode: the child graph is a tool for an llm node.',
                 # The llm's tool call supplies the child's message.
                 inputs=(
                     Port(NodeInner.DEFAULT_INPUT_HANDLE, T.ANY, "The child graph's message (the tool arguments "
                          "when the llm calls it).", cardinality='one', rename=('input', 'user_message'), name='input'),
                     Port(NodeInner.DEFAULT_INPUT_CLIENT_EXTRAS, T.JSON, 'Client extras for the child graph.',
                          cardinality='one', rename=('client_extras',), name='extras'),
                     Port(NodeInner.DEFAULT_INPUT_HISTORY, T.MESSAGES, _HISTORY_DESCRIPTION + ' Fixed for every call.',
                          cardinality='one', rename=('history',), name='history', context=True),
                 ),
                 outputs=(
                     Port('handle-tool-definition', T.TOOL, 'The child graph as a tool; its result is the '
                          "subgraph's named output (an object of them when there are several).", rename=('tool',),
                          name='tool'),
                 ),
                 output_families=()),
    ),
    field_aliases={'magic_flow': 'flow', 'graph': 'flow', 'subgraph': 'flow'},
    # build() sets them from the wiring of stream / reasoning_stream and forward_streams.
    v1_only_fields=('forward_content', 'forward_reasoning'),
    derive_ports=derive_inner_ports,
))
