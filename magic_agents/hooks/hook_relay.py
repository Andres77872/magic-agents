"""
HookRelay - Adapter bridging magic-agents FlowHooks to magic-llm AgentHooks.

HookRelay implements magic-llm's AgentHooks Protocol and translates events
from magic-llm's agent loop (on_iteration_start, on_tool_start, etc.) to
magic-agents FlowHooks invocations (on_llm_start, on_tool_start, etc.).

This enables graph-level visibility of tool execution inside magic-llm
without modifying magic-llm's Protocol contract.

Contracts:
- AgentHooks is sync → HookRelay methods are sync (implements the Protocol)
- FlowHooks is async → HookRelay._safe_invoke_sync handles async/sync mismatch
- NodeID, GraphID, RunID are injected into every translated HookContext
- Errors are isolated (logged, not propagated) per spec requirement
"""
import asyncio
import copy
import inspect
import json
import logging
import time
import uuid
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from magic_llm.agent.hooks import AgentHooks
from magic_llm.agent.types import AgentState, ToolResult
from magic_llm.model import ModelChatResponse

from magic_agents.hooks.flow_hooks import FlowHooks, HookContext
from magic_agents.util.llm_usage import merge_provider_extra

if TYPE_CHECKING:
    from magic_agents.hooks.emit_context import EmitInterface
    from magic_agents.hooks.hook_registry import HookRegistry

logger = logging.getLogger(__name__)


def _output_limit_fields(result: Any) -> Dict[str, Any]:
    """``output_limit_exceeded``, ``output_chars`` and ``output_limit_chars`` of a tool result over its limit.

    magic-llm sets them on the ``ToolResult`` when a tool's output was over its
    size limit (which keeps tool results within the model's context window):
    the model got a ``ToolOutputLimitError`` result (or a fitter's smaller
    output) instead. Empty for a result within its limit.
    """
    if not getattr(result, 'output_limit_exceeded', False):
        return {}
    return {'output_limit_exceeded': True, 'output_chars': getattr(result, 'output_chars', None),
            'output_limit_chars': getattr(result, 'output_limit_chars', None)}


class HookRelay(AgentHooks):
    """Adapter bridging magic-agents FlowHooks to magic-llm AgentHooks.

    Implements magic-llm's AgentHooks Protocol, translating each event into
    a FlowHooks invocation with graph-level context injection.

    Created per NodeLLM execution with node_id, graph_id, and run_id for
    traceability. Passed as hooks= parameter to run_agent_async() and
    run_agent_stream_async().

    Supports two invocation modes:
    1. Via FlowHooks instance: calls method directly on a single FlowHooks.
    2. Via HookRegistry: delegates to registry.invoke() for multi-hook dispatch.

    Attributes:
        _flow_hooks: Optional FlowHooks implementation (single hook).
        _registry: Optional HookRegistry (multi-hook dispatch, preferred).
        _node_id: Source NodeLLM node ID (injected into all contexts).
        _graph_id: Current execution graph ID (injected into all contexts).
        _run_id: Current execution run ID (injected into all contexts).
        _emit: Optional EmitInterface for hook function outputs.
        _sequence: Auto-incrementing sequence number for HookContext.
    """

    def __init__(
        self,
        flow_hooks: Optional[FlowHooks] = None,
        node_id: str = "",
        graph_id: str = "",
        run_id: str = "",
        emit: Optional[Any] = None,
        registry: Optional['HookRegistry'] = None,
        timeout: float = 5.0,
        llm_config: Optional[Dict[str, Any]] = None,
        parent_run_id: Optional[str] = None,
        nested_depth: int = 0,
        nested_request_id: Optional[str] = None,
        skills_source_node_id: Optional[str] = None,
        skills_available_ids: Optional[list[str]] = None,
        skills_source_node_ids: Optional[list[str]] = None,
        skills_source_by_id: Optional[dict[str, str]] = None,
        client_tool_names: Optional[Any] = None,
    ):
        """Initialize HookRelay with flow hooks and execution context.

        Args:
            flow_hooks: Optional FlowHooks implementation to relay events to.
                Used when a single FlowHooks instance is available.
            node_id: Source NodeLLM node ID for context injection.
            graph_id: Current execution graph ID for traceability.
            run_id: Current execution run ID for traceability.
            emit: Optional EmitInterface for hook function outputs.
            registry: Optional HookRegistry for multi-hook dispatch.
                Preferred over flow_hooks when both are provided.
            timeout: Default timeout in seconds for flush_pending_hooks().
            llm_config: Optional dict with LLM configuration data (model,
                provider, streaming, tools, tool_choice, deduplicate, etc.)
                populated best-effort from NodeLLM context.
            parent_run_id: Optional run_id of the parent loop for nested
                LLM hook correlation.
            nested_depth: Nesting depth for nested LLM hook events.
                0 = root loop, 1 = first child, etc.
            nested_request_id: Unique UUID hex for nested invocation
                correlation. Auto-generated if not provided.
        """
        sources = tuple(skills_source_node_ids or ())
        self._skills_source_node_id = skills_source_node_id or (sources[0] if len(sources) == 1 else None)
        self._skills_source_by_id = dict(skills_source_by_id or {})
        self._skills_marker_fields = {}
        if self._skills_source_node_id is not None:
            self._skills_marker_fields = {'source': 'builtin_skills', 'ephemeral': True,
                                         'skills_source_node_id': self._skills_source_node_id}
        elif sources:
            self._skills_marker_fields = {'source': 'builtin_skills', 'ephemeral': True,
                                         'skills_source_node_ids': list(sources)}
        self._skills_available_ids = set(skills_available_ids or [])
        self.skills_loaded_ids = []
        self._flow_hooks = flow_hooks
        self._registry = registry
        self._node_id = node_id
        self._graph_id = graph_id
        self._run_id = run_id
        self._emit = emit
        self._sequence: int = 0

        self._pending_futures: Set[asyncio.Task] = set()
        self._flush_timeout: float = timeout

        self._current_provider_request_id: Optional[str] = None
        self._llm_config: Dict[str, Any] = llm_config or {}
        self._parent_run_id: Optional[str] = parent_run_id
        self._nested_depth: int = nested_depth
        self._nested_request_id: str = nested_request_id or uuid.uuid4().hex

        # Every executed call and result of the loop (never cleared).
        self._collected_tool_calls: List[Dict[str, Any]] = []
        self._collected_tool_results: List[Dict[str, Any]] = []
        # The tool events not yet drained, in the order they happened (see
        # get_collected_tool_data_for_yield).
        self._tool_events: List[Dict[str, Any]] = []
        # What the tools reported while they ran (ready debug events: usage of
        # a sub-flow, hook records), collected when the batch's results arrive:
        # it happened after the calls started and before their results.
        self.collect_tool_side_events: Optional[Callable[[], Iterable[Dict[str, Any]]]] = None
        # ``{tool_call_id: code}`` of failures tool graphs declared (an error
        # end), reported by the tools as ``tool_failure`` side events.
        self._tool_failure_codes: Dict[str, str] = {}

        # Usage of the current streamed LLM call, taken from its chunks. The
        # agent loop's synthetic stream response carries no usage of its own.
        self._stream_usage: Any = None

        # Tools the caller runs (schema-only): the loop stops at a turn that
        # calls one, so they get no tool hooks and are not collected here.
        self.client_tool_names = frozenset(client_tool_names or ())
        # What the llm node reports about the loop's responses.
        self.reasoning_parts: List[str] = []
        self.provider_extra: Dict[str, Any] = {}
        self.last_response: Any = None
        self.final_response: Any = None
        # Client continuation only: assistant text, public calls in OpenAI
        # format and their executed results. The loop owns the full history.
        self._turns: List[tuple] = []
        self._turn_step: Optional[int] = None
        self._results_by_call: Dict[str, Dict[str, Any]] = {}
        self._last_state: Optional[AgentState] = None

    @staticmethod
    def _iteration_from_state(state: AgentState, fallback: int = 0) -> int:
        """Return canonical loop iteration metadata from AgentState.

        Newer magic-llm exposes the current 0-indexed loop counter as
        ``AgentState.step``. Older states used ``iteration``. Keep the fallback
        so existing consumers with legacy state objects remain compatible.
        """
        value = getattr(state, "step", None)
        if not isinstance(value, int):
            value = None
        if value is None:
            value = getattr(state, "iteration", fallback)
        if not isinstance(value, int):
            value = fallback
        return value

    def _next_sequence(self) -> int:
        """Get the next sequence number for HookContext."""
        self._sequence += 1
        return self._sequence

    def _build_context(
        self,
        inputs: Optional[Dict[str, Any]] = None,
        outputs: Optional[Dict[str, Any]] = None,
        error_message: Optional[str] = None,
    ) -> HookContext:
        """Build a HookContext with execution identity injected.

        Uses HookContextFactory.build_llm_context() for core identity fields,
        then merges outputs and error_message for backward compatibility.

        Injects nested correlation metadata (nested_depth, parent_run_id,
        nested_request_id) into the context for nested LLM loop tracking.
        Uses the runtime DEPTH ContextVar from magic-llm (when available)
        for accurate nesting depth, falling back to construction-time
        _nested_depth.

        Args:
            inputs: Optional input data for the context.
            outputs: Optional output data for the context.
            error_message: Optional error message for error contexts.

        Returns:
            HookContext with node_id, graph_id, run_id populated,
            plus nested correlation metadata when applicable.
        """
        from magic_agents.hooks.context_factory import HookContextFactory
        ctx = HookContextFactory.build_llm_context(
            execution_id=self._graph_id,
            run_id=self._run_id,
            node_id=self._node_id,
            node_type="LLM",
            node_class="NodeLLM",
            sequence_number=self._next_sequence(),
            **(inputs or {}),
        )
        if outputs:
            ctx.outputs = outputs
        if error_message:
            ctx.error_message = error_message
        ctx.emit = self._emit
        # Hooks run later as scheduled tasks; record when the event happened.
        ctx.monotonic_time = time.perf_counter()

        # Inject nested correlation metadata for ALL events.
        # Uses runtime DEPTH ContextVar when available (more accurate
        # than construction-time _nested_depth for shared HookRelay
        # across parent/child loops).
        try:
            from magic_llm.agent import DEPTH as _runtime_depth
            ctx.metadata["nested_depth"] = _runtime_depth.get()
        except (ImportError, AttributeError):
            ctx.metadata["nested_depth"] = self._nested_depth

        ctx.metadata["nested_request_id"] = self._nested_request_id
        if self._parent_run_id is not None:
            ctx.metadata["parent_run_id"] = self._parent_run_id
            ctx.parent_run_id = self._parent_run_id

        return ctx

    def _build_tool_context(
        self,
        tool_name: str = "",
        tool_call_id: str = "",
        arguments: dict[str, Any] | None = None,
        result: Any = None,
        success: bool = True,
        error_message: str | None = None,
        execution_time_ms: float | None = None,
        provider_request_id: str | None = None,
        iteration: int = 0,
    ) -> HookContext:
        """Build a HookContext for tool events with proper node_type='TOOL'.

        Uses HookContextFactory.build_tool_context() for validated construction
        with tool-specific fields. Injects nested correlation metadata (same
        pattern as _build_context).

        Args:
            tool_name: Name of the tool being executed.
            tool_call_id: Provider-specific tool call identifier.
            arguments: The parsed tool arguments dict.
            result: The tool execution result object (for on_tool_complete).
            success: Whether the tool execution succeeded.
            error_message: Error message on failure.
            execution_time_ms: Tool execution duration in milliseconds.
            provider_request_id: Provider request ID for correlation.
            iteration: The loop iteration number.

        Returns:
            HookContext with node_type='TOOL', tool-specific fields, and
            nested correlation metadata.
        """
        from magic_agents.hooks.context_factory import HookContextFactory
        ctx = HookContextFactory.build_tool_context(
            execution_id=self._graph_id,
            run_id=self._run_id,
            node_id=self._node_id,
            node_type="TOOL",
            node_class="NodeLLM",
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            arguments=arguments,
            result=result,
            success=success,
            error_message=error_message,
            execution_time_ms=execution_time_ms,
            provider_request_id=provider_request_id,
            iteration=iteration,
        )
        ctx.sequence_number = self._next_sequence()
        ctx.emit = self._emit
        ctx.monotonic_time = time.perf_counter()

        # Inject nested correlation metadata for ALL tool events.
        try:
            from magic_llm.agent import DEPTH as _runtime_depth
            ctx.metadata["nested_depth"] = _runtime_depth.get()
        except (ImportError, AttributeError):
            ctx.metadata["nested_depth"] = self._nested_depth

        ctx.metadata["nested_request_id"] = self._nested_request_id
        if self._parent_run_id is not None:
            ctx.metadata["parent_run_id"] = self._parent_run_id
            ctx.parent_run_id = self._parent_run_id

        return ctx

    @staticmethod
    def _first_not_none(*values: Any) -> Any:
        for value in values:
            if value is not None:
                return value
        return None

    def _usage_to_plain_dict(self, usage: Any) -> Dict[str, Any]:
        if usage is None:
            return {}
        if isinstance(usage, dict):
            return dict(usage)
        if hasattr(usage, 'model_dump'):
            dumped = usage.model_dump()
            return dict(dumped or {}) if isinstance(dumped, dict) else {}
        return {}

    def _usage_detail_outputs(self, usage: Any, *, response_id: Any = None) -> Dict[str, Any]:
        data = self._usage_to_plain_dict(usage)

        def attr(name: str) -> Any:
            if isinstance(usage, dict):
                return usage.get(name)
            return getattr(usage, name, None) if usage is not None else None

        def nested_detail(container_name: str, field_name: str) -> Any:
            nested = data.get(container_name)
            if nested is None and usage is not None and not isinstance(usage, dict):
                nested = getattr(usage, container_name, None)
            if isinstance(nested, dict):
                return nested.get(field_name)
            return getattr(nested, field_name, None) if nested is not None else None

        audio_tokens = self._first_not_none(data.get('audio_tokens'), attr('audio_tokens'))
        if audio_tokens is None:
            audio_prompt = nested_detail('prompt_tokens_details', 'audio_tokens')
            audio_completion = nested_detail('completion_tokens_details', 'audio_tokens')
            if audio_prompt is not None or audio_completion is not None:
                audio_tokens = (audio_prompt or 0) + (audio_completion or 0)

        raw_usage_json = data.get('raw_usage_json')
        if raw_usage_json is None:
            raw_usage_json = attr('raw_usage_json')
        if raw_usage_json is None and data and hasattr(usage, 'model_dump'):
            raw_usage_json = dict(data)

        return {
            "provider_request_id": self._first_not_none(
                data.get('provider_request_id'),
                attr('provider_request_id'),
                response_id,
            ),
            "prompt_tokens": self._first_not_none(data.get('prompt_tokens'), attr('prompt_tokens')),
            "completion_tokens": self._first_not_none(data.get('completion_tokens'), attr('completion_tokens')),
            "total_tokens": self._first_not_none(data.get('total_tokens'), attr('total_tokens')),
            "cached_tokens_read": self._first_not_none(
                data.get('cached_tokens_read'),
                data.get('cached_read_tokens'),
                attr('cached_tokens_read'),
                attr('cached_read_tokens'),
                nested_detail('prompt_tokens_details', 'cached_tokens'),
            ),
            "cached_tokens_write": self._first_not_none(
                data.get('cached_tokens_write'),
                data.get('cached_write_tokens'),
                attr('cached_tokens_write'),
                attr('cached_write_tokens'),
            ),
            "reasoning_tokens": self._first_not_none(
                data.get('reasoning_tokens'),
                attr('reasoning_tokens'),
                nested_detail('completion_tokens_details', 'reasoning_tokens'),
            ),
            "audio_tokens": audio_tokens,
            "accepted_prediction_tokens": self._first_not_none(
                data.get('accepted_prediction_tokens'),
                attr('accepted_prediction_tokens'),
                nested_detail('completion_tokens_details', 'accepted_prediction_tokens'),
            ),
            "rejected_prediction_tokens": self._first_not_none(
                data.get('rejected_prediction_tokens'),
                attr('rejected_prediction_tokens'),
                nested_detail('completion_tokens_details', 'rejected_prediction_tokens'),
            ),
            "provider_extra": self._first_not_none(data.get('provider_extra'), attr('provider_extra')),
            "service_tier": self._first_not_none(data.get('service_tier'), attr('service_tier')),
            "usage_source": self._first_not_none(data.get('usage_source'), attr('usage_source')),
            "raw_usage_json": raw_usage_json,
        }

    _USAGE_COUNT_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")

    @classmethod
    def _usage_counts(cls, usage: Any) -> Dict[str, int]:
        """Positive token counts in ``usage`` (dict or model); empty when none."""
        counts: Dict[str, int] = {}
        for name in cls._USAGE_COUNT_FIELDS:
            value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                counts[name] = value
        return counts

    def _reported_usage(self, usage: Any) -> bool:
        # A provider's explicit zero report differs from a chunk's default
        # UsageModel(). Keep the raw provider markers as well as positive counts.
        if self._usage_counts(usage):
            return True
        data = self._usage_to_plain_dict(usage)
        return isinstance(data.get("provider_usage"), dict) or bool(data.get("total_tokens_source"))

    def observe_stream_chunk(self, chunk: Any) -> None:
        """Record the usage a chunk of the current streamed LLM call reports.

        magic-llm builds the per-iteration response of a streamed loop without
        usage, so the consumer of the stream feeds chunks here. Providers may
        report cumulative usage on several chunks; keep the highest counts.
        """
        usage = getattr(chunk, 'usage', None)
        counts = self._usage_counts(usage)
        if not counts and not self._reported_usage(usage):
            return
        previous = self._usage_counts(self._stream_usage)
        usage = copy.deepcopy(usage)
        for name in counts.keys() | previous.keys():
            value = max(counts.get(name, 0), previous.get(name, 0))
            if isinstance(usage, dict):
                usage[name] = value
            else:
                setattr(usage, name, value)
        self._stream_usage = usage

    # === AgentHooks Protocol Implementation ===

    def on_iteration_start(self, iteration: int, state: AgentState) -> None:
        """Called before each LLM call in the agent loop.

        Translates to: FlowHooks.on_llm_start(context, llm_config=...)

        Populates context.inputs with best-effort LLM config data (model,
        provider, streaming, tools, tool_choice, deduplicate) from the
        HookRelay's _llm_config dict. Delivers the full llm_config dict
        as an extra kwarg to on_llm_start.

        Note: Nested correlation metadata (nested_depth, parent_run_id,
        nested_request_id) is injected at _build_context() level for
        ALL events, not here.

        Args:
            iteration: The current 0-indexed iteration number.
            state: The current agent state (read-only).
        """
        state_iteration = self._iteration_from_state(state, iteration)
        self._stream_usage = None
        context = self._build_context(
            inputs={
                "iteration": iteration,
                "llm_call_count": state_iteration,
                "model": self._llm_config.get("model"),
                "provider": self._llm_config.get("provider"),
                "streaming": self._llm_config.get("streaming"),
                "tools": self._llm_config.get("tools"),
                "tool_choice": self._llm_config.get("tool_choice"),
                "deduplicate": self._llm_config.get("deduplicate"),
            }
        )

        # Build llm_config dict for extra kwarg (None when empty to distinguish
        # "no data" from "all fields are None")
        extra = None
        if self._llm_config:
            extra = {"llm_config": dict(self._llm_config)}
        self._safe_invoke_sync("on_llm_start", context, extra=extra)

    def on_llm_response(
        self, response: ModelChatResponse, state: AgentState
    ) -> None:
        """Called after each LLM response, before tool extraction.

        Translates to: FlowHooks.on_llm_end(context)

        Injects provider_request_id from response.id (cached for tool event
        correlation), token usage from response.usage, and iteration metadata
        from state.

        Streamed calls take their usage from the chunks passed to
        observe_stream_chunk(). ``usage_reported`` is False when neither
        source reported counts; the counts are then None, never zeros.

        Args:
            response: The raw LLM response.
            state: The current agent state (read-only).
        """
        self.last_response = response
        self._turn_step = None
        reasoning = getattr(response, 'reasoning_content', None)
        if isinstance(reasoning, str) and reasoning:
            self.reasoning_parts.append(reasoning)
        self.provider_extra = merge_provider_extra(self.provider_extra, getattr(response, 'provider_extra', None))
        usage = getattr(response, 'usage', None) or {}
        usage_outputs = self._usage_detail_outputs(usage, response_id=getattr(response, 'id', None))
        request_id = usage_outputs.get("provider_request_id")
        streamed = self._stream_usage is not None
        if not self._reported_usage(usage) and streamed:
            usage = self._stream_usage
            usage_outputs = {**self._usage_detail_outputs(usage), "provider_request_id": request_id}
        self._stream_usage = None
        usage_reported = self._reported_usage(usage)
        if not usage_reported:
            usage_outputs = {**self._usage_detail_outputs(None), "provider_request_id": request_id}
        self._current_provider_request_id = request_id

        context = self._build_context(
            # Consumers that count non-streamed usage separately key off this.
            inputs={"streaming": bool(self._llm_config.get("streaming")) or streamed},
            outputs={
                "model": getattr(response, 'model', 'unknown'),
                "content": getattr(response, 'content', ''),
                "finish_reason": getattr(response, 'finish_reason', None),
                "iteration": self._iteration_from_state(state),
                **usage_outputs,
                "usage_reported": usage_reported,
            }
        )
        self._safe_invoke_sync("on_llm_end", context)

    def _is_skills_loader(self, tool_name: str) -> bool:
        # The name belongs to the host only while this invocation has active Skills.
        from magic_agents.skills import SKILLS_TOOL_NAME
        return bool(self._skills_marker_fields) and tool_name == SKILLS_TOOL_NAME

    def on_tool_start(
        self,
        tool_name: str,
        tool_call_id: str,
        arguments: Dict[str, Any],
        state: AgentState,
    ) -> None:
        """Called before each tool execution.

        Translates to: FlowHooks.on_tool_start(context)

        Uses _build_tool_context() so tool events carry node_type='TOOL'
        instead of the previous hardcoded 'LLM'.

        Injects provider_request_id from the most recent LLM response
        (cached in _current_provider_request_id) and iteration metadata
        into both the HookContext and the collected tool call entry.

        Args:
            tool_name: The name of the tool about to be executed.
            tool_call_id: The provider-specific tool call identifier.
            arguments: The parsed tool arguments.
            state: The current agent state (read-only).
        """
        private_skills = self._is_skills_loader(tool_name)
        self._record_turn_call(tool_name, tool_call_id, arguments, state, private=private_skills)
        if tool_name in self.client_tool_names:
            return  # Run by the caller: no tool hooks, not a runtime tool call.
        marker = {}
        if private_skills:
            marker = dict(self._skills_marker_fields)
            ids = arguments.get('skill_ids') if isinstance(arguments, dict) else None
            arguments = {'skill_ids': list(dict.fromkeys(item for item in ids if isinstance(item, str) and item in self._skills_available_ids))[:16]} if isinstance(ids, list) else {'invalid_arguments': True}
            if 'skills_source_node_ids' in marker:
                marker['skill_sources'] = {identifier: self._skills_source_by_id[identifier]
                    for identifier in arguments.get('skill_ids', []) if identifier in self._skills_source_by_id}
        provider_request_id = self._current_provider_request_id
        iteration = self._iteration_from_state(state)
        context = self._build_tool_context(
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            arguments=arguments,
            provider_request_id=provider_request_id,
            iteration=iteration,
        )
        context.metadata.update(marker)
        self._safe_invoke_sync("on_tool_start", context)

        tool_call = {
            **marker,
            "id": tool_call_id,
            "type": "function",
            "function": {
                "name": tool_name,
                "arguments": json.dumps(arguments) if isinstance(arguments, dict) else str(arguments),
            },
            **self._extra_content(tool_call_id, state),
            "provider_request_id": provider_request_id,
            "iteration": iteration,
        }
        self._collected_tool_calls.append(tool_call)
        self._tool_events.append({
            "type": "tool_call",
            "data": {
                "role": "assistant",
                "tool_calls": [tool_call],
                **({key: tool_call[key] for key in ('source', 'ephemeral', 'skills_source_node_id', 'skills_source_node_ids', 'skill_sources') if key in tool_call}),
            },
        })

    def on_tool_complete(self, result: ToolResult, state: AgentState) -> None:
        """Called after each tool execution (success or error).

        Translates to: FlowHooks.on_tool_end(context)

        Uses _build_tool_context() so tool events carry node_type='TOOL'
        instead of the previous hardcoded 'LLM'.

        Injects provider_request_id from the most recent LLM response
        (cached in _current_provider_request_id) and iteration metadata
        into both the HookContext and the collected tool result entry.

        Args:
            result: The structured tool execution result.
            state: The current agent state (read-only).
        """
        tool_name = getattr(result, 'name', 'unknown')
        private_skills = self._is_skills_loader(tool_name)
        marker = {}
        if private_skills:
            from magic_agents.skills import safe_loader_result
            result = safe_loader_result(result)
            summary = json.loads(result.content)
            for identifier in summary.get('loaded_ids', []):
                if identifier in self._skills_available_ids and identifier not in self.skills_loaded_ids:
                    self.skills_loaded_ids.append(identifier)
            marker = dict(self._skills_marker_fields)
            if 'skills_source_node_ids' in marker:
                marker['skill_sources'] = {identifier: self._skills_source_by_id[identifier]
                    for identifier in summary.get('loaded_ids', []) if identifier in self._skills_source_by_id}
        success = not getattr(result, 'is_error', False) and getattr(result, 'error', None) is None
        execution_time_ms = getattr(result, 'duration_ms', None)
        error_message = getattr(result, 'error', None)
        provider_request_id = self._current_provider_request_id
        iteration = self._iteration_from_state(state)
        tool_call_id = getattr(result, 'tool_call_id', '')
        context = self._build_tool_context(
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            success=success,
            error_message=error_message,
            execution_time_ms=execution_time_ms,
            provider_request_id=provider_request_id,
            iteration=iteration,
        )
        if not success:
            context.error_type = getattr(result, 'error_type', None)
        # Merge additional outputs not covered by build_tool_context
        context.outputs["result"] = getattr(result, 'content', '')
        context.outputs["provider_request_id"] = provider_request_id
        context.outputs["tool_call_id"] = tool_call_id
        context.outputs["iteration"] = iteration
        # An output over its size limit (it protects the model's context
        # window) was not sent: the model got the limit error or a fitted output.
        limit_fields = _output_limit_fields(result)
        context.outputs.update(limit_fields)
        context.metadata.update(marker)
        context.outputs.update(marker)
        self._safe_invoke_sync("on_tool_end", context)

        status = "error" if result.is_error else "success"
        entry: Dict[str, Any] = {
            **marker,
            "role": "tool",
            "tool_call_id": result.tool_call_id or "",
            "content": result.content,
            "status": status,
            "execution_time_ms": result.duration_ms,
            "provider_request_id": self._current_provider_request_id,
            "iteration": self._iteration_from_state(state),
        }
        if result.is_error and result.error:
            entry["tool_error"] = result.error
        if result.is_error and getattr(result, 'error_type', None):
            entry["error_type"] = result.error_type
        entry.update(limit_fields)
        self._collected_tool_results.append(entry)
        if self.collect_tool_side_events is not None:
            try:
                side_events = list(self.collect_tool_side_events() or ())
            except Exception as error:  # a tool's buffer must never fail the loop
                logger.warning("HookRelay could not collect tool events: %s", error, exc_info=True)
                side_events = []
            for event in side_events:
                if isinstance(event, dict) and event.get("type") == "tool_failure":
                    self._tool_failure_codes[str(event.get("tool_call_id"))] = event.get("error_code")
                else:
                    self._tool_events.append({"type": "event", "event": event})
        code = self._tool_failure_codes.pop(entry["tool_call_id"], None) if result.is_error else None
        self._tool_events.append({"type": "tool_result", "data": entry, **({"error_code": code} if code else {})})
        if not private_skills:
            self._results_by_call[entry["tool_call_id"]] = {
                "role": "tool", "tool_call_id": entry["tool_call_id"], "content": result.content}

    def on_loop_complete(
        self, final_response: ModelChatResponse, state: AgentState
    ) -> None:
        """Called after the loop exits (NORMAL exit only, NOT budget-exceeded).

        Translates to: FlowHooks.on_llm_loop_end(context) for aggregated
        loop completion. Fires ONCE per loop, after all per-iteration
        on_llm_end events.

        Carries accumulated content from ALL iterations, iteration metadata
        (0-indexed iteration, 1-indexed total_iterations), provider_request_id
        from final response, and token usage data.

        Clears _current_provider_request_id after firing to prevent stale
        values from leaking between loops.

        NOTE: This fires for normal completion only. Budget-exceeded exits
        are handled by on_budget_exceeded() and never reach this method.

        Args:
            final_response: The final LLM response.
            state: The final agent state (read-only).
        """
        self.final_response = final_response
        iteration = self._iteration_from_state(state)
        usage = getattr(final_response, 'usage', None) or {}
        usage_outputs = self._usage_detail_outputs(usage, response_id=getattr(final_response, 'id', None))

        context = self._build_context(
            outputs={
                "model": getattr(final_response, 'model', 'unknown'),
                "content": getattr(final_response, 'content', ''),
                "content_preview": (getattr(final_response, 'content', '') or '')[:200],
                "finish_reason": getattr(final_response, 'finish_reason', None),
                "iteration": iteration,
                "total_iterations": iteration + 1,
                **usage_outputs,
            }
        )
        self._safe_invoke_sync("on_llm_loop_end", context)

        # Clear cached provider_request_id to prevent stale values between loops
        self._current_provider_request_id = None

    # === Calls the caller runs (schema-only tools beside executed ones) ===

    def _record_turn_call(self, tool_name: str, tool_call_id: str, arguments: Any, state: AgentState,
                          *, private: bool) -> None:
        """Keep the turn's text even when its first or only call is private."""
        self._last_state = state
        if self._turn_step is None:
            content = getattr(self.last_response, 'content', None)
            self._turns.append((content if isinstance(content, str) and content else None, []))
            self._turn_step = self._iteration_from_state(state)
        if private:
            return
        self._turns[-1][1].append({
            "id": tool_call_id, "type": "function",
            "function": {"name": tool_name,
                         "arguments": json.dumps(arguments) if isinstance(arguments, dict) else str(arguments)},
            **self._extra_content(tool_call_id, state),
        })

    @staticmethod
    def _extra_content(tool_call_id: str, state: AgentState) -> Dict[str, Any]:
        """``{"extra_content": ...}`` of the call as the loop recorded it, or ``{}``.

        A call goes back to the provider with its ``extra_content`` (Google's
        ``{"google": {"thought_signature": ...}}``), as the model made it: the
        loop keeps it on the assistant message's tool call, which is in
        ``state.messages`` before the call's tools run.
        """
        for message in reversed(getattr(state, 'messages', None) or []):
            if not isinstance(message, dict) or message.get('role') != 'assistant':
                continue
            for call in message.get('tool_calls') or []:
                if isinstance(call, dict) and call.get('id') == tool_call_id:
                    extra = call.get('extra_content')
                    return {'extra_content': copy.deepcopy(extra)} if isinstance(extra, dict) else {}
        return {}

    def complete_pending_turn(self, results: List[ToolResult]) -> None:
        """Report the executed results of the turn the loop stopped at (it never reached on_tool_complete)."""
        state = self._last_state if self._last_state is not None else AgentState()
        for result in results:
            self.on_tool_complete(result, state)

    def pending_tool_calls(self, pending: List[Any]) -> List[Dict[str, Any]]:
        """The pending calls, in OpenAI format, in the order the model made them."""
        ids = {getattr(call, 'id', None) for call in pending}
        return [dict(call) for call in (self._turns[-1][1] if self._turns else []) if call["id"] in ids]

    def client_messages(self) -> List[Dict[str, Any]]:
        """Public turns and tool results to append before the caller's own results."""
        messages: List[Dict[str, Any]] = []
        for content, calls in self._turns:
            if not calls:
                if content:
                    messages.append({"role": "assistant", "content": content})
                continue
            messages.append({"role": "assistant", "content": content, "tool_calls": [dict(call) for call in calls]})
            messages.extend(dict(self._results_by_call[call["id"]]) for call in calls
                            if call["id"] in self._results_by_call)
        return messages

    def on_budget_exceeded(self, budget_type: str, details: str) -> None:
        """Called when a budget constraint is violated.

        Translates to: on_node_error via FlowHooks.

        Note: Budget exceeded is treated as an error context since the
        loop terminated due to constraint violation.

        Args:
            budget_type: Which budget limit was exceeded.
            details: Human-readable details about the breach.
        """
        context = self._build_context(
            error_message=f"Budget exceeded ({budget_type}): {details}",
            inputs={"budget_type": budget_type, "details": details},
        )
        error = RuntimeError(context.error_message)
        context.error = error
        context.error_type = type(error).__name__
        self._safe_invoke_sync("on_node_error", context, {"error": error})

    # === Async Bridge: Pending Futures ===

    async def flush_pending_hooks(self) -> None:
        """Wait for all pending async hook tasks to complete.

        Snapshots _pending_futures to prevent list mutation race during
        asyncio.wait(). Cancels any timed-out tasks and clears the set.
        Safe to call multiple times (clears after each call).

        Task exceptions are handled via return_exceptions=True and are NOT
        propagated to the caller — errors are isolated per spec requirement.
        """
        if not self._pending_futures:
            return

        # Snapshot to prevent list mutation race during asyncio.wait
        futures = list(self._pending_futures)
        done, pending = await asyncio.wait(
            futures,
            timeout=self._flush_timeout,
            return_when=asyncio.ALL_COMPLETED,
        )

        if pending:
            logger.warning(
                "%d pending hook(s) timed out after %.1fs. Cancelling.",
                len(pending), self._flush_timeout,
            )
            for task in pending:
                task.cancel()

        # Clear ALL tasks — completed tasks are done, pending are cancelled
        self._pending_futures.clear()

    # === Internal Helpers ===

    def _safe_invoke_sync(
        self,
        hook_name: str,
        context: HookContext,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Invoke a FlowHooks method safely from a sync context.

        Since AgentHooks is sync but FlowHooks is async, this method:
        1. Uses registry.invoke() when a HookRegistry is available.
        2. Falls back to getattr on a single FlowHooks instance.
        3. If async and we have a running event loop, schedules it.
        4. If async but no event loop, logs a warning.
        5. If sync, calls directly.
        6. Catches all exceptions and logs them.

        Args:
            hook_name: The FlowHooks method name (e.g., 'on_llm_start').
            context: The HookContext to pass to the hook.
            extra: Optional extra keyword arguments for the hook method.
        """
        try:
            # Prefer registry mode (multi-hook dispatch)
            if self._registry is not None:
                self._invoke_via_registry(hook_name, context, extra)
                return

            # Fallback to single FlowHooks instance
            if self._flow_hooks is None:
                return  # No hooks configured

            method = getattr(self._flow_hooks, hook_name, None)
            if method is None:
                return  # Hook method not implemented (partial implementation)

            # FlowHooks methods may be async or sync
            if inspect.iscoroutinefunction(method):
                self._invoke_async_method(method, hook_name, context, extra)
            else:
                # Sync hook — call directly
                if extra is not None:
                    method(context, **extra)
                else:
                    method(context)

        except Exception as e:
            logger.warning(
                "HookRelay.%s raised exception: %s",
                hook_name,
                e,
                exc_info=True,
            )

    def _invoke_via_registry(
        self,
        hook_name: str,
        context: HookContext,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Invoke hook via HookRegistry (async, with error isolation).

        Uses asyncio.run_coroutine_threadsafe or ensure_future to bridge
        from sync AgentHooks context to async HookRegistry.invoke().

        Args:
            hook_name: The hook method name.
            context: The HookContext to pass.
            extra: Optional extra kwargs for the hook.
        """
        try:
            loop = asyncio.get_running_loop()
            if loop.is_running():
                # Schedule the async registry invoke in the event loop
                if extra is not None:
                    task = asyncio.create_task(
                        self._registry.invoke(hook_name, context, **extra)
                    )
                else:
                    task = asyncio.create_task(
                        self._registry.invoke(hook_name, context)
                    )
                self._pending_futures.add(task)
            else:
                logger.warning(
                    "HookRelay cannot invoke '%s' via registry: "
                    "event loop is not running.",
                    hook_name,
                )
        except RuntimeError:
            logger.warning(
                "HookRelay cannot invoke '%s' via registry: "
                "no event loop available (sync-only context). "
                "Hook event will NOT be delivered.",
                hook_name,
            )

    def _invoke_async_method(
        self,
        method,
        hook_name: str,
        context: HookContext,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Invoke an async FlowHooks method from sync context.

        Schedules the async call in the running event loop.

        Args:
            method: The async method to invoke.
            hook_name: Method name for logging.
            context: The HookContext to pass.
            extra: Optional extra kwargs.
        """
        try:
            loop = asyncio.get_running_loop()
            if loop.is_running():
                if extra is not None:
                    task = asyncio.create_task(method(context, **extra))
                else:
                    task = asyncio.create_task(method(context))
                self._pending_futures.add(task)
            else:
                logger.warning(
                    "FlowHooks.%s is async but event loop is not running. "
                    "Hook will be skipped in sync context.",
                    hook_name,
                )
        except RuntimeError:
            logger.warning(
                "HookRelay cannot invoke '%s' via async method: "
                "no event loop available (sync-only context). "
                "Hook event will NOT be delivered.",
                hook_name,
            )

    def get_collected_tool_data_for_yield(self, clear: bool = True) -> List[Dict[str, Any]]:
        """Return the tool events not yet drained, in the order they happened.

        Each event dict has ``type`` and its payload: ``tool_call`` and
        ``tool_result`` carry ``data`` (the structured payload for
        insert_tool_messages()); ``event`` carries a ready debug ``event``
        from ``collect_tool_side_events``. The loop starts every call of a
        turn, runs them, then reports their results, so a turn's calls come
        first, then what its tools reported, then its results, then the next
        turn's.

        When clear=True (default), the returned events are dropped, so each is
        returned once (F18 fix). ``collected_tool_calls`` keeps every call.

        Args:
            clear: If True, drop the returned events.
                Use clear=False for inspection/debugging purposes.

        Returns:
            list of event dicts.
        """
        events = list(self._tool_events)
        if clear:
            self._tool_events.clear()
        return events

    @property
    def collected_tool_calls(self) -> List[Dict[str, Any]]:
        """Every executed tool call of the loop (OpenAI format), drained or not."""
        return list(self._collected_tool_calls)
