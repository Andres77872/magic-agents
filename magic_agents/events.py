"""Run events: every event type ``run_agent()`` yields, its payload, and one serializer.

An event is a dict ``{"type": <event type>, "content": <payload>, ...}``.
``RUN_EVENTS`` declares each type with a pydantic model of the whole event;
``run_events_schema()`` is their JSON Schema (``python -m magic_agents.events``),
and ``event_json()`` turns an event into its JSON text in one pass. The guide
is docs/wiki/RUN_EVENTS.md.

The stream types (``content``, ``reasoning``, ``debug``, ``loop_progress``,
``execution_started``) are the ones run_agent() has always yielded, with the
same shape. The lifecycle types (``run.*`` and ``node.*``) are yielded only
when the caller asks for them: ``run_agent(..., lifecycle_events=True)``.
"""
from __future__ import annotations

import json
from datetime import date, datetime
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

# ``content.event_type`` values of debug events the runtime yields today.
DEBUG_EVENT_TYPES = (
    'GRAPH_START', 'ITERATION_START', 'ITERATION_END', 'SUBGRAPH_START', 'SUBGRAPH_END', 'HOOK_RESULT',
    'LLM_GENERATION', 'TOOL_CALL', 'TOOL_RESULT', 'TOOL_USAGE', 'SKILLS_AVAILABLE', 'CONDITIONAL_FALLBACK',
    'COORDINATION_TERMINAL', 'FEEDBACK', 'INTERRUPTED',
)


class _Event(BaseModel):
    model_config = ConfigDict(extra='forbid', arbitrary_types_allowed=True)

    source_node: Optional[str] = Field(default=None, description='The node the event comes from.')
    source_node_path: Optional[list[str]] = Field(
        default=None, description='Its path from the top graph: inner node ids, then the node (one id at the top).')


# ── stream events (always yielded) ────────────────────────────────────────

class ContentEvent(_Event):
    """Text the graph sends to the user, as it streams: one chunk of a public output."""

    type: Literal['content']
    content: Any = Field(description=(
        'A chat completion chunk (magic_llm ChatCompletionModel): id, model, choices[0].delta.content, and on the '
        'last chunk of a model reply its usage. Serialized with event_json() it is that chunk as JSON.'))


class ReasoningEvent(_Event):
    """The model's reasoning as it streams. Never part of a content event."""

    type: Literal['reasoning']
    content: Any = Field(description='A chat completion chunk whose delta carries reasoning_content.')


class DebugContent(BaseModel):
    """A diagnostic. Node failures carry node_id and error_type (and error_code when typed)."""

    model_config = ConfigDict(extra='allow')

    event_type: Optional[str] = Field(default=None, description='One of DEBUG_EVENT_TYPES; absent on a node failure.')
    node_id: Optional[str] = None
    error_type: Optional[str] = None
    error_code: Optional[str] = Field(default=None, description='The typed failure code, when the failure is typed.')
    error_message: Optional[str] = None
    lifecycle_reported: Optional[bool] = Field(
        default=None, description='The failure was already reported to on_node_error hooks.')
    timestamp: Optional[str] = None


class DebugEvent(_Event):
    """Diagnostics: validation errors, node failures, loop iterations, hook and tool records."""

    type: Literal['debug']
    content: DebugContent


class LoopProgress(BaseModel):
    model_config = ConfigDict(extra='forbid')

    loop_id: str
    current: int = Field(description='The index of the item starting now (from 0).')
    total: int
    progress: float = Field(description='Percent of items started.')
    item_preview: str
    elapsed_ms: float
    estimated_remaining_ms: float


class LoopProgressEvent(_Event):
    """A loop starts an item."""

    type: Literal['loop_progress']
    content: LoopProgress


class ExecutionStartedEvent(_Event):
    """Durable recording opened (or resumed) its execution record. Only with core storage."""

    type: Literal['execution_started']
    content: dict[str, Any] = Field(description='run_id, version, output_cursor, snapshot_digest, resumed.')


# ── lifecycle events (run_agent(..., lifecycle_events=True)) ──────────────

class RunStarted(BaseModel):
    model_config = ConfigDict(extra='forbid')

    run_id: Optional[str]
    graph_type: Optional[str]
    timestamp: str


class RunEnded(BaseModel):
    model_config = ConfigDict(extra='forbid')

    run_id: Optional[str]
    duration_ms: float
    timestamp: str


class RunFailed(RunEnded):
    failed_nodes: list[str] = Field(description='Nodes that ended in error.')
    error_type: Optional[str] = Field(default=None, description='Set when the run itself raised.')
    error_code: Optional[str] = None
    error_message: Optional[str] = None


class InterruptRequest(BaseModel):
    """A question the run waits on (docs/nodes/interrupt.md). Answer it with
    ``RuntimeConfig(execution_restore=<record>, execution_resume={interrupt_id: answer})``."""

    model_config = ConfigDict(extra='forbid', populate_by_name=False)

    interrupt_id: str = Field(description='The id to answer; stable across continuations.')
    node_id: str = Field(description='The node that asks: an interrupt node, or the llm whose tool call waits.')
    node_path: list[str] = Field(description='Its path from the top graph: inner node ids, then the node.')
    kind: Literal['approval', 'input', 'choice']
    message: Optional[str] = Field(description='What the person is asked.')
    answer_schema: dict[str, Any] = Field(alias='schema', description='The JSON Schema the answer must match.')
    payload: Any = Field(default=None, description=(
        "Context for the person: the interrupt node's payload input, or for a tool approval "
        "{tool, tool_call_id, arguments}."))


class RunInterrupted(RunEnded):
    error_type: str = Field(description=("'InterruptPending' when the run waits for answers; otherwise the "
                                         "exception that stopped it from inside."))
    interrupts: Optional[list[InterruptRequest]] = Field(
        default=None, description='The requests the run waits on; absent when a node\'s work was cancelled.')


class RunStartedEvent(_Event):
    """The first event of a run."""

    type: Literal['run.started']
    content: RunStarted


class RunCompletedEvent(_Event):
    """The last event of a run whose nodes all completed or were skipped."""

    type: Literal['run.completed']
    content: RunEnded


class RunFailedEvent(_Event):
    """The last event of a run in which a node failed, or that was refused before it ran."""

    type: Literal['run.failed']
    content: RunFailed


class RunInterruptedEvent(_Event):
    """The last event of a run stopped from inside (a node's work was cancelled; the run then raises), or of a
    run waiting for answers (``content.interrupts``; the run ends without raising, its record ``blocked``)."""

    type: Literal['run.interrupted']
    content: RunInterrupted


class NodeLifecycle(BaseModel):
    model_config = ConfigDict(extra='forbid')

    node_id: str
    node_type: Optional[str]
    node_path: list[str] = Field(description='Inner node ids from the top graph, then the node.')
    run_id: Optional[str] = Field(description='The run (graph or sub-flow) the node belongs to.')
    timestamp: str


class NodeEnded(NodeLifecycle):
    duration_ms: Optional[float] = Field(description='How long the node ran.')


class NodeFailed(NodeEnded):
    error_type: str
    error_code: Optional[str] = None
    retryable: Optional[bool] = Field(default=None, description='From a typed failure; null when untyped.')


class NodeSkipped(NodeLifecycle):
    reason: str = Field(description=('As on_node_bypass (not_ready, upstream_error, ...), or on_error_skip: the node '
                                     'failed and its policy skips the failure.'))
    error_code: Optional[str] = Field(default=None, description='The skipped failure (on_error_skip).')


class NodeStartedEvent(_Event):
    type: Literal['node.started']
    content: NodeLifecycle


class NodeCompletedEvent(_Event):
    type: Literal['node.completed']
    content: NodeEnded


class NodeFailedEvent(_Event):
    type: Literal['node.failed']
    content: NodeFailed


class NodeSkippedEvent(_Event):
    type: Literal['node.skipped']
    content: NodeSkipped


RUN_EVENTS: dict[str, type[_Event]] = {
    model.model_fields['type'].annotation.__args__[0]: model
    for model in (ContentEvent, ReasoningEvent, DebugEvent, LoopProgressEvent, ExecutionStartedEvent,
                  RunStartedEvent, RunCompletedEvent, RunFailedEvent, RunInterruptedEvent,
                  NodeStartedEvent, NodeCompletedEvent, NodeFailedEvent, NodeSkippedEvent)
}

RunEvent = Annotated[Union[tuple(RUN_EVENTS.values())], Field(discriminator='type')]
_ADAPTER = TypeAdapter(RunEvent)


def parse_event(event: dict) -> _Event:
    """The declared model of a yielded event; raises pydantic.ValidationError for an undeclared one."""
    return _ADAPTER.validate_python(event)


def run_events_schema() -> dict:
    """The JSON Schema of every run event (a ``oneOf`` keyed by ``type``)."""
    schema = _ADAPTER.json_schema(mode='serialization')
    schema['title'] = 'magic-agents run event'
    schema['description'] = ('One event yielded by run_agent(). The content of content and reasoning events is a '
                             'chat completion chunk; see docs/wiki/RUN_EVENTS.md.')
    return schema


def _plain(value: Any) -> Any:
    if hasattr(value, 'model_dump'):
        return value.model_dump(mode='json')
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    raise TypeError(f'{type(value).__name__} is not part of a run event')


def event_json(event: dict) -> str:
    """The event as JSON text, in one pass (model payloads such as content chunks included)."""
    return json.dumps(event, default=_plain, ensure_ascii=False)


def timestamp() -> str:
    from datetime import UTC
    return datetime.now(UTC).isoformat()


if __name__ == '__main__':  # python -m magic_agents.events: print the JSON Schema
    import sys
    sys.stdout.write(json.dumps(run_events_schema(), indent=2, ensure_ascii=False) + '\n')
