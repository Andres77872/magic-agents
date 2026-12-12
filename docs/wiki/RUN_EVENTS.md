# Run events

`run_agent()` yields dicts `{"type": ..., "content": ..., "source_node"?, "source_node_path"?}`. Every type it can yield is declared in `magic_agents/events.py` (`RUN_EVENTS`), with a pydantic model of the whole event:

- `parse_event(event)` returns the declared model of an event, or raises for an undeclared one.
- `event_json(event)` returns the event as JSON text in one pass. The chat-completion chunk inside a `content` or `reasoning` event is dumped in that same pass: a consumer that writes events to a wire calls it once per event and parses nothing back.
- `run_events_schema()` is their JSON Schema, a `oneOf` keyed by `type`. Print it with `python -m magic_agents.events` or `python -m magic_agents.registry --events` (next to the node catalog).

`source_node` names the node the event comes from. `source_node_path` is its path from the top graph: the ids of the inner nodes it runs in, then its own (one id at the top).

## Stream events

These are what `run_agent()` has always yielded, with the same shape.

| Type | `content` |
| --- | --- |
| `content` | A chat completion chunk (magic-llm `ChatCompletionModel`) of a public output: `choices[0].delta.content`, and on the last chunk of a model reply its `usage` and `choices[0].finish_reason` (magic-llm's normalized value, with the provider's own in `native_finish_reason`), streamed or not. `usage` is magic-llm's `UsageModel` as the provider reported it: `prompt_tokens_details`, `completion_tokens_details`, `cached_tokens_write` and the raw `provider_usage` are passed through unchanged. |
| `reasoning` | A chunk whose delta carries `reasoning_content`. Reasoning is never part of a `content` event. |
| `debug` | A diagnostic object. A node failure has `node_id`, `error_type`, `error_message`, `error_code` when the failure is typed, and `lifecycle_reported` when `on_node_error` hooks already reported it. Other diagnostics have `event_type`: `GRAPH_START`, `ITERATION_START`, `ITERATION_END`, `SUBGRAPH_START`, `SUBGRAPH_END`, `HOOK_RESULT` (a controlled node's invocation record), `LLM_GENERATION`, `TOOL_CALL`, `TOOL_RESULT`, `TOOL_USAGE`, `SKILLS_AVAILABLE`, `CONDITIONAL_FALLBACK`, `COORDINATION_TERMINAL`, `FEEDBACK`, `INTERRUPTED` (a node asked for an answer: `node_id`, `data` = the request, [RESUMABLE_RUNS.md](RESUMABLE_RUNS.md)). A `TOOL_RESULT` whose result is an error also has `error_type` in its `data` (`ToolCallRejected` for a rejected approval); when the tool is a custom node that failed with its own error (an error end), the event also has `error_code`, next to `data` ([CUSTOM_NODES.md](CUSTOM_NODES.md#failing-with-its-own-error)). Validation errors have `error_type` `GraphValidationError` (or `HookValidationError`, `FetchTemplateValidationError`). |
| `loop_progress` | A loop starts an item: `loop_id`, `current` (from 0), `total`, `progress` (percent), `item_preview`, `elapsed_ms`, `estimated_remaining_ms`. |
| `execution_started` | Only with durable recording: the execution record was opened or resumed (`run_id`, `version`, `output_cursor`, `snapshot_digest`, `resumed`). |

A node's timing never travels in `content`: the content stream carries only what the graph sends to the user.

### An agent loop's events

An llm with executed tools ([llm.md](../nodes/llm.md#what-the-loop-delivers-and-in-what-order)) yields its events in the order the loop ran: for each turn, its text (`content` events, streamed), then its `TOOL_CALL`s in call order, then what the tools reported while running (`TOOL_USAGE`, `HOOK_RESULT`), then its `TOOL_RESULT`s in call order, then the next turn. Streamed, a turn's tool events are emitted when the loop yields its next chunk (the separator `"\n\n"` or the next turn's first chunk), so they come after the turn's text and before the next turn's. Not streamed, there is one `content` event (the answer), after every turn's tool events. The loop reports a turn's results only when all its calls are done, so no `TOOL_RESULT` comes before the turn's last `TOOL_CALL`.

The llm's `content` output (what `end` and downstream nodes receive) is the final turn's text, streamed or not; the earlier turns' text reaches only the `content` events and an edge from `stream`.

## Lifecycle events

With `run_agent(..., lifecycle_events=True)` (or `execute_graph(..., lifecycle_events=True)`), the stream also carries the run and its nodes. Without it, none of these are yielded.

| Type | When | `content` |
| --- | --- | --- |
| `run.started` | First event | `run_id`, `graph_type`, `timestamp` |
| `run.completed` | Last event: no node failed | `run_id`, `duration_ms`, `timestamp` |
| `run.failed` | Last event: a node failed, or the run was refused before it ran | also `failed_nodes`; and `error_type`, `error_code`, `error_message` when the run itself raised (the exception is raised after the event) |
| `run.interrupted` | Last event: a node's work was cancelled from inside the run, or the run waits for answers | also `error_type`. Cancelled: the run then raises; a consumer that cancels or closes the run gets no further event. Waiting for answers: `error_type` is `InterruptPending`, `interrupts` lists the requests (`interrupt_id`, `node_id`, `node_path`, `kind`, `message`, `schema`, `payload`), and the run ends without raising, its record `blocked` ([RESUMABLE_RUNS.md](RESUMABLE_RUNS.md)). |
| `node.started` | A node starts | `node_id`, `node_type`, `node_path`, `run_id`, `timestamp` |
| `node.completed` | It completed | also `duration_ms` |
| `node.failed` | It failed | also `duration_ms`, `error_type`, `error_code`, `retryable` (from a typed failure) |
| `node.skipped` | It was bypassed, or its policy skipped its failure | also `reason` (as `on_node_bypass`: `not_ready`, `upstream_error`, ...; `on_error_skip` with `error_code` for a policy skip) |

Node events come from the same points as the `on_node_*` lifecycle hooks, so they are in order with the node's output: a node's `content` chunks come after its `node.started` and before its `node.completed`. A node in a loop body reports once per item; a node of a sub-flow reports with its `node_path` (`["inner-id", "child-id"]`) and the sub-flow's `run_id`. The `void` node `build()` adds after the end nodes reports like any node.

A node waiting for an answer has `node.started` and no ending node event: its continuation reports it again from `node.started`.

## Consumers

api.magic_llm reads `execution_started`, `loop_progress`, `content`, `reasoning` and `debug`; none of those changed shape. (In an agent loop the `TOOL_CALL` / `TOOL_RESULT` events come turn by turn, between the turns' `content` events, where they used to come all calls then all results after the loop; it keys results by `tool_call_id`.) (It also handles `tool_call`, `tool_result` and `error` events, which `run_agent()` does not yield: tool calls travel as `debug` `TOOL_CALL` / `TOOL_RESULT`.) The lifecycle events are opt-in, so a caller that does not ask for them sees the same stream as before.
