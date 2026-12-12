# `inner`

## Purpose

Run a subgraph (a custom node) inside a parent graph, as a node or as an llm tool.

## Runtime class

- `NodeInner`
- model: `InnerNodeModel`

## Version 2

An `inner` node is a **custom node**: a saved graph with a declared interface,
used as a node or as an llm tool. Its subgraph is a version 2 graph (every
version 2 rule applies to it), given in exactly one of two ways:

| Field | Meaning |
| --- | --- |
| `flow` | The subgraph, embedded. |
| `ref` | The `metadata.id` of a saved graph, loaded at build by `build(..., graphs=resolver)` (see [CUSTOM_NODES.md](../wiki/CUSTOM_NODES.md)). |
| `revision` | Optional (string or integer), with `ref`: the revision to load. |
| `forward_streams` | `false` by default. `true` forwards the subgraph's streams to the run even when `stream` / `reasoning_stream` are not connected (see Visibility). |
| `tool_mode`, `tool_name`, `tool_description`, `tool_parameters`, `tool_timeout` | Tool mode (below). |
| `approval` | Tool mode only: `{"rejection": ..., "message"?: ...}`; each call waits for a person's approval ([RESUMABLE_RUNS.md](../wiki/RESUMABLE_RUNS.md)). |

Both or neither of `flow` and `ref` is an error (`INVALID_DATA` /
`INNER_FLOW_MISSING`). Version 1 field aliases, rejected in version 2:
`magic_flow` → `flow`, `graph` → `flow`, `subgraph` → `flow`.

### Ports

The node's ports come from its subgraph's interface (`graph_interface`):

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| in | one per named input (`user_input` with `data.input`) | the input's `port` | required when the input has no `default`; one edge, except `TOOL`: any number of edges, delivered to the subgraph as the list of their tools in edge order |
| in | `input` | ANY | required, one edge: the subgraph's chat message. Only when the subgraph has a chat input (`user_input` without `data.input`) or declares no named input |
| in | `extras` | JSON | one edge; same condition as `input` |
| in | `history` | MESSAGES | one edge, a context input (it never makes the node run on its own): the subgraph's conversation. Its chat input emits it on `history` and its chat nodes take it as their base; not wired, the subgraph has none (never the parent run's). Only when the subgraph has a chat input or a chat node. In tool mode it is fixed for every call |
| out | one per named output (`end` with `data.output`) | the type of what feeds that `end` | what reached that `end`; `null` when nothing did (a branch not taken) |
| out | `stream` | TEXT | streams the subgraph's `content` events to the run (see Visibility) |
| out | `content` | TEXT | the subgraph's text (streamed text, else what reached its `end` nodes); a named output called `content` replaces it |
| out | `extras` | JSON | the subgraph's extras; a named output called `extras` replaces it |
| out | `reasoning_stream` | TEXT | streams the subgraph's `reasoning` events to the run as `reasoning` (never as content) |

A named input or output whose name is not lower snake_case
(`INNER_PORT_NAME`), a named input called `input`/`extras`/`history` while those
generic ports exist, or a named output called `stream`/`reasoning_stream`
(`INNER_PORT_CONFLICT`) gets no port and is a validation error. Edges to the
derived ports are validated like any port: unknown name (`UNKNOWN_PORT`, the
message lists the derived ports), type (`PORT_TYPE_MISMATCH`), `required`
(`REQUIRED_INPUT`) and cardinality (`CARDINALITY`). A named input inside the
subgraph does not need a `default`: the node's port supplies it (an unwired
optional port keeps the default).

Values reach the subgraph as private copies, except `MODEL`, `SKILL` and
`TOOL` values (a model client, skills, tools), which are passed by reference.
A `MODEL` named input lets the parent pass its own client node's output into
the subgraph.

Mode `tool` (`tool_mode: true`): the inputs stay as above (a derived input is
required only when its type cannot be a tool argument: `MODEL`, `SKILL`,
`TOOL` without a default) and the only output is `tool` (TOOL).

### Visibility

What the run's caller sees of a subgraph (version 2 graphs):

- the subgraph's `content` events (its llm text streams) reach the run only
  when the node's `stream` output is connected, or `forward_streams: true`;
- its `reasoning` events only when `reasoning_stream` is connected, or
  `forward_streams: true`;
- otherwise they stay inside. The usage of each hidden provider response is
  still reported, as a debug event
  `{"type": "debug", "content": {"event_type": "TOOL_USAGE", "node_id": <inner id>, "data": {"type": "tool_usage", "data": {"id", "usage", "provider", "model"}, "source_node", "source_node_path"}}}`
  (the shape an inner tool's usage has);
- debug events and `SUBGRAPH_START` / `SUBGRAPH_END` are always forwarded;
- a subgraph's `send_message` nodes stream to the run under the same rule
  (their `stream` is a content stream of the subgraph).

An edge from `stream` (or `reasoning_stream`) delivers the whole streamed text
to its target once the subgraph finishes; the chunks also go to the run.

A version 1 graph keeps the old behavior: the migrator sets
`forward_streams: true` on every inner node not in tool mode.

### Tool mode

With `tool_mode: true` the node does not run its subgraph when the graph
reaches it. It emits a tool (connect `tool` to an llm's `tools`); each call
runs a fresh copy of the subgraph.

| Field | When left out |
| --- | --- |
| `tool_name` | the subgraph's `metadata.id`, else `ref`, when it is a valid tool name (`[a-zA-Z0-9_-]{1,64}`); else `run_flow` |
| `tool_description` | the subgraph's `metadata.description`, else `metadata.title`; else a generic description |
| `tool_parameters` | derived from the named inputs (below); with no named input, none (any object, given to the chat input) |
| `tool_timeout` | `30` seconds per call |

Derived parameters: `{"type": "object", "properties": {...}, "required": [...], "additionalProperties": false}`
with one property per named input that is not connected in the parent graph
and whose type can be an argument (not `MODEL`, `SKILL`, `TOOL`). Its schema
comes from the port type (`TEXT`/`CONTEXT`: string, `SCHEMA`: object,
`MESSAGES`: array of objects, `IMAGE`/`FILE`: array, others: any), plus the
input's `description` and `default`; it is required when the input is. A
connected input is fixed for every call (the parent's value) and is not a
parameter. An explicit `tool_name` / `tool_description` / `tool_parameters`
always wins.

Only the arguments the tool's parameters declare fill named inputs: with
explicit `tool_parameters` that leave out an input, an argument of that name
is ignored and the input keeps its connected value or its `default`. A
`tool_parameters` without `properties` passes every argument on.

The call's result: with named outputs, one output gives its value and several
give an object `{output name: value}`; magic-llm serializes it once as the
tool message (`json.dumps`: a text becomes a JSON string, an object its JSON,
so an output fed by a parser of `port: JSON` reaches the model as the object).
Without named outputs, the terminal value (as before). Model roles inside the
subgraph bind from the same `build(..., clients=...)`. The arguments are checked
against `tool_parameters` before the subgraph runs: an argument outside its
schema (a value not in an `enum`) is answered `{"error": "Invalid tool
arguments at <path>: ...", "type": "ValueError"}` and nothing runs.

The subgraph must contain an `end` node (it provides the result), or the
model is rejected at build.

## Internal handles

The names version 1 graphs used on edges (`build()` translates the version 2 ports to them):

| Port | Handle |
| --- | --- |
| `input` | `handle_user_message` |
| `extras` (in) | `handle_client_extras` |
| `history` | `handle_inner_history` |
| a named input `<name>` | `handle-inner-input-<name>` |
| `stream` | `handle_content_stream` |
| `content` | `handle_execution_content` |
| `extras` (out) | `handle_execution_extras` |
| `reasoning_stream` | `handle_reasoning_stream` |
| a named output `<name>` | `handle-inner-output-<name>` |
| `tool` | `handle-tool-definition` |

The subgraph's chat input carries the extras the `inner` node's `extras`
input received, as they are; nothing is added. Values reach a subgraph only
through its ports (named inputs, `input`, `extras`, `history`).
`parent_state_mapping` is not a field: version 1 mapped the parent run's
`flow_state` into the child's extras, a state `run_agent` never passed, and
the migrator drops it.

## Failures

The sub-flow fails when one of its nodes ends in `ERROR`: it raised, it timed out waiting for inputs, or it emitted `__bypass_all__`. This is decided from child node state (the executor's result sink), not from diagnostic frames: a child that emits a non-fatal diagnostic and still completes, for example a `JSONParseError` that an `onFinish` Hook recovers, leaves the sub-flow successful and its Result is delivered.

On failure the Inner node:

- forwards the child frames as usual, then emits `SUBGRAPH_END` with `status: "error"`
- raises `OperationFailure` with code `INNER_FLOW_FAILED`; its executor frame has `error_type: "OperationFailure"` and `error_code: "INNER_FLOW_FAILED"`
- delivers nothing: no `handle_execution_content`, no extras; downstream is bypassed (edge-scoped, see [EXECUTION_MODEL.md](../wiki/EXECUTION_MODEL.md))

The error message names the root cause: `Sub-flow step '<path>' failed: <error_code or error_type>: <message>` (a nested path is joined with `/`). The cause is the first child error frame, after the child's `GRAPH_START`, from a step that is in `failed_nodes`; a diagnostic from a step that recovered and completed (for example a `JSONParseError` an `onFinish` Hook repaired) is never named, even when it came first. Input-wait `TimeoutError`s (a producer still running when the child's `timeout` ran out) are effects: they are named only when no other step failed, and then the first frame of the run is the cause. A producer that completes without an output never causes one: that output's consumers are skipped (see [EXECUTION_MODEL.md](../wiki/EXECUTION_MODEL.md)). For a nested Inner Flow, the path continues into the step the nested Inner Flow itself named. The same message is the parent run's error (`on_node_error`).

| `error` field | Value |
|---|---|
| `code` | `INNER_FLOW_FAILED` |
| `retryable` | taken from the root-cause child's typed outcome when it has one (a Fetch HTTP 429/5xx or network error, a Hook-controlled node, a nested Inner Flow); otherwise `false` |
| `details.failed_nodes` | child node ids in `ERROR` |
| `details.cause_path` | path (relative to the sub-flow) of the step the message names, or `null` when no frame names one |
| `details.child_errors` | up to 20 `{node_path, error_type, error_message (at most 500 chars), error_code?}` in frame order, including diagnostics of steps that recovered; frame `context` dicts are never copied |
| `details.partial_content` | the text the sub-flow produced before failing (what reached End) |
| `details.child_run_id` | the child run id |

An `onError` lifecycle Hook targeting the Inner node receives this outcome and can recover it (`{"action": "outcome", "outcome": {"status": "success", "content": {"handle_execution_content": ...}}}`); downstream then receives the recovered value and the invocation record has `recovered: true`. `onFinish` sees `status: "error"` when it is not recovered. Under the node's own lifecycle Hooks the child trace (`SUBGRAPH_START`, child error frames, `SUBGRAPH_END`) stays in the stream in both cases; an Inner Flow reached through a Hook child call or redirect reports only through its invocation record. A redirect into a backup Inner Flow that fails adopts the backup's `INNER_FLOW_FAILED` error, so the redirecting node fails too (no empty success). In a Loop, a failed iteration aggregates `null`, or the recovered value.

### Tolerated failures inside the sub-flow

Any child node in `ERROR` fails the Inner Flow, including a failure the sub-flow itself absorbs: a Loop item whose body step fails (its slot is `null`), or a fan-in step that renders with the inputs that did arrive. This is the same rule as a top-level run, which also ends with `on_graph_error` in those cases. What reached End is not delivered downstream; it is kept in `error.details.partial_content`. To keep such a degraded Result, add an `onError` Hook on the Inner node that adopts it:

```python
def adopt(context, chat_log):
    partial = context.outcome["error"]["details"]["partial_content"]
    return {"action": "outcome", "outcome": {"status": "success",
            "content": {"handle_execution_content": partial}}}
```

Tool mode follows the same rule: the tool call fails with `OperationFailure("INNER_FLOW_FAILED")` whose message starts with `Inner tool failed:`; the model receives `{"error": "Inner tool failed: sub-flow step '...' failed: ...", "type": "OperationFailure"}`.

A sub-flow can fail with its own error instead: when the step that failed first is an error end (`end` with `error: true`, [end.md](end.md)), or an inner node failing with one, the Inner node fails with that failure (`GraphFailure`, its `error_code` the declared `code`, its routed `error` `{code, message, type, retryable, details}`), and in tool mode the model receives `{"error": "<message>", "type": "<type>"}` and the `TOOL_RESULT` debug event carries `error_code`.

## Gotchas

- malformed `magic_flow` does not crash build; execution emits a `ConfigurationError` diagnostic and `__bypass_all__` (an `InputError` when `handle_user_message` is missing), so the node fails and downstream is bypassed. Under a lifecycle Hook this is the typed outcome `NODE_ERROR`
- the child run's `flow_state` (the run-local dict Hook code may use) starts empty: it is the child's own, never the parent's
- the child graph uses its own `timeout` (default 60 s), not the parent's
- when a Hook-controlled Inner node is cancelled by its invocation budget (or interrupted by an unexpected exception), the kept trace still closes every open sub-flow with a `SUBGRAPH_END` (`status: "error"`, `reason: "cancelled"` or `"interrupted"`)

## Example

A custom node by reference, used as a node (`judge` from the standard
library: named inputs `candidate`, `criteria`; named output `verdict`):

```json
{"id": "check", "type": "inner", "data": {"ref": "judge"}}
```

```json
{"id": "e1", "source": "draft", "sourceHandle": "reply", "target": "check", "targetHandle": "candidate"}
```

The same node as a tool: `{"id": "check", "type": "inner", "data": {"ref": "judge", "tool_mode": true}}`,
with `tool` connected to an llm's `tools`. See [CUSTOM_NODES.md](../wiki/CUSTOM_NODES.md)
and the graphs in [library/](../../library/).
