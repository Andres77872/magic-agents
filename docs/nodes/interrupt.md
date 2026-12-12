# `interrupt`

## Purpose

Stop the run until a person answers: an approval (yes or no), a value, or a
choice. The run ends `blocked` with the request; a continuation of its record
with the answer goes on from this node. Nodes that already ran are not run
again. How runs are recorded and continued: [../wiki/RESUMABLE_RUNS.md](../wiki/RESUMABLE_RUNS.md).

The run must be recorded (`RuntimeConfig(execution_store=..., execution_snapshot=...)`).
A graph with an interrupt and no execution store is refused before any node
runs (`InterruptError`, code `interrupt_requires_execution_store`).

## Runtime class

- `NodeInterrupt`
- model: `InterruptNodeModel`

## Version 2

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| in | `payload` | ANY | one edge; context shown with the request, must be JSON |
| in | `message` | TEXT | one edge; the question, wins over `data.message`. A context input: it never makes the node run on its own |
| out | `answer` | TEXT | the answer (kind `input` without `schema`) |

Mode `approval` (kind `approval`):

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| out | `answer` | JSON | `{"approved": bool, "message"?: str}` |
| out | `decision` | TEXT | `approved` or `rejected` |

Mode `choice` (kind `choice`):

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| out | `answer` | TEXT | the option chosen |
| out | `decision` | TEXT | the option chosen |

Mode `schema` (kind `input` with `schema`):

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| out | `answer` | JSON | the answer, valid for `schema` |

`decision` is the value a `conditional` routes on (`"condition": "{{ decision }}"`
with outputs `approved` / `rejected`, or one output per option).

## Config fields

| Field | Default | Meaning |
| --- | --- | --- |
| `kind` | `"input"` | `approval`, `input` or `choice`. |
| `message` | `null` | What the person is asked. The `message` input wins; one of them is required when the node runs. |
| `schema` | `null` | Kind `input` only: the JSON Schema of the answer. Checked as a JSON Schema at build. Unset: the answer is a string. |
| `choices` | `null` | Kind `choice` only: at least two distinct non-blank strings. |

Inconsistent data (a `schema` on another kind, `choices` on another kind, fewer
than two choices, an invalid schema) is a build error, `INVALID_DATA`.

## The request

Without an answer the node records its request and raises `InterruptPending`
(not a node failure: no `on_error` policy, retry or `on_node_error` hook sees
it). The request is:

| Field | Meaning |
| --- | --- |
| `interrupt_id` | The id to answer. Derived from the node invocation, so it is the same in every continuation of it. |
| `node_id`, `node_path` | The node, and its path from the top graph (inner node ids first). |
| `kind`, `message` | As configured. |
| `schema` | The JSON Schema every answer must match: the approval object, `{"type": "string", "enum": choices}`, `schema`, or `{"type": "string"}`. |
| `payload` | The `payload` input. |

It is in `run.interrupted` (`content.interrupts`), in the `INTERRUPTED` debug
event, in `result['interrupts']` and in `pending_interrupts(record)`.

## Important behavior

- Only what depends on the node waits: its descendants never start (they are
  not recorded either), every other branch finishes.
- In a loop body the iteration is not complete; the continuation enters the
  same iteration (the earlier ones are not run again).
- In an inner flow (a custom node used as a node) the inner node waits too;
  the continuation runs the flow again from its record. An interrupt inside a
  flow used as a tool is refused (`interrupt_inside_tool_unsupported`): declare
  `approval` on the tool instead.
- A coordinated run (messaging participants) refuses a graph that can
  interrupt before any node runs (`unsupported_coordination_capability`).
- Several interrupts of one run are one list; each is answered by its id, in
  one continuation or in several.

## Example

```json
{"id": "ask", "type": "interrupt", "data": {
  "kind": "approval", "message": "Publish this draft?"}}
```

```json
{"id": "city", "type": "interrupt", "data": {
  "message": "Which city?", "schema": {"type": "string", "minLength": 2}}}
```

`library/examples/ask_for_missing_input.json` asks inside a custom node
(`library/nodes/ask_when_missing.json`).
