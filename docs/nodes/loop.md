# `loop`

## Purpose

Run a body once per item of a list (list mode), or again and again until a condition holds (until mode), and aggregate what each iteration fed back.

## Runtime class

- `NodeLoop`
- model: `LoopNodeModel` validates `data` (unknown fields fail); `NodeLoop` receives `max_iterations`, `until` and `delay`, and `data.handles` renames its handles

## Version 2

Graph JSON version 2 edges use these port names ([GRAPH_FORMAT_V2.md](../wiki/GRAPH_FORMAT_V2.md)). The `handle…` names elsewhere on this page are the internal names that version 1 graphs used; `build()` translates.

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| in | `list` | JSON | list mode: required, one edge |
| in | `start` | ANY | until mode: required, one edge (the first item) |
| in | `loop` | ANY | many edges |
| in | `max_iterations` | JSON | optional, one edge; overrides `data.max_iterations` for this run |
| in | `delay` | JSON | optional, one edge; overrides `data.delay` for this run |
| out | `item` | ANY |  |
| out | `end` | JSON |  |

The mode is chosen by `data.until`: without it the loop is in list mode (`list` input), with it in until mode (`start` input). Each mode accepts only its own item input; the other is refused at build with `UNKNOWN_PORT`.

## Data

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `max_iterations` | integer >= 1 | `null` | list mode: the longest list accepted; until mode: the most iterations run (required, here or on the `max_iterations` input) |
| `until` | string (Jinja expression) | `null` | sets until mode; the loop ends after the first iteration for which it is true |
| `delay` | number >= 0 (seconds) | `null` (no wait) | wait before every iteration after the first, in both modes |

## Default inputs

- `handle_list` (list mode) or `handle_start` (until mode)
- `handle_loop`
- `handle_max_iterations`, `handle_delay`

## Default outputs

- `handle_item`
- `handle_end`

## Important behavior

- accepts a JSON string or Python list. Anything else fails the loop with `LOOP_INPUT_NOT_A_LIST` (details `received_type`); no list input at all fails it with `LOOP_INPUT_MISSING`. Both are typed failures (`error_type` `OperationFailure`, `retryable: false`)
- emits each item during iteration
- aggregates values fed back into `handle_loop`
- runs in the same reactive executor as every other node; a graph may hold any number of loops, side by side or nested (see [Scheduling](#scheduling))
- `data.max_iterations` (positive integer, optional) is the longest list the loop accepts. Unset, every item runs (there is no hidden cap). A longer list fails the loop before any item runs, with error code `LOOP_MAX_ITERATIONS_EXCEEDED` (`retryable: false`, details `items` and `max_iterations`); its outputs are skipped and the run fails. No item is dropped. Unknown `data` fields are rejected at build, as for every other node
- `max_iterations` and `delay` can also arrive on their input ports (a number, or a JSON string of one); a value that arrived overrides `data` for that run, a `null` keeps `data`. A value of the wrong kind fails the loop before any iteration with `LOOP_SETTING_INVALID` (details `setting`, `received_type`)
- `delay` waits that many seconds before every iteration after the first (list and until mode). Cancelling the run ends the wait at once: the loop task is cancelled like any other node task

## Until mode

`data.until` turns the loop into a repeat-until: a do-while over the fed-back value, for polling a job, paginating, or retrying a step until its result is good.

- The first iteration's `item` is the value on `start`. Each later iteration's `item` is the value the previous iteration fed back on `loop`, so a body can carry state (a cursor, a page token, the last status) from one iteration to the next. A body that polls a fixed URL reads it from a node before the loop, which keeps its value for every iteration.
- After each iteration the expression is evaluated in the sandboxed Jinja environment of `parser` (with its `fromjson`, `tojson` and regex filters and `now()`, so a loop can stop at a deadline: `now().epoch_ms >= value.deadline_ms`) with `value` (what this iteration fed back), `item` (what it received) and `iteration` (0-based index). The loop ends after the first iteration for which it is true, and `end` emits the list of every iteration's fed-back value (the last one is the value that met the condition).
- The bound is required: `data.max_iterations` or an edge into `max_iterations`. A graph with neither is refused at build (`REQUIRED_INPUT`), and a run where neither delivered fails with `LOOP_UNBOUNDED`. After `max_iterations` iterations without the condition holding, the loop fails with `LOOP_MAX_ITERATIONS_EXCEEDED` (`retryable: false`, details `iterations`, `max_iterations`, `until`). The loop never stops quietly at the bound.
- An expression that raises (for example a filter on the wrong type) fails the loop with `LOOP_UNTIL_FAILED` (details `iteration`, `exception_type`). An expression that does not compile is refused at build (`INVALID_DATA`).
- `loop_progress` events carry `total` = `max_iterations` in until mode (the most iterations the loop may run).
- With durable recording, a resumed until loop continues after its last completed iteration with the item and aggregate it had recorded, and with the decision recorded for that iteration (whether the condition held then): the condition is not evaluated again, so one that reads the clock does not change what the run already decided.

## Scheduling

Loop behavior does **not** come from `NodeLoop.process()` alone. `execute_graph_reactive()` runs the loop node as an ordinary node task that, when its list arrives, runs its body once per item.

- **Body.** The body of a loop is every node reachable from its `item` output, stopping at its own `loop` input (`magic_agents/util/loop_topology.py`). The edges into `loop` are feedback edges: they never trigger the loop node itself.
- **Per item.** The executor clears the body (see [Iteration inputs](#iteration-inputs)), emits `loop_progress` and an `ITERATION_START` debug frame, delivers the item, runs every body node as its own task (independent branches of one item run concurrently), waits for them, stores what reached `loop` as this item's slot, and emits `ITERATION_END`. Items run one after another, in list order.
- **After the last item.** The aggregated list goes out of `end`, and nodes downstream of `end` run as usual. Those nodes wait for the loop however long it runs: while a loop upstream of them is running, their input wait (the graph `timeout`) does not expire; it starts again when the loop ends. The loop's own length is bounded by its list or its `max_iterations`. A loop with an empty list runs no item: its body nodes are skipped (`on_node_bypass` reason `not_ready`, metadata `phase: "loop_no_iterations"`) and `end` emits `[]`.
- **Nesting.** A loop in another loop's body is a body node of the outer loop and runs its own items within each outer item. A loop may sit inside an Inner Flow, and an Inner Flow inside a loop body. A node belongs to the innermost loop whose body holds it. Two loops whose bodies overlap without one holding the other are refused at build with `LOOP_BODY_OVERLAP` (the error lists both loop ids in `node_ids`).
- **Coordination.** Loops work in coordinated graphs. A coordination participant inside a loop body is refused at build (`unsupported_coordination_topology`): a participant is admitted once per run, not once per item.
- **Durable recording.** Every loop has its own cursor in the graph scope's record (`loops`, by key): loops one after another, side by side or nested, in list or until mode. A loop nested in another's body has one cursor per iteration of the enclosing loop (key `outer:<i>/inner`, deeper levels likewise); the cursors of an iteration's nested loops are dropped when that iteration completes. A continuation re-enters each loop at the first iteration that did not complete, and never runs a completed one again. Each node record carries its phase: `loop:static`, `loop:iteration:<i>` (`loop:iteration:<i>/<j>` when nested) or `loop:post`.
- **Bypass metadata.** In a graph with loops, `on_node_bypass` metadata says where the skip happened: `phase: "iteration"` and `iteration` (plus `iterations`, outermost first, when nested) inside a body, `phase: "static"` or `phase: "post_loop"` outside one.

## Iteration inputs

Each iteration starts clean. Inputs that iteration nodes receive from the loop item or from other iteration nodes are cleared before the next item; inputs from nodes that ran before the loop are kept.

- A body step runs with whatever arrived **for this item**, and is skipped when no value from the loop item or from another body step arrived (its producer failed, was bypassed, or completed without emitting that handle). Pre-loop inputs such as a Client or a fixed Text never make it run on their own, so an `llm` whose message producer failed is skipped rather than called without a message.
- A body step that still received some per-item value (for example the item itself) runs without the missing one, and its output reaches the slot.
- The slot is `null` when the step feeding `handle_loop` failed or was skipped; it never repeats the previous item's value.
- A skip caused by a failure is reported with `on_node_bypass` reason `upstream_error`; one caused by a silent producer with `not_ready`.
- A failure in any iteration still fails the run. Inside an Inner Flow this fails the Inner Flow too (see [inner.md](inner.md#tolerated-failures-inside-the-sub-flow)).

## Gotchas

- generic cycles are not the same thing as loop support
- every body node runs again for each item (its previous result is cleared first), so an `llm` in a body does not need `iterate: true` for that

## Example

Each item of the input list is rendered by a parser and fed back; `handle_end`
receives the aggregated results:

```json
{
  "nodes": [
    {"id": "input", "type": "user_input"},
    {"id": "loop", "type": "loop"},
    {"id": "target", "type": "parser", "data": {"text": "{{ handle_parser_input }}"}},
    {"id": "end", "type": "end"}
  ],
  "edges": [
    {"source": "input", "target": "loop", "sourceHandle": "handle_user_message", "targetHandle": "handle_list"},
    {"source": "loop", "target": "target", "sourceHandle": "handle_item", "targetHandle": "handle_parser_input"},
    {"source": "target", "target": "loop", "sourceHandle": "handle_parser_output", "targetHandle": "handle_loop"},
    {"source": "loop", "target": "end", "sourceHandle": "handle_end", "targetHandle": "handle_flow_input"}
  ]
}
```

Run it with `build(spec, message='["alpha", "beta"]')`.

### Polling a job (until mode, version 2)

Submit the message as a prompt once, then poll the status URL every 2 seconds until the job reports `COMPLETED`, at most 30 times:

```json
{
  "schema_version": 2,
  "nodes": [
    {"id": "input", "type": "user_input"},
    {"id": "submit", "type": "fetch", "data": {"url": "https://queue.example/jobs", "method": "POST", "json_data": {"prompt": "{{ handle_fetch_input }}"}}},
    {"id": "status_url", "type": "parser", "data": {"text": "{{ job.status_url }}"}},
    {"id": "poll", "type": "loop", "data": {"until": "value.status == 'COMPLETED'", "max_iterations": 30, "delay": 2}},
    {"id": "status", "type": "fetch", "data": {"method": "GET"}},
    {"id": "out", "type": "end"}
  ],
  "edges": [
    {"source": "input", "sourceHandle": "message", "target": "submit", "targetHandle": "input"},
    {"source": "submit", "sourceHandle": "response", "target": "status_url", "targetHandle": "job"},
    {"source": "submit", "sourceHandle": "response", "target": "poll", "targetHandle": "start"},
    {"source": "status_url", "sourceHandle": "text", "target": "status", "targetHandle": "url"},
    {"source": "poll", "sourceHandle": "item", "target": "status", "targetHandle": "input"},
    {"source": "status", "sourceHandle": "response", "target": "poll", "targetHandle": "loop"},
    {"source": "poll", "sourceHandle": "end", "target": "out", "targetHandle": "input"}
  ]
}
```

`poll.end` is the list of statuses; its last element is the completed one. The library node `image_generate_queue` ([../wiki/CUSTOM_NODES.md](../wiki/CUSTOM_NODES.md)) is this flow for a fal-style queue.
