# Execution model

Magic Agents executes graphs reactively.

## Normal reactive execution

`execute_graph_reactive()` creates a task for every node up front.

Each node task:

1. waits for its inputs through `NodeInputTracker`
2. executes when ready
3. stores outputs keyed by handle name
4. propagates outputs through matching edges
5. emits streaming/debug events immediately through an output queue

`NodeInputTracker` readiness is edge-aware: incoming values are tracked by edge ID, not just by handle name. That matters for correct fan-in behavior when multiple edges target the same handle.

## Why this is reactive

There is no single imperative "walk the graph from a start node" loop.

Instead:

- readiness comes from incoming edges
- nodes with no incoming edges are immediately ready
- multiple independent branches can execute concurrently
- output routing is handle-based, not node-type-based

A graph's entry points are simply the nodes with no incoming edges.

## Event types you will see

`run_agent()` always yields dicts with a `type` key:

| Event type | Shape and meaning |
| --- | --- |
| `content` | `{"type": "content", "content": <ChatCompletionModel chunk>, "source_node": id, "source_node_path": [...]}`: user-facing streaming chunk |
| `debug` | `{"type": "debug", "content": {...}}`: structured debug/error payload |
| `loop_progress` | per-iteration loop progress event |
| `debug_summary` | only forwarded when a node emits one; the executor does not produce a final summary |

Handle-named outputs such as `handle_generated_content` are internal: they are stored in `node.outputs` and routed along edges, never yielded to the caller.

## Handle-driven routing

Nodes emit events with `yield_static(content, content_type=...)`.

The executor then:

1. matches `edge.sourceHandle`
2. invokes an enabled edge Hook, when configured, and waits for its callback to finish
3. sends the original payload into the target node under `edge.targetHandle`

The referenced `hook` node always runs before the payload reaches that target. Its returned events are emitted separately and do not replace the payload. Hook errors and timeouts are isolated; the original payload is still forwarded.

See [HANDLES_AND_ROUTING.md](HANDLES_AND_ROUTING.md).

## Hook lifecycle integration

The executor integrates a hook system in addition to debug observers.

- graph-level hooks come from `RuntimeConfig` / `HookRegistry`
- graph instances can also carry a graph-level `hooks` object on `AgentFlowModel`
- lifecycle callbacks include graph start/end/error, node start/end/error/bypass, and LLM/tool-specific hook points
- hook failures are isolated and logged; hooks are observer-style and are not supposed to mutate control flow

There is also a `hook` node type (`NodeHook`) that executes a Python function template with a `HookContext` input and dedicated user/debug/feedback outputs.

## Conditional routing and bypass

Conditional execution is protocol-based.

- a conditional-like node exposes `condition_template` before execution
- after execution it persists `selected_handle`
- the executor bypasses non-selected downstream branches recursively
- `__bypass_all__` is used for error cases where no branch should continue

If a conditional selects a handle with no matching outgoing edge, the executor emits a `GraphRoutingError` debug event, marks the conditional as a failed node (the run ends with `on_graph_error`, and a sub-flow that hits it fails its Inner Flow node) and bypasses all downstream targets. Both executors (static and loop) treat it the same way.

## Node failures and the error cascade

A node fails when it raises, times out waiting for its inputs, or emits `__bypass_all__`. The executor marks it `ERROR`, emits an error frame (`node_id`, `error_type`, `error_message`; `error_code` when the failure is a typed `OperationFailure`, and a sanitized `context` for Fetch), and the run ends with `on_graph_error` instead of `on_graph_end`. Nothing the failed node yielded is delivered downstream.

The cascade is edge-scoped. Each outgoing edge of the failed node is marked bypassed; a downstream node is bypassed (reason `upstream_error`, recursively) only when **all** its incoming edges are bypassed. A fan-in node keeps waiting for its other in-flight inputs and runs once with what arrived, so the outcome does not depend on which producer finishes first. A node that receives nothing is skipped.

### Outputs a node completes without

A node can complete without emitting some of its outputs (an llm that called no tool emits no `tool_calls`; a conditional emits only the route it took; a node with `policy.on_error: "route"` emits its outputs or its `error`). When the node completes, the edges of every output it did not emit are bypassed, as for a route not taken. A consumer of such an edge runs with what did arrive (a fan-in or join) or is skipped (`on_node_bypass`, reason `not_ready`) when nothing did; it never waits for the graph `timeout`. In a loop body the same holds per iteration.

A node's `data.policy` can bound its run (`timeout`), repeat it after a retryable failure (`retry`), and turn a failure into a skip, a routed error or fallback outputs (`on_error`) so the run goes on. See [NODE_POLICY.md](NODE_POLICY.md).

### Result sink

`execute_graph_reactive(..., result={})` fills the dict when the run finishes: `has_errors` (any node ended in `ERROR`, or blocking validation aborted the run), `failed_nodes`, `summary` (`get_execution_summary()`) and `node_errors` (`{node_id: {error_type, error_code, retryable}}`; `retryable` is set only for typed failures, and a failed Inner Flow also has `cause_path`). Inner Flow step and tool mode use it to decide whether the sub-flow failed.

### Inner Flow failures

An Inner Flow fails when a node of its sub-flow ends in `ERROR` (child node state, not the presence of diagnostic frames: a `JSONParseError` diagnostic recovered by a Hook leaves the sub-flow successful). The Inner node then emits `SUBGRAPH_END` with `status: "error"` and raises `OperationFailure("INNER_FLOW_FAILED")` (or, when the step that failed first is an error end, the failure the sub-flow declared there: [CUSTOM_NODES.md](CUSTOM_NODES.md#failing-with-its-own-error)), so it is an ordinary failed node: downstream is bypassed, `on_node_error` fires, and `onError` / `onFinish` lifecycle Hooks on it see the typed outcome and can recover it. The partial result is not delivered; it is in `error.details.partial_content`. This holds for a failure the sub-flow tolerates too (a Loop item that fails, a fan-in that renders with the other inputs): an `onError` Hook can adopt `partial_content` to keep the degraded Result. See [../nodes/inner.md](../nodes/inner.md).

## Loop execution

Loops run in `execute_graph_reactive()` like every other node; there is no separate loop executor. A graph may hold any number of loops, side by side or nested, and a loop may sit inside an Inner Flow or hold one in its body. Node-level details are in [../nodes/loop.md](../nodes/loop.md).

```mermaid
flowchart LR
  A[nodes before the loop] --> L[loop node task]
  L -->|each item, in order| B[body node tasks]
  B -->|feedback into loop| L
  L -->|aggregated list on end| C[nodes after the loop]
```

### Bodies

`magic_agents/util/loop_topology.py` computes each loop's body: every node reachable from its `item` output, stopping at its own `loop` input. Edges into `loop` are feedback edges: they never trigger the loop node, and their values go to the loop's slot for the current item. A node belongs to the innermost loop whose body holds it; that loop starts its task once per item. Bodies that overlap without one holding the other fail the build with `LOOP_BODY_OVERLAP`. Nodes outside every body start when the run starts, as in a graph without loops: nodes upstream of a loop run before it, nodes downstream of its `end` run after it, and unrelated branches run alongside.

### One item

When its list arrives, the loop node fails with a typed error if the list is not one (`LOOP_INPUT_NOT_A_LIST`, `LOOP_INPUT_MISSING`), is longer than its `max_iterations` (`LOOP_MAX_ITERATIONS_EXCEEDED`), or a setting that arrived on its `max_iterations` / `delay` input is of the wrong kind (`LOOP_SETTING_INVALID`), before any item runs. Otherwise, for each item (after waiting `delay` seconds before every item but the first):

1. clear the previous item's values: every input that a body node receives from the loop item or from another body node is removed (inputs from nodes before the loop are kept), and each body node's state, outputs and cached result are reset
2. emit `loop_progress` and the `ITERATION_START` debug frame
3. emit `handle_item`, start one task per body node (independent branches of one item run concurrently) and wait for all of them; a nested loop runs all its own items inside this step
4. append what the feedback edge delivered to the aggregation array (`null` when nothing was fed back), then emit `ITERATION_END`

Within an iteration a node runs with whatever arrived **for this item** and is skipped when none of its in-iteration edges (from the loop item or from another body node) delivered a value, because the producers failed, were bypassed or stayed silent in this iteration. Pre-loop inputs (a Client, a fixed Text, tool definitions) are the same for every item, so on their own they never make a node run: an `llm` whose message producer failed is skipped, not called without a message. A node with at least one in-iteration value runs without the missing ones (for example a step fed by the item and by a failed step). Unlike a node outside a body, a node waiting on a body node that completed without emitting that handle does not wait for the graph `timeout`: that edge is bypassed when its producer completes.

- A skipped node reports `on_node_bypass` with reason `upstream_error` (metadata `phase: "iteration"`, `iteration`, `upstream_error_node`) when a producer failed in this item, and `not_ready` when its producers were silent or bypassed. A node in a nested body also gets `iterations` (one index per enclosing loop, outermost first). Bypasses outside every body carry `phase: "static"` or `phase: "post_loop"`.
- A node never runs with another item's value. The aggregated slot is `null` when the feedback node failed or was skipped; when the feedback node still ran with a partial input, the slot holds what it produced.
- A node that fails in any iteration keeps the run's status failed (`on_graph_error`); the other items still run.
- After the last item, each body node keeps the most severe state it reached in any item (`ERROR`, then `COMPLETED`, then `BYPASSED`), so the run summary and `result` sink count a failure in any item.

### Until mode

A loop with `data.until` repeats its body instead of walking a list: the first item is its `start` input, each later item is what the previous iteration fed back, and after each iteration its Jinja expression is evaluated on `value` (the fed-back value), `item` and `iteration`. The loop ends after the first iteration for which it holds. Each iteration runs the four steps above; `delay` is waited before every iteration after the first. The loop is always bounded: without `max_iterations` (in data or on its input) it is refused at build (`REQUIRED_INPUT`) or fails at run (`LOOP_UNBOUNDED`), and when the condition still does not hold after `max_iterations` iterations it fails with `LOOP_MAX_ITERATIONS_EXCEEDED`; an expression that raises fails it with `LOOP_UNTIL_FAILED`. Cancelling the run cancels the loop task, which ends a `delay` wait at once. See [../nodes/loop.md](../nodes/loop.md#until-mode).

### After the loop

The loop writes the aggregated array to `handle_end` and completes; nodes downstream of `end` receive it like any other output. A loop whose list is empty skips its body (reason `not_ready`, metadata `phase: "loop_no_iterations"`) and emits `[]`.

A node downstream of a running loop waits for it however long the loop runs: when its input wait reaches the graph `timeout` while a loop it depends on is still running, the wait continues until that loop ends and then starts over. The loop's length is bounded by its list or its `max_iterations`, not by the downstream node's wait.

### Coordination and durable recording

Loops are allowed in coordinated graphs, but a coordination participant inside a loop body fails the build with `unsupported_coordination_topology` (a participant is admitted once per run). With core storage every loop run keeps its own cursor (one per loop, one per enclosing iteration for a nested loop), so a graph may hold any number of loops, sequential, parallel or nested. Each recorded node invocation carries its phase (`loop:static`, `loop:iteration:<i>[/<j>…]`, `loop:post`), and a resumed run continues the loop from the first item not completed (an until loop from the iteration after the last completed one, with the item it had fed back).

## Timeout behavior

`AgentFlowModel.timeout` defaults to 60 seconds and is passed to the dispatcher/input trackers as the per-node input wait timeout.

If a node waits longer than that for required inputs, the executor emits a debug error and propagates downstream bypass/error handling.

## Streaming behavior

- nodes with `OUTPUT_HANDLE_CONTENT` can emit user-visible streaming events
- `llm` emits `content` chunks while streaming
- `send_message` emits a `content` event immediately
- `inner` forwards child streaming chunks in real time

## Debug behavior

Whatever `graph.debug` is set to, validation issues, the `GRAPH_START` frame and node error/timeout frames are yielded as `debug` events.

When `graph.debug` is enabled, node-level debug info is also emitted after execution. The end-of-run summary is not a yielded event: `DefaultObserver` sends a `GRAPH_END` `DebugEvent` carrying it to `debug_callback`, and the `DebugSSEHook` sink renders it as `debug_summary`.

The actual observer chain is more nuanced than "debug on/off":

- if global debug is disabled, execution gets a `NullObserver`
- if `graph.debug` is false, execution gets a `NullObserver`
- if `debug_config.enabled` resolves to false, execution gets a `NullObserver`
- otherwise `ObserverRegistry.create(...)` builds a `DefaultObserver`
- nodes with custom observers can be merged with the graph observer through `CompositeObserver`

See [DEBUG_SYSTEM.md](DEBUG_SYSTEM.md).
