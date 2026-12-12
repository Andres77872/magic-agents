# Node policy: timeout, retry and failure handling

Every node type that runs an operation of its own takes one optional field in its `data`, with the same shape everywhere:

```json
"policy": {
  "timeout": 30,
  "retry": {"max_attempts": 3, "backoff_s": 1, "backoff_multiplier": 2, "max_backoff_s": 20,
            "on": ["rate_limit", "timeout", "unavailable"], "statuses": [429, 503]},
  "on_error": "fail"
}
```

Every key is optional. The model is `NodePolicy` (`magic_agents/models/factory/Nodes/NodePolicy.py`), a field of `BaseNodeModel` (and of the conditional's config). The catalog lists its JSON Schema under `policy` and marks each node type with `takes_policy`.

The policy is the declarative form of what an `onError` lifecycle Hook does in Python. It runs in the same layer (`magic_agents/hooks/invocation_control.py`): a retried or replaced failure is the same typed outcome (`code`, `message`, `retryable`, `details`) a Hook sees, and the node's invocation record (the `HOOK_RESULT` debug frame) shows it.

## `timeout`

Seconds one attempt of the node may run. Past it the attempt fails with `NODE_TIMEOUT` (`retryable: true`, `details.timeout_s`). The node's own work is cancelled where it waits.

It applies to the node's operation, not to the wait for its inputs: that stays the graph `timeout`. When the node is controlled (below), each attempt gets the whole policy timeout instead of sharing the graph timeout as its invocation budget.

## `retry`

Runs the node's operation again after a failure whose class `on` lists, until `max_attempts` (2 or more, the first attempt included) have run.

| Class | Failures (typed `retryable: true` by their source) |
| --- | --- |
| `rate_limit` | HTTP 429 from a `fetch` (`HTTP_ERROR`, `details.http_status` 429); `PROVIDER_RATE_LIMITED` |
| `timeout` | `NODE_TIMEOUT`; HTTP 408 and 504; `PROVIDER_TIMEOUT` |
| `unavailable` | Other HTTP 5xx; `NETWORK_ERROR`; `PROVIDER_UNAVAILABLE` |

Nothing else is retried: not a failure without a typed outcome (`NODE_EXCEPTION`), not a 4xx other than 408 and 429, not a failed sub-flow (`INNER_FLOW_FAILED`), not a Hook failure. `on` defaults to all three classes.

`statuses` (optional, HTTP statuses 100-599) narrows the HTTP failures: with it, an HTTP failure (`HTTP_ERROR`) is retried only when its status is listed (and retryable at its source: 408, 429, 5xx); network errors, timeouts and provider failures are still retried by their class in `on`. `on` may then be empty (`[]`: nothing but the listed statuses), as for a request that must not be sent again after a network error: `{"max_attempts": 3, "statuses": [429, 503], "on": []}`. A retry with neither (`on: []` and no `statuses`) is `INVALID_DATA`.

Before retry *n* the node waits `backoff_s × backoff_multiplier^(n−1)` seconds, at most `max_backoff_s` when it is set.

A retry repeats the whole operation. `rate_limit` and `unavailable` failures say the request was not served. A `timeout` may come after part of the work happened (a request that was sent, tools an llm called), so list `timeout` only for nodes whose operation can run twice.

An llm's provider failure (a magic-llm `ChatException` or `HttpError`) is typed from magic-llm's `ProviderFailure` (`exc.failure`): `code` is its classification (`PROVIDER_RATE_LIMITED`, `PROVIDER_TIMEOUT`, `PROVIDER_UNAVAILABLE`, `PROVIDER_CONTEXT_EXCEEDED`...), `retryable` is whether its `retry_class` is set, and `details` hold `exception_type`, `retry_class` and, when known, `status_code`, `error_type` and `retry_after`. The retry class is that `retry_class`, never read from the status here; a 4xx other than 408 and 429 has none. The provider's `retry_after` is reported, not waited for: the wait is the policy's. The message is magic-llm's safe text, never the provider's body. Before the node sees the failure, the provider client has already made its own attempts (magic-llm `retries`, 3 by default, 1 s apart, before any text streams); the policy then repeats the whole node. Without a policy, the run's failure event carries the same `error_code`.

A retry policy is refused before any node runs in a coordinated run (`CoordinationError` `unsupported_coordination_capability`): it repeats work only through its own attempt control.

With durable recording each attempt is recorded: `attempt_start` (its number) before it and `attempt_failed` (its typed outcome and when the next attempt may start) after a failure that will be retried; the node's record keeps `retry: {attempt, failed, state, retry_at_ms}`. A continuation of the record:

- goes on from the attempt that was running, under the same number (it is run again from its start, or from its llm checkpoint when it has one), so no attempt is counted twice and `max_attempts` stays the bound;
- waits out the rest of the backoff when the run stopped between two attempts, then runs the next one. No operation is in flight then, so a node waiting for its retry can be continued whatever its type (a `fetch` too, which cannot be continued while its request is in flight);
- runs a retried subgraph's attempt in its own recorded scope: the continuation re-enters the running attempt's subgraph, never a failed attempt's.

The invocation record's `attempts` (the `HOOK_RESULT` frame) lists the failed attempts of before the interruption too.

## `on_error`

What a failure does once the retries are spent and the node's `onError` Hooks have had their turn (a Hook that recovers the failure wins):

| Value | Effect |
| --- | --- |
| `"fail"` (default) | The node fails and so does the run, as without a policy. |
| `"skip"` | The node ends bypassed. Its consumers are released like a bypassed node's: a consumer with no other input is skipped (`not_ready`), one with other inputs runs with them. The run goes on and can complete. `on_node_error` still fires for the failure, and a debug frame reports it with `on_error: "skip"`. |
| `"route"` | The node gets an output port `error` (JSON). A failure goes out of `error` as the typed error `{code, message, retryable, details}` (plus `type` when a subgraph declared the failure with an error end, [CUSTOM_NODES.md](CUSTOM_NODES.md#failing-with-its-own-error)), and the consumers of its other outputs are released. On success the consumers of `error` are released instead. The run goes on. |
| `{"fallback": {"<output port>": value}}` | The node delivers these values on the named outputs as if it had produced them. Each name must be an output of the node, not a stream (`POLICY_FALLBACK_PORT`). |

A recovered or routed failure stays in the invocation record: `original_outcome` keeps the error, `recovered` is true for a fallback, and `policy` says which action ran.

## Which nodes take a policy

A node that runs an operation of its own and that a lifecycle Hook may target. Graph validation refuses it (`POLICY_UNSUPPORTED`) on:

- `loop` (it runs other nodes: give the policy to them), `client` (it provides a resource), `hook` and `skills`;
- a config that provides a tool (`fetch` or `inner` with `tool_mode`, `python_exec` without code, `mcp`, `node_tool`): its work runs when an llm calls the tool, and a failure goes back to the model as the tool's result.

`void` has no config and takes no data at all.

## Output and streaming

A node whose policy has `retry` or an `on_error` other than `fail` is controlled, like a node with lifecycle Hooks: its outputs, streamed text included, are delivered once its outcome is final, so a failed attempt never reaches a consumer or the user. A node whose policy only sets `timeout` keeps streaming as it runs.

The policy applies when the node runs as a step of the graph; a Hook's child call to the node does not use it.

## In the standard library

The queue nodes of the library are built on these fields
([CUSTOM_NODES.md](CUSTOM_NODES.md#the-standard-library)). In
`image_generate_hosted` and `image_edit_hosted`: the job submission is
`{"timeout": 30, "on_error": "route", "retry": {"max_attempts": 3,
"backoff_s": 1, "backoff_multiplier": 2, "max_backoff_s": 4, "statuses": [429,
503], "on": []}}` (sent again only when the queue refused it, never after a
network error or a timeout: the paid job may already run); a status poll and
the result fetch also retry 500, 502 and 504 and `["timeout",
"unavailable"]` (reading a job twice changes nothing); the download, the
upload and the cancellation have a timeout and `on_error: "route"` and no
retry. Every routed `error` goes to a parser that turns it into the node's own
typed failure (an `IMAGEGEN_*` code on an error end).
