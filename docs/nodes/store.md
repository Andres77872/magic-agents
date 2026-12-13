# `store`

## Purpose

A key-value store that outlives the run. A value saved under a key in one run
of a conversation is read by every later run of that conversation and by every
tool call of the run (custom nodes used as tools included); another
conversation never sees it. Use it for what a tool must keep between calls: a
page a scrape tool saved and a read tool reads by offset later, a cursor, a
cache.

One node is one operation: `get` (default), `put`, `delete`, `list` or
`entries`.

## Runtime class

- `NodeStore`
- model: `StoreNodeModel`: `operation` (`get` | `put` | `delete` | `list` |
  `entries`, default `get`), `ttl` (seconds, greater than 0, `put` only; none: no expiry)

## Backend and scope

The host gives the backend: `build(graph, ..., store=backend)`, the same backend
for the graph's subgraphs and tool graphs. A backend implements
`magic_agents.kv_store.KeyValueStore`:

```python
async def get(scope, key) -> str | None          # the JSON text, None when absent or expired
async def put(scope, key, value, ttl) -> None    # value is JSON text; ttl seconds or None
async def delete(scope, key) -> bool             # whether there was a value
async def keys(scope, prefix) -> list[str]       # live keys starting with prefix
```

and may declare `max_value_bytes` (its own capacity). `MemoryKeyValueStore`
(in process, with an injectable clock) is shipped for tests and local use.

The scope is the run's conversation id, `run_agent(id_chat=...)` (a child graph
run by an `inner` node or tool has its parent's). The graph never names it.

## Version 2

| Operation | Direction | Port | Type | Notes |
| --- | --- | --- | --- | --- |
| `get` | in | `key` | TEXT | required, one edge |
| `get` | out | `value` | ANY | the saved value, when there is one |
| `get` | out | `missing` | TEXT | the key, when nothing is saved under it; `value` is not delivered then |
| `put` | in | `key` | TEXT | required, one edge |
| `put` | in | `value` | ANY | required, one edge; must be JSON |
| `put` | out | `key` | TEXT | the key, once the value is saved (wire it on to order a read after the write) |
| `delete` | in | `key` | TEXT | required, one edge |
| `delete` | out | `deleted` | JSON | `true` when there was a value to remove |
| `list` | in | `prefix` | TEXT | optional, one edge; none: every key |
| `list` | out | `keys` | JSON | the live keys, sorted |
| `entries` | in | `prefix` | TEXT | optional, one edge; none: every key |
| `entries` | out | `entries` | JSON | `{key: value}` of every live key starting with the prefix, keys sorted (a key that expires between the listing and the read is left out) |

## Failures

Typed (`error_code`; `policy.on_error: "route"` gives them on `error`):

| Code | When |
| --- | --- |
| `STORE_KEY_INVALID` | the key is not non-empty text (or the prefix is not text) |
| `STORE_VALUE_MISSING` | `put` ran without a value |
| `STORE_VALUE_NOT_JSON` | the value cannot be written as JSON |
| `STORE_VALUE_TOO_LARGE` | the value's JSON is larger than the backend's `max_value_bytes`; `details` has `bytes` and `max_value_bytes`. Nothing is saved: a value is never cut |
| `STORE_NO_CONVERSATION` | the run has no conversation id |
| `STORE_UNBOUND` | no backend at run time (build() normally refuses such a graph first, see below) |

`build()` refuses a graph with a store node (its own or a subgraph's) and no
backend with `GraphValidationError` code `STORE_UNBOUND`.

## Important behavior

- a missing key is the `missing` output, not a failure: the run goes on
  through that route and the consumers of `value` are skipped
- `ttl` is checked by the backend; an expired value is missing
- values are stored as JSON text: what `get` returns is the JSON value `put`
  received (objects, arrays, text, numbers, booleans)
- durable recording: a store node interrupted mid-operation runs again on
  continuation (a `put` writes the same value again; a `get` reads again)

## Example

Save a page, then read it back (the read waits for the write through `key`):

```json
{"schema_version": 2,
 "nodes": [
  {"id": "page", "type": "user_input"},
  {"id": "name", "type": "text", "data": {"text": "page"}},
  {"id": "save", "type": "store", "data": {"operation": "put", "ttl": 86400}},
  {"id": "load", "type": "store"}
 ],
 "edges": [
  {"id": "page-key", "source": "name", "sourceHandle": "text", "target": "save", "targetHandle": "key"},
  {"id": "page-value", "source": "page", "sourceHandle": "message", "target": "save", "targetHandle": "value"},
  {"id": "then", "source": "save", "sourceHandle": "key", "target": "load", "targetHandle": "key"}
 ]}
```
