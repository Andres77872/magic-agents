# `end`

## Purpose

Terminal node used to finalize a path.

## Runtime class

- `NodeEND`
- model: `EndNodeModel`: `output` (a graph output's name) or `error` (true: an error end)

## Version 2

Graph JSON version 2 edges use these port names ([GRAPH_FORMAT_V2.md](../wiki/GRAPH_FORMAT_V2.md)). The `handle…` names elsewhere on this page are the internal names that version 1 graphs used; `build()` translates.

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| in | `input` | ANY | many edges; one value for a named end |
| out | `end` | TEXT |  |

`data: {"output": "<name>"}` names a graph output (listed by `graph_interface()`). A named end takes one value: several edges into it must come from exclusive routes (different routes of one conditional, or a node's outputs and its error output), else `CARDINALITY`. An unnamed end joins what arrives.

`data: {"error": true}` makes it an **error end** (not with `output`): the graph
fails with the failure its `input` (JSON) receives. Mode `error`:

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| in | `input` | JSON | many edges (alternate failure paths may converge); the failure |

The failure is an object, or its JSON text:

| Field | Required | Value |
| --- | --- | --- |
| `code` | yes | non-empty text, the failure's `error_code` |
| `message` | yes | non-empty text |
| `type` | no | a name (letters, digits, `_`), default `GraphError` |
| `retryable` | no | boolean, default `false` |
| `details` | no | any JSON |

No other field. Anything else is the end's own failure, `END_ERROR_INVALID`.
The run fails at the end with `error_code` = `code`. An `inner` node running the
graph fails with the same failure (on `error` with `on_error: "route"`:
`{code, message, type, retryable, details}`); as a tool, the model gets
`{"error": message, "type": type}` and the `TOOL_RESULT` event has `error_code`
([../wiki/CUSTOM_NODES.md](../wiki/CUSTOM_NODES.md#failing-with-its-own-error)).

## Default output

- `handle_end_output`

## Important behavior

- yields an empty `ChatCompletionModel`
- build automatically appends an edge from each `end` node to the internal `void` sink

## Example

```json
{
  "id": "finish",
  "type": "end"
}
```
