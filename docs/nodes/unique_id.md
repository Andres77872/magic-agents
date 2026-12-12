# `unique_id`

## Purpose

Emit a new random UUID (version 4) each time the node runs, in its 36-character
text form (`"0f8fad5b-d9cb-4d4d-a7a9-1c37c5e2f4d1"`). Use it where a protocol
needs a fresh identifier, for example the `messageId` of an A2A message
(`library/nodes/a2a_call.json`).

## Runtime class

- `NodeUniqueId`
- model: `UniqueIdNodeModel` (no fields)

## Version 2

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| in | `input` | ANY | one edge; optional trigger, its value is not used |
| out | `id` | TEXT |  |

## Default output

- `handle_unique_id_output`

## Important behavior

- every run of the node is a new id (Python `uuid.uuid4()`): two nodes in one
  graph, two runs of a graph and two calls of a custom node used as a tool
  each get their own
- the id is not derived from anything in the graph

## Example

```json
{"id": "message_id", "type": "unique_id"}
```
