# `send_message`

## Purpose

Emit a user-facing `ChatCompletionModel` payload, optionally with extras.

## Runtime class

- `NodeSendMessage`
- model: `SendMessageNodeModel`

## Version 2

Use the [public port names](../wiki/GRAPH_FORMAT_V2.md#ports) below in graph JSON. Names beginning with `handle` elsewhere on this page describe internal events.

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| in | `extra` | JSON | one edge |
| out | `message` | TEXT |  |
| out | `stream` | TEXT | streams to the run |

## Default input

- `handle_send_extra`

## Outputs

- `content` — immediate user-facing stream event (system streaming)
- `handle_message_output` — canonical routed output for downstream nodes

## Important behavior

- emits twice: first on `content` for immediate user stream, then on `handle_message_output` for graph routing
- `handle_send_extra` accepts JSON string or dict; parsed automatically in process()
- uses `message` as the user-facing text
- is one of the few nodes that intentionally emits on the system streaming event type `content`

## Example

```json
{
  "id": "send",
  "type": "send_message",
  "data": {"message": "Finished"}
}
```
