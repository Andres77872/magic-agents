# `text`

## Purpose

Emit a static text payload into the graph.

## Runtime class

- `NodeText`
- model: `TextNodeModel`

## Version 2

Use the [public port names](../wiki/GRAPH_FORMAT_V2.md#ports) below in graph JSON. Names beginning with `handle` elsewhere on this page describe internal events.

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| in | `input` | ANY | one edge |
| out | `text` | TEXT |  |

## Default output

- `handle_text_output`

## Important behavior

- emits the value of `text`
- yields exactly one static output
- ignores runtime inputs; use `parser` if the output must depend on upstream data

## Example

```json
{
  "id": "welcome",
  "type": "text",
  "data": {"text": "Welcome!"}
}
```
