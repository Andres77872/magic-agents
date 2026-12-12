# `text`

## Purpose

Emit a static text payload into the graph.

## Runtime class

- `NodeText`
- model: `TextNodeModel`

## Version 2

Graph JSON version 2 edges use these port names ([GRAPH_FORMAT_V2.md](../wiki/GRAPH_FORMAT_V2.md)). The `handle…` names elsewhere on this page are the internal names that version 1 graphs used; `build()` translates.

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| in | `input` | ANY | one edge |
| out | `text` | TEXT |  |

Version 1 field aliases, rejected in version 2: `content` → `text`.

## Default output

- `handle_text_output`

## Important behavior

- resolves content from `text` or `content`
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
