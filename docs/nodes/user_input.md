# `user_input`

## Purpose

Entry node that injects the initial user message and optional files, images, and extras.

## Runtime class

- `NodeUserInput`
- model: `UserInputNodeModel`

## Version 2

Graph JSON version 2 edges use these port names ([GRAPH_FORMAT_V2.md](../wiki/GRAPH_FORMAT_V2.md)). The `handle…` names elsewhere on this page are the internal names that version 1 graphs used; `build()` translates.

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| out | `message` | TEXT |  |
| out | `files` | FILE |  |
| out | `images` | IMAGE |  |
| out | `extras` | JSON |  |
| out | `history` | MESSAGES | the conversation before this turn: `build(..., history_messages=...)` in the top graph, the inner node's `history` input in a subgraph; `[]` when none. Wire it to an llm's `chat` input. |

Mode `named` (input: a named graph input. It emits the value passed as build(..., inputs={name: value}), or its default, typed by port) replaces the outputs:

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| out | `value` | ANY (or `data.port`) |  |

Version 1 field aliases, rejected in version 2: `content` → `text`, `message` → `text`.

A `user_input` node without `data.input` is the chat input: `build(spec, message=..., images=..., files=..., extras=...)` feeds its ports. With `data: {"input": "<name>", "port": "<TYPE>", "required": true, "default": ...}` it is a **named input** (mode `named`): it emits the value the caller passes as `build(spec, inputs={"<name>": value})` on its `value` port, typed as `port` declares. A TOOL input takes a list of function tool definitions for an llm's `tools`. `required` defaults to true unless `default` is set (`"required": false` without a default emits null). `description` (optional) says what the input is for; when the graph is a custom node used as an llm tool it is the parameter's description. In a graph used as a custom node (an `inner` node's subgraph) every named input is a port of the `inner` node: the parent connects it (a `TOOL` input takes any number of tools, a `MODEL` input a client) or it keeps its default; see [inner.md](inner.md). `{{env.NAME}}` in a `default` is an env reference, resolved only in a fetch request field it reaches unchanged; a passed value is data ([GRAPH_FORMAT_V2.md](../wiki/GRAPH_FORMAT_V2.md), named inputs). `images`, `template`, `value` and `history_messages` are not version 2 fields.

## Default outputs

- `handle_user_message`
- `handle_user_files`
- `handle_user_images`
- `handle_client_extras`
- `handle_user_history`

## Important behavior

- uses configured `session_id` when present and reuses backend-provided `chat_log.id_chat`
- when `session_required` is true and no session exists, leaves creation to the backend instead of generating a frontend/runtime UUID
- mirrors configured `session_id` into `chat_log.id_thread` when no thread ID is already present
- resolves text from `text`, `content`, or `message`
- normalizes legacy scalar `files` and `images` values to one-item lists
- always yields `handle_client_extras`, `{}` when no extras were supplied
- always yields `handle_user_history` (a copy per run), `[]` when there is no conversation

## Common fields

- `template`
- `text` / `content` / `message`
- `files`
- `images`
- `extras`
- `session_id`
- `session_required`
- `handles`

## Example

```json
{
  "id": "user-input",
  "type": "user_input",
  "data": {
    "text": "Hello"
  }
}
```
