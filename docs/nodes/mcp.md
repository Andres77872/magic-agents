# `mcp`

## Purpose

Connect to an MCP server, discover tools, and expose them to downstream `llm` nodes as an `MCPToolBundle`.

## Runtime class

- `NodeMcp`
- model: `McpNodeModel`

## Version 2

Graph JSON version 2 edges use these port names ([GRAPH_FORMAT_V2.md](../wiki/GRAPH_FORMAT_V2.md)). The `handle…` names elsewhere on this page are the internal names that version 1 graphs used; `build()` translates.

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| out | `tool` | TOOL |  |

Connect `tool` to an llm's `tools` input.

## Default output

- `handle-tool-definition`

## Supported transports

- `stdio`
- `http` (streamable HTTP)

## Current runtime contract

- one server per node: `servers` is a list of exactly one server (the
  catalog schema says `maxItems: 1`). More fail `validate_spec` and `build()`
  with `MCP_SERVER_COUNT` ("Node 'tools' (mcp) lists 2 servers; an mcp node
  connects to exactly one server: use one mcp node per server."); an empty
  list is `INVALID_DATA`. A graph that needs several servers uses one mcp
  node per server. A version 1 graph with several still builds (the error is
  listed in its deprecation diagnostic) and the node fails when it runs
  (`ValueError`, "MCP node requires exactly 1 server in v1"), as before
- session lifecycle is per run
- cleanup happens in `finally`

## Server config fields

- `transport`
- `command`, `args`, `env`, `cwd` for `stdio`
- `url`, `headers` for `http`
- `init_timeout`, `tool_timeout`, `discovery_timeout`
- `prefix`
- `tool_allowlist`
- `tool_denylist`

## Important behavior

1. connect and initialize session
2. discover tools
3. filter and prefix names
4. build `MCPToolBundle`
5. yield bundle to an `llm` node
6. cleanup the session

## Tool results

What the model reads for a tool call, whole (the llm's tool output limit then
applies: an over-limit result is an error result, never a cut):

- `structuredContent` present: its JSON, when `content` holds nothing but its
  serialized copy (the JSON of the value, or of the `result` value a server
  SDK wraps a non-object return in). Any other content item (an image, a
  resource, a text that says something else) is kept:
  `{"structuredContent": ..., "content": [those items]}`.
- otherwise the `content` items, one per line: text as is; an image, audio or
  resource item as its JSON.
- `isError: true` results are returned the same way, for the model to read.

## Failure model

Emits a debug error and then re-raises for:

- configuration errors
- protocol errors
- transport errors
- unexpected runtime failures

Because the error is re-raised, the node fails: its downstream edges are
bypassed and `on_node_error` fires. Server identifiers in these errors and in
debug state are shown as `stdio:<command>` or `http:<scheme://host[:port]/path>`;
URL user info, query and fragment (where `{{env.*}}` tokens usually live) are
dropped.

## Example

```json
{
  "id": "filesystem-tools",
  "type": "mcp",
  "data": {
    "servers": [
      {
        "transport": "stdio",
        "command": "uvx",
        "args": ["mcp-server-filesystem", "/tmp"],
        "prefix": "fs"
      }
    ]
  }
}
```
