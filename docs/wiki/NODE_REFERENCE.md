# Node reference

This wiki page is the conceptual node index used while reading the guide pages. Detailed per-node contracts, handles, and examples live in [../nodes/README.md](../nodes/README.md).

## Built-in node types

Current runtime node count: 24.

| Type | Purpose | Detail page |
| --- | --- | --- |
| `user_input` | Inject user text/files/images/extras; apply a configured `session_id` or reuse caller-supplied chat/thread IDs (it never generates IDs) | [../nodes/user_input.md](../nodes/user_input.md) |
| `text` | Emit static text | [../nodes/text.md](../nodes/text.md) |
| `constant` | Emit a typed primitive constant value | [../nodes/constant.md](../nodes/constant.md) |
| `unique_id` | Emit a new random UUID (version 4) each time it runs | [../nodes/unique_id.md](../nodes/unique_id.md) |
| `parser` | Render a Jinja2 template from inputs | [../nodes/parser.md](../nodes/parser.md) |
| `fetch` | HTTP request node, optionally a tool provider | [../nodes/fetch.md](../nodes/fetch.md) |
| `client` | Construct a MagicLLM client | [../nodes/client.md](../nodes/client.md) |
| `llm` | Generate text/JSON/tool calls | [../nodes/llm.md](../nodes/llm.md) |
| `skills` | Embed prompt definitions with metadata discovery and model-selected batch loading | [../nodes/skills.md](../nodes/skills.md) |
| `chat` | Build or reuse a chat transcript | [../nodes/chat.md](../nodes/chat.md) |
| `send_message` | Emit user-facing message/extras payloads | [../nodes/send_message.md](../nodes/send_message.md) |
| `loop` | Iterate over a list, or repeat until a condition holds (bounded, optional delay), and aggregate results | [../nodes/loop.md](../nodes/loop.md) |
| `conditional` | Route to one branch handle | [../nodes/conditional.md](../nodes/conditional.md) |
| `inner` | Run a subgraph: a custom node, as a node or an llm tool | [../nodes/inner.md](../nodes/inner.md) |
| `end` | Terminal completion node | [../nodes/end.md](../nodes/end.md) |
| `void` | Internal sink node | [../nodes/void.md](../nodes/void.md) |
| `python_exec` | Run `data.code` as a graph node, or expose a Python tool (model-written code without `code`; fixed `code` with `tool_mode: true`) | [../nodes/python_exec.md](../nodes/python_exec.md) |
| `mcp` | Discover MCP tools and expose an `MCPToolBundle` | [../nodes/mcp.md](../nodes/mcp.md) |
| `node_tool` | Provide a raw schema-only OpenAI function tool for client-side execution | [../nodes/tool.md](../nodes/tool.md) |
| `memory` | Background-extract memories, store embeddings, and inject relevant context via vector similarity | [../nodes/memory.md](../nodes/memory.md) |
| `hook` | Execute a Python hook template with `HookContext` input/output handles | [../nodes/hook.md](../nodes/hook.md) |
| `codex` | Prepend trigger-matched context to user-message-compatible content | [../nodes/codex.md](../nodes/codex.md) |
| `interrupt` | Stop the run until a person answers (approval, value, choice); a continuation goes on from it | [../nodes/interrupt.md](../nodes/interrupt.md) |
| `store` | Get, put, delete or list keys in a key-value store scoped to the run's conversation (the host gives the backend) | [../nodes/store.md](../nodes/store.md) |

## Cross-cutting reads

- [GRAPH_FORMAT.md](GRAPH_FORMAT.md)
- [HANDLES_AND_ROUTING.md](HANDLES_AND_ROUTING.md)
- [EXECUTION_MODEL.md](EXECUTION_MODEL.md)
