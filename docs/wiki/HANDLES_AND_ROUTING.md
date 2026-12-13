# Handles and routing

Use [public port names](GRAPH_FORMAT_V2.md#ports) for `sourceHandle`
and `targetHandle` in graph JSON. The names below that start with
`handle` describe internal event routing after lowering.

## The protocol

Every routed output is created with:

```python
yield self.yield_static(content, content_type="some_handle")
```

That becomes an event whose `type` is the source handle.

An edge then maps:

- `sourceHandle` — which output to read from the source node
- `targetHandle` — the input key to store on the target node

## Routing flow

```mermaid
flowchart LR
  A[Node emits content_type] --> B[executor stores output by handle]
  B --> C[matching edge.sourceHandle]
  C --> D[target node input at edge.targetHandle]
```

## Important defaults

| Node type | Default output handles |
| --- | --- |
| `user_input` | `handle_user_message`, `handle_user_files`, `handle_user_images`, `handle_client_extras` |
| `text` | `handle_text_output` |
| `constant` | `handle_constant_output` |
| `parser` | `handle_parser_output` |
| `fetch` | `handle_fetch_output` (tool mode emits `FetchToolCallable` on this output unless overridden) |
| `client` | `handle-client-provider` |
| `llm` | `handle_streaming_content`, `handle_generated_content`, `handle-tool-calls` |
| `chat` | `handle_chat_output` |
| `send_message` | `content`, `handle_message_output` |
| `loop` | `handle_item`, `handle_end` |
| `conditional` | dynamic output handle chosen by the condition |
| `inner` | `handle_content_stream`, `handle_execution_content`, `handle_execution_extras` (tool mode: `handle-tool-definition`) |
| `end` | `handle_end_output` |
| `void` | no user-facing outputs |
| `python_exec` | tool mode: `handle-tool-definition`; node mode: `handle-python_exec-result` |
| `mcp` | `handle-tool-definition` |
| `node_tool` | `handle-tool-definition` |
| `skills` | `handle-skills` |
| `hook` | `handle-user-output`, `handle-debug-output`, `handle-feedback-output` |
| `codex` | `handle_user_message` |
| `memory` | `handle_memory_output` |

## Edges in graph JSON

Every edge names its source node, output port, target node and input port.
The [registry](NODE_REGISTRY.md) determines which ports exist in the
node's current mode. Public port names are fixed. Parser variables,
conditional branches and named graph inputs are examples of names an
author chooses within a port family.

```json
{"id": "lookup", "source": "search", "sourceHandle": "tool", "target": "agent", "targetHandle": "tools"}
```

Connect each tool to `tools` on the LLM. The runtime assigns a numbered
internal tool slot to each edge in order. A Fetch used as a step emits
`response`. Set `tool_mode` to `true` for its `tool` output. A Python
node in code mode emits `result`.

## Fan-in and completion

A `many` input collects its incoming edges. A `one` input may have
different sources on mutually exclusive branches. The dispatcher tracks
readiness by edge ID, so separate edges remain distinct even when they
deliver to the same input. Missing ports and incompatible connections
fail [validation](VALIDATION.md).

`build()` adds an internal sink and a uniquely identified edge from each
End node to that sink. Always specify an input on authored edges.

## Edge-level hooks

Edges can carry optional `hooks` config through `EdgeNodeModel.hooks`.

When enabled and bound to a valid `hook` node, the dispatcher invokes that hook as the edge is traversed.

## Conditional signals are not normal handles

Reserved system signals:

- `__bypass_all__`
- `__default__`
- `__error__`
- `__timeout__`

Those are executor/control signals, not user-defined branch handles.

## Practical advice

Use the catalog to select a port in the node’s current mode. Keep a
stable edge ID when a Hook selects the edge or its trace needs to survive
edits. See [Graph examples](GRAPH_FORMAT.md).
