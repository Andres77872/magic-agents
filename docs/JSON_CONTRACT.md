# Graph JSON contract

A graph is a JSON object with `"schema_version": 2` and top-level `nodes`
and `edges` arrays. The same format applies to every child graph. Store
editor state in `ui`, including canvas positions and annotations. The version
of an agent revision, the authoring envelope and a skills bundle each have
their own meaning and never select the graph format.

[Run a complete example](wiki/GRAPH_FORMAT.md) or see
[the full contract](wiki/GRAPH_FORMAT_V2.md) for port types, fan-in,
conditional routes, model bindings, named inputs, hooks and visibility.

## Validate before running

```python
from magic_agents.spec import GraphValidationError, graph_interface, validate_spec
from magic_agents.agt_flow import build

errors = validate_spec(spec)
if errors:
    raise GraphValidationError(errors)
interface = graph_interface(spec)
graph = build(spec, message="Hello")
```

Pass `graphs=resolver` to discover and check saved references. Pass
`inputs=values` and `clients=bindings` to validate run-specific values.
`build()` validates before constructing clients. A graph with a missing,
mistyped or unsupported version fails with `SCHEMA_VERSION`. A missing
connection to a required port fails with `REQUIRED_INPUT`. Each error names
the path of the affected child flow. See [validation](wiki/VALIDATION.md).

## Node fields

Each node has an `id`, a `type`, optional `data` and optional `ui`. The
table lists the allowed keys in `data` for each built-in node. Some settings
depend on mode. The [registry](wiki/NODE_REGISTRY.md) supplies their JSON
Schema, including defaults and constraints. Use `python -m magic_agents.registry`
to inspect the installed catalog. The `policy` field controls node execution
and error handling where available.

| Type | Fields in `data` |
| --- | --- |
| [`chat`](nodes/chat.md) | `custom_messages`, `file_cache_redis`, `file_cache_ttl_seconds`, `history_messages`, `max_input_tokens`, `max_messages`, `messages_append_mode`, `model`, `policy`, `session_id`, `session_required`, `truncation_strategy` |
| [`client`](nodes/client.md) | `api_info`, `endpoint`, `engine`, `extra_data`, `model`, `policy`, `ref` |
| [`codex`](nodes/codex.md) | `codex_entries`, `policy` |
| [`conditional`](nodes/conditional.md) | `condition`, `default_handle`, `evaluation_error_policy`, `evaluation_mode`, `evaluation_timeout`, `jev`, `merge_strategy`, `output_handles`, `policy`, `questions` |
| [`constant`](nodes/constant.md) | `policy`, `value`, `value_type` |
| [`end`](nodes/end.md) | `error`, `output`, `policy` |
| [`fetch`](nodes/fetch.md) | `approval`, `binary`, `data`, `files`, `headers`, `json_data`, `method`, `params`, `policy`, `tool_description`, `tool_mode`, `tool_name`, `tool_parameters`, `url` |
| [`hook`](nodes/hook.md) | `failure_policy`, `function_template`, `hook_mode`, `lifecycle_event`, `messaging_by_target`, `messaging_engine`, `policy`, `target_node_ids`, `timeout_override` |
| [`inner`](nodes/inner.md) | `approval`, `flow`, `forward_streams`, `policy`, `ref`, `revision`, `tool_description`, `tool_mode`, `tool_name`, `tool_parameters`, `tool_timeout` |
| [`interrupt`](nodes/interrupt.md) | `choices`, `kind`, `message`, `policy`, `schema` |
| [`llm`](nodes/llm.md) | `agent_config`, `extra_data`, `history_messages`, `iterate`, `json_output`, `max_input_tokens`, `max_messages`, `max_tokens`, `messaging`, `policy`, `reasoning_budget_tokens`, `reasoning_effort`, `stream`, `structured_output`, `temperature`, `tool_manifest`, `top_p`, `truncation_strategy` |
| [`loop`](nodes/loop.md) | `delay`, `max_iterations`, `policy`, `until` |
| [`mcp`](nodes/mcp.md) | `policy`, `servers` |
| [`memory`](nodes/memory.md) | `context_messages_count`, `instructions`, `memory_entries`, `policy`, `top_k` |
| [`node_tool`](nodes/tool.md) | `policy`, `tool` |
| [`parser`](nodes/parser.md) | `parse_json`, `policy`, `port`, `text` |
| [`python_exec`](nodes/python_exec.md) | `approval`, `code`, `max_output_chars`, `output_limit`, `policy`, `safety_mode`, `timeout`, `tool_description`, `tool_mode`, `tool_name`, `tool_parameters` |
| [`send_message`](nodes/send_message.md) | `message`, `policy` |
| [`skills`](nodes/skills.md) | `policy`, `schema_version`, `skills` |
| [`store`](nodes/store.md) | `operation`, `policy`, `ttl` |
| [`text`](nodes/text.md) | `policy`, `text` |
| [`unique_id`](nodes/unique_id.md) | `policy` |
| [`user_input`](nodes/user_input.md) | `default`, `description`, `extras`, `files`, `input`, `policy`, `port`, `required`, `session_id`, `session_required`, `text` |
| [`void`](nodes/void.md) | None |

## Edges

An edge names `source`, `sourceHandle`, `target` and `targetHandle`. Use
the node's [public port names](wiki/GRAPH_FORMAT_V2.md#ports). Supply a
unique, stable `id` when a hook or trace needs to identify the connection.
The runtime assigns IDs to unnamed edges. `hooks` configures edge observers
and `ui` stores editor state.

```json
{"id": "question", "source": "input", "sourceHandle": "message", "target": "model", "targetHandle": "message"}
```

- Connect a Client's `client` to an LLM's `client`. To include history,
  connect a Chat's `chat` or User Input's `history` to the LLM's `chat`.
- Connect each tool's `tool` output to `tools` on the LLM. The runtime
  numbers internal slots in edge order.
- Use `data.flow` for an embedded Inner Flow or `data.ref` for a saved
  graph. Forward streams with `forward_streams` when needed.
- Store notes and sections in `ui.nodes`. Keep editor-only connections in
  `ui.edges`. Only executable nodes and their connections go in the graph arrays.

See [handles and routing](wiki/HANDLES_AND_ROUTING.md) and the
[node reference](nodes/README.md).
