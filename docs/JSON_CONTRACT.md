# Graph JSON Contract

> **Graph JSON version 2 is the authored format.** Its top level, node and edge
> shape, port names, validation rules, named inputs and outputs, model roles
> and the version 1 migration are in [wiki/GRAPH_FORMAT_V2.md](wiki/GRAPH_FORMAT_V2.md).
>
> Sections marked *(version 1)* below describe graphs without `schema_version`.
> `build()` still accepts them by converting them with `migrate_v1_to_v2` and
> adds a `GRAPH_FORMAT_V1_DEPRECATED` diagnostic. The per-node field tables
> under [Node Field Contracts](#node-field-contracts) still describe `data` in
> version 2, except that version 2 rejects the aliases they list (one name per
> field), `handles`, `position` and the fields marked as having no effect.

## Purpose

This document defines the authoritative JSON contract for agent flow graphs in `magic-agents`. The backend validates all graphs against this contract before execution. Frontend (`magic-ui`) must serialize graphs matching this structure.

**Policy**: Clean-break validation. A version 2 graph with any structural error fails at build with every error listed. Version 1 graphs pass through one migration bridge (see the note above).

---

## Graph-Level Structure *(version 1)*

A valid graph JSON contains:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `nodes` | `array[NodeJSON]` | **Required** | Array of node definitions |
| `edges` | `array[EdgeJSON]` | **Required** | Array of edge definitions |

The graph may also be wrapped as `{"content": {"nodes": [...], "edges": [...]}}`; `build()` unwraps it.

Optional fields:
- `type`: `string` (optional label, default `"chat"`)
- `debug`: `boolean` (optional, runtime debug mode)
- `debug_config`: `object` (optional, debug configuration)
- `timeout`: `number` (optional, graph-level timeout in seconds, default `60.0`)
- `contract_config`: no longer read. The migration drops it; version 2 rejects it (validation is strict and blocking)
- `coordination`: `object` (optional `CoordinationPolicy`; validated at build by `require_valid_coordination()`)
- `persistence_enabled`: `boolean | null` (optional; overrides `RuntimeConfig.persistence_enabled` for this graph, `null` defers)
- `hooks`: not settable from JSON. `build()` logs a warning and removes a `hooks` key; pass `FlowHooks` through `run_agent(..., hooks=RuntimeConfig(...))` or use `hook` nodes (see [hooks/README.md](hooks/README.md))

### Example

```json
{
  "nodes": [
    { "id": "input", "type": "user_input", "data": {} },
    { "id": "output", "type": "end", "data": {} }
  ],
  "edges": [
    { "source": "input", "target": "output", "sourceHandle": "handle_user_message", "targetHandle": "handle_flow_input" }
  ]
}
```

---

## Node JSON Structure *(version 1)*

Each node in `nodes` array must contain an `id` and `type`; `data` and `position` are optional:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | `string` | **Required** | Unique non-empty identifier |
| `type` | `string` | **Required** | Canonical type key (21 types) |
| `data` | `object` | Optional | Node-specific configuration. Omitted `data` is treated as `{}` by `build()`. |
| `position` | `object` | Optional | Canvas position `{x, y}` (default `{x:0, y:0}`) |

### Validation Rules

1. **`id` should be unique** — the migrated graph reports `DUPLICATE_NODE_ID`; a version 1 graph still builds with it (the later node replaces the earlier one) and the deprecation diagnostic lists it
2. **`id` must be a non-empty string**
3. **`type` must be canonical** — an unknown type raises `GraphValidationError` (`UNKNOWN_NODE_TYPE`)
4. **`data` fields must match the node model** — an unknown field raises `GraphValidationError` (`UNKNOWN_DATA_FIELD`)
5. **Editor fields move to `ui`** — the migration moves `position`, `measured`, `selected`, `dragging`, `customName`, parser `inputs` and the other editor fields out of the node and its `data`

---

## Canonical Node Types (24 Types)

| Type Key | Node Class | Model Class | Description |
|----------|------------|-------------|-------------|
| `user_input` | `NodeUserInput` | `UserInputNodeModel` | User message/file/image input |
| `end` | `NodeEND` | `None` | Terminal output node |
| `parser` | `NodeParser` | `ParserNodeModel` | Jinja2 template renderer |
| `client` | `NodeClientLLM` | `ClientNodeModel` | LLM client configuration |
| `llm` | `NodeLLM` | `LlmNodeModel` | LLM generation node |
| `fetch` | `NodeFetch` | `FetchNodeModel` | HTTP request node |
| `send_message` | `NodeSendMessage` | `SendMessageNodeModel` | User-facing message output |
| `chat` | `NodeChat` | `ChatNodeModel` | Chat memory node |
| `text` | `NodeText` | `TextNodeModel` | Static text node |
| `constant` | `NodeConstant` | `ConstantNodeModel` | Typed primitive value source |
| `void` | `NodeVoid` | `None` | Silent terminal (no output) |
| `loop` | `NodeLoop` | `LoopNodeModel` | Iteration control node |
| `inner` | `NodeInner` | `InnerNodeModel` | Subgraph execution node |
| `conditional` | `NodeConditional` | `ConditionalNodeModel` | Branch routing node |
| `python_exec` | `NodePythonExec` | `PythonExecNodeModel` | Python execution node |
| `mcp` | `NodeMcp` | `McpNodeModel` | MCP tool integration node |
| `node_tool` | `NodeTool` | `ToolNodeModel` | Schema-only OpenAI-compatible function tool for client execution |
| `skills` | `NodeSkills` | `SkillsNodeModel` | Embedded prompt definitions; metadata-first model-selected batch loading |
| `memory` | `NodeMemory` | `MemoryNodeModel` | Vector insights node — extraction, embedding, search, and injection of memory context via similarity |
| `hook` | `NodeHook` | `HookNodeModel` | Python function template for hooks |
| `codex` | `NodeCodex` | `CodexNodeModel` | Knowledge hub: trigger-based content injection into user messages |
| `interrupt` | `NodeInterrupt` | `InterruptNodeModel` | Stops the run until a person answers (approval, input, choice) |
| `store` | `NodeStore` | `StoreNodeModel` | Get, put, delete or list keys in the conversation's key-value store (host backend) |

---

## Node Field Contracts

### Common Fields (BaseNodeModel)

All node types inherit base fields:

| Field | Type | Required | Default |
|-------|------|----------|---------|
| `position` | `object{x,y}` | Optional | `{x:0, y:0}` |
| `extra_data` | `object` | Optional | `{}` |

### user_input Fields

| Field | Type | Required | Default | Aliases |
|-------|------|----------|---------|---------|
| `template` | `string` | Optional | `null` | - |
| `text` | `string` | Optional | `null` | `content`, `message` |
| `files` | `array` | Optional | `null` | - |
| `images` | `array` | Optional | `null` | - |
| `extras` | `object` | Optional | `null` | - |
| `session_id` | `string` | Optional | `null` | - |
| `session_required` | `boolean` | Optional | `false` | - |

For backward compatibility, scalar `files` or `images` values are accepted and
normalized to one-item lists before node execution. Canonical JSON should use
arrays.

### end Fields

`end` is instantiated without a dedicated Pydantic model in the runtime factory. Its `data` object is optional and not interpreted by `NodeEND`.

### parser Fields

| Field | Type | Required | Default | Aliases |
|-------|------|----------|---------|---------|
| `text` | `string` | Optional | `""` | `content`, `template` |

**Note**: `inputs` array is UI-only (frontend strips before POST).

### client Fields

| Field | Type | Required | Default | Aliases |
|-------|------|----------|---------|---------|
| `engine` | `string` | Optional | `null` | `provider` |
| `api_info` | `object|string` | Optional | `null` | `config`, `credentials` |
| `model` | `string` | Optional | `null` | `model_name` |
| `endpoint` | `string` | Optional | `null` | - (`"chat_completions"` or `"responses"`; `responses` requires `engine: "openai"`) |
| `extra_data` | `object` | Optional | `{}` | - (extra client options; `{{env.*}}` resolved) |

### llm Fields

| Field | Type | Required | Default | Aliases |
|-------|------|----------|---------|---------|
| `top_p` | `number` | Optional | `null` | - |
| `stream` | `boolean` | Optional | `false` | - |
| `json_output` | `boolean` | Optional | `false` | `json_mode` |
| `temperature` | `number` | Optional | `null` | - |
| `max_tokens` | `integer` | Optional | `null` | `max_output_tokens` |
| `iterate` | `boolean` | Optional | `false` | - |
| `history_messages` | `array` | Optional | `null` | - |
| `max_messages` | `integer` | Optional | `null` | - |
| `max_input_tokens` | `integer` | Optional | `null` | - |
| `truncation_strategy` | `string` | Optional | `"tail"` | - |
| `model` | `string` | Optional | `null` | - |
| `reasoning_effort` | `string` | Optional | `null` | - |
| `agent_config` | `object` | Optional | `null` | - (`max_iterations`, `wall_clock_timeout`, `per_tool_timeout`, `max_parallel_tools`, `max_output_chars`, `deduplicate`, `builtin_todo_tools`) |
| `tool_manifest` | `boolean` | Optional | `false` | - |
| `messaging` | `object` | Optional | `null` | - (coordination participant config) |

`history_messages` on an llm is history written on the node, used when no chat is wired: `build(..., history_messages=...)` gives the run's history to chat nodes only, and an llm has it through a chat wired to its `chat` input. `max_messages`, `max_input_tokens` and `truncation_strategy` bound that history the same way a chat's do (no default window); `model` is usage/logging only.

### fetch Fields

| Field | Type | Required | Default | Aliases |
|-------|------|----------|---------|---------|
| `url` | `string` | Optional | `null` | `endpoint` |
| `method` | `string` | Optional | `"GET"` | - |
| `headers` | `object|string` | Optional | `null` | - |
| `params` | `object|string` | Optional | `null` | `query` |
| `data` | `object|string` | Optional | `null` | `body` |
| `json_data` | `object|string` | Optional | `null` | `json_body` |
| `binary` | `object|string` | Optional | `null` | - (raw bytes body: a binary value `{content_type, base64}`, a `data:` URI or a file descriptor; [nodes/fetch.md](nodes/fetch.md#bytes)) |
| `files` | `object` | Optional | `null` | - (multipart/form-data file parts, `field name: file`; [nodes/fetch.md](nodes/fetch.md#bytes)) |
| `tool_mode` | `boolean` | Optional | `false` | - |
| `tool_name` | `string` | Optional | `null` | - |
| `tool_description` | `string` | Optional | `null` | - |
| `tool_parameters` | `object` | Optional | `null` | - |
| `approval` | `object` | Optional | `null` | - (tool mode: `{rejection, message?}`, each call waits for a person's approval; [RESUMABLE_RUNS.md](wiki/RESUMABLE_RUNS.md)) |

### skills Fields

`skills` embeds ordered complete prompt records in `data.schema_version: 1` and `data.skills`. Dedicated `handle-skills` outputs connect to the collecting Skills input on an LLM. A source may feed multiple consumers; each consumer may receive multiple distinct sources. Every connected source is required, and enabled IDs must be unique across that consumer's merged catalog. Enabled metadata is discoverable; only a successful built-in `skills_load` tool returns complete selected definitions to the model. No new database or management API is used. For strict entry/props bounds, tool gates, privacy and context behavior, see [nodes/skills.md](nodes/skills.md).

### node_tool Fields

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `tool` | `object` | **Required** | - | Raw OpenAI-compatible function tool object |

Strict validation applies before provider execution:

- `tool.type` must be `"function"`
- `tool.function` must be an object
- `tool.function.name` must match `^[a-zA-Z0-9_-]{1,64}$`
- `tool.function.description` must be present and non-empty
- `tool.function.parameters` must be an object JSON Schema with `type: "object"`

`node_tool` emits the validated raw object on `handle-tool-definition`. The backend never executes this function server-side; clients execute provider tool calls emitted by `NodeLLM`.

Schema-only NodeTool calls on `llm.handle-tool-calls` use this envelope:

```json
{
  "execution": "client",
  "source": "schema_only",
  "tool_calls": []
}
```

Do not mix `node_tool` schemas with callable server tools on the same LLM node in v1. Frontend/UI rollout is external to this backend repository and must add compatible node data, edge validation, save/load, and client execution handling before public UI use.

### send_message Fields

| Field | Type | Required | Default | Aliases |
|-------|------|----------|---------|---------|
| `message` | `string` | Optional | `""` | `content` |
| `json_extras` | `string` | Optional | `""` | `extras` |

### text Fields

| Field | Type | Required | Default | Aliases |
|-------|------|----------|---------|---------|
| `text` | `string` | Optional | `""` | `content` |

### loop Fields

| Field | Type | Required | Default | Aliases |
|-------|------|----------|---------|---------|
| `max_iterations` | `integer` (>= 1) | Optional (required in until mode, here or on its input) | `null` (no limit) | A longer list fails the loop with `LOOP_MAX_ITERATIONS_EXCEEDED`; in until mode, the most iterations before it fails with that code |
| `until` | `string` (Jinja expression) | Optional | `null` | Sets until mode: repeat until it holds for `value`, `item`, `iteration` ([nodes/loop.md](nodes/loop.md#until-mode)) |
| `delay` | `number` (>= 0, seconds) | Optional | `null` (no wait) | Wait before every iteration after the first |

### inner Fields

| Field | Type | Required | Default | Aliases |
|-------|------|----------|---------|---------|
| `magic_flow` | `object` | Optional | `null` | `flow`, `graph`, `subgraph` |
| `tool_mode` | `boolean` | Optional | `false` | - |
| `tool_name` | `string` | Optional | `"run_flow"` | - |
| `tool_description` | `string` | Optional | (default text) | - |
| `tool_parameters` | `object` | Optional | `null` | - |
| `tool_timeout` | `number` | Optional | `30.0` | - |
| `approval` | `object` | Optional | `null` | - (tool mode: `{rejection, message?}`, each call waits for a person's approval; [RESUMABLE_RUNS.md](wiki/RESUMABLE_RUNS.md)) |

### conditional Fields

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `condition` | `string` | **Required** | - | Jinja2 template for routing |
| `merge_strategy` | `string` | Optional | `"flat"` | `"flat"` or `"namespaced"` |
| `handles` | `object` | Optional | `null` | Custom handle mappings |
| `output_handles` | `array` | Optional | `null` | Declared output handles |
| `default_handle` | `string` | Optional | `null` | Fallback handle |
| `evaluation_mode` | `string` | Optional | `"jinja"` | `"jinja"`, `"llm"` or `"jev"` |
| `questions` | `object` | Optional | `null` | Typed questions; required in `llm`/`jev` mode |
| `evaluation_timeout` | `number` | Optional | `30.0` | Judgment timeout in seconds |
| `evaluation_error_policy` | `string` | Optional | `"fail"` | `"fail"` or `"default"` |
| `jev` | `object` | Optional | `null` | `{base_url, api_key}` for `jev` mode |

**Note**: `condition` must be valid Jinja2 syntax.

### python_exec Fields

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `safety_mode` | `string` | Optional | `"subprocess"` | Execution mode |
| `timeout` | `number` | Optional | `30.0` | Max execution seconds |
| `max_output_chars` | `integer` | Optional | `8000` | Most characters a tool result may hand the model (at least 70; the model's context window). A node-mode result is delivered whole. |
| `output_limit` | `string` | Optional | `"error"` | `"error"` or `"preview"`: what a tool result over `max_output_chars` becomes |
| `code` | `string` or `null` | Optional | `null` | When set, runs as a graph node via `run(handler)` and emits `handle-python_exec-result` |
| `tool_name` | `string` or `null` | Optional | `null` | Tool-mode name; defaults to `execute_python` when omitted |
| `handles` | `object` or `null` | Optional | `null` | Handle overrides for config inputs and output |
| `tool_mode` | `boolean` or `null` | Optional | `null` | `null` infers from `code`; `true` with `code` is a fixed tool; `false` forces node mode |
| `tool_description` | `string` | Optional | (default text) | Fixed-tool description |
| `tool_parameters` | `object` or `null` | Optional | `null` | Fixed-tool JSON Schema |
| `approval` | `object` or `null` | Optional | `null` | Tool modes only: `{rejection, message?}`, each call waits for a person's approval ([RESUMABLE_RUNS.md](wiki/RESUMABLE_RUNS.md)) |

### mcp Fields

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `servers` | `array` | **Required** | - | MCP server configs (min 1) |

Each `servers` entry accepts:

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `transport` | `"stdio"` or `"http"` | Optional | `"stdio"` | Transport selector |
| `command` | `string` or `null` | Required for `stdio` | `null` | Stdio command |
| `args` | `array[string]` or `null` | Optional | `null` | Stdio args |
| `env` | `object` or `null` | Optional | `null` | Stdio environment |
| `cwd` | `string` or `null` | Optional | `null` | Stdio working directory |
| `url` | `string` or `null` | Required for `http` | `null` | HTTP endpoint URL |
| `headers` | `object` or `null` | Optional | `null` | HTTP headers |
| `init_timeout` | `number` | Optional | `10.0` | Server init timeout (1-120s) |
| `tool_timeout` | `number` | Optional | `30.0` | Tool call timeout (1-300s) |
| `discovery_timeout` | `number` | Optional | `30.0` | Tool discovery timeout (5-120s) |
| `prefix` | `string` or `null` | Optional | `null` | Tool name prefix; defaults to node ID when omitted |
| `tool_allowlist` | `array[string]` or `null` | Optional | `null` | Allow only listed tools |
| `tool_denylist` | `array[string]` or `null` | Optional | `null` | Deny listed tools |

The config model allows one or more server configs, but the runtime currently requires exactly one server per MCP node in v1.

### memory Fields

Uses `MemoryNodeModel` for vector memory configuration. NodeMemory extracts memories from user messages via LLM extraction, stores them with embeddings, and injects relevant past memories as prompt context.

Extraction/upsert is currently fire-and-forget. Vector search and injection run synchronously for the current invocation; newly extracted memories become available on later invocations.

**Data structure**:
```json
{
  "instructions": "Extract key concerns from this message",
  "memory_entries": [
    {"content": "User prefers email communication", "trigger": "preference"}
  ],
  "top_k": 10,
  "context_messages_count": 5
}
```

When `top_k` is absent, the default value of `5` is used (Pydantic `Field(default=5)`).

**`MemoryEntry` sub-model fields**:

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `id` | `string` | Optional | Auto-generated 32-char UUID4 hex | **STRICTLY auto-generated. DO NOT provide in JSON — raises `ValidationError`.** Auto-generated as `uuid.uuid4().hex` (32 hex chars). |
| `source_id` | `string` or `null` | Optional | `null` | Read-back field populated by vector DB search from metadata `doc_id`. Distinct from auto-generated `id`. Usually omitted in input JSON and populated by VDB search result reconstruction. `null` when metadata lacks the `doc_id` key. |
| `content` | `string` | **Required** | — | Memory content text (min 1 character). |
| `trigger` | `string` | Optional | `""` | Memory tag/category (singular string, unlike CodexEntry's `triggers` list). |
| `created_at` | `string (ISO 8601)` | Optional | Auto-generated UTC timestamp when omitted | Memory creation timestamp. |

**`MemoryEntry` validation rules**:
- `id` MUST NOT be provided manually. If set in JSON, the model raises `ValidationError` with message `"MemoryEntry.id is auto-generated. Do not provide a value for 'id'. Remove the 'id' field from the memory entry JSON."`
- `source_id` is intentionally unvalidated — it is a read-back field populated by vector DB search. Unlike `id`, there is no `reject_manual_id` validator on `source_id`. Users CAN set `source_id` in input JSON, but it will be overwritten by VDB search results at runtime.
- `content` MUST be non-empty (min 1 character). Empty content raises `ValidationError`.
- Extra unknown fields in a `MemoryEntry` are rejected (inherited `extra='forbid'`).
- `id` is always auto-generated at construction time and never read from JSON input.
- `created_at` is auto-generated when omitted; a provided parseable datetime is accepted by Pydantic.

**`MemoryNodeModel` fields**:

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `instructions` | `string` | Optional | `null` | LLM extraction prompt template. When `null`, only vector search is performed (no LLM extraction). When set, NodeMemory uses this as the system prompt for the extraction LLM call. |
| `memory_entries` | `array` | Optional | `[]` | Seed memory entries (array of `MemoryEntry` objects). This is a seed/export snapshot only — the vector DB is the source of truth for runtime search. |
| `top_k` | `integer` | Optional | `5` | Number of top memory matches to retrieve from vector search. Valid range: 1–50. When absent, Pydantic fills the default (5). |
| `context_messages_count` | `integer` | Optional | `5` | Previous history messages to include in the extraction prompt. Valid range: 0-100. |

**Handle contract**:

| Direction | Handle | Purpose | Mandatory |
|-----------|--------|---------|-----------|
| Input | `handle_memory_input` | User message input (from upstream Codex or UserInput node) | Yes |
| Input | `handle-client-provider` | MagicLLM client delivery for optional extraction (from NodeClientLLM) | No — extraction is skipped if missing |
| Output | `handle_memory_output` | Memory-enriched message output (NOT `handle_user_message` — avoids competing-edge race with Codex) | N/A |

**Output handle design**: NodeMemory emits `handle_memory_output` (not `handle_user_message`) to avoid the competing-edge anti-pattern when both NodeCodex and NodeMemory exist in the same graph. If Codex also emits `handle_user_message`, having both emit the same handle causes a non-deterministic race on the downstream Chat node. Graph authors can override the output handle to `handle_user_message` via `handles={"output": "handle_user_message"}` when no Codex coexistence is needed.

**Scope isolation**: Memories are scoped by the compound key `(chat_session_id, node_id)`:
- Every `search()` call enforces `filter_scope={"session_id": chat_log.id_chat, "node_id": self.node_id}`
- Two NodeMemory nodes with different `node_id` values produce independent search results within the same chat session
- The same NodeMemory node across different chat sessions produces independent search results

**`<memory_content>` is prompt text — NOT a security boundary**:
- The runtime does NOT parse, validate, or escape XML. Memory content and user messages pass through unmodified.
- Content containing `</memory_content>`, `<script>`, or any tag-like text is inserted verbatim between the hard-coded delimiter tags.
- The wrapper is a prompt engineering hint for the LLM, not a structural or security boundary — matches the `<codex_content>` policy established by NodeCodex exactly.

**Graph wiring examples**:

1. **Memory alone (no Codex)** — Override output to `handle_user_message` for zero-config downstream:
```json
{
  "nodes": [
    {"id": "input", "type": "user_input", "data": {}},
    {"id": "memory-1", "type": "memory", "data": {"memory_entries": []}},
    {"id": "chat", "type": "chat"},
    {"id": "end", "type": "end"}
  ],
  "edges": [
    {"source": "input", "target": "memory-1", "sourceHandle": "handle_user_message", "targetHandle": "handle_memory_input"},
    {"source": "memory-1", "target": "chat", "sourceHandle": "handle_memory_output", "targetHandle": "handle_user_message"},
    {"source": "chat", "target": "end", "sourceHandle": "handle_chat_output", "targetHandle": "handle_flow_input"}
  ]
}
```

2. **Memory + Codex coexistence** — Distinct handles prevent competing-edge race:
```json
{
  "nodes": [
    {"id": "input", "type": "user_input", "data": {}},
    {"id": "codex", "type": "codex", "data": {"codex_entries": []}},
    {"id": "client", "type": "client", "data": {"engine": "openai"}},
    {"id": "memory-1", "type": "memory", "data": {"instructions": "Extract key points"}},
    {"id": "chat", "type": "chat"},
    {"id": "end", "type": "end"}
  ],
  "edges": [
    {"source": "input", "target": "codex", "sourceHandle": "handle_user_message", "targetHandle": "handle_codex_input"},
    {"source": "codex", "target": "memory-1", "sourceHandle": "handle_user_message", "targetHandle": "handle_memory_input"},
    {"source": "client", "target": "memory-1", "sourceHandle": "handle-client-provider", "targetHandle": "handle-client-provider"},
    {"source": "memory-1", "target": "chat", "sourceHandle": "handle_memory_output", "targetHandle": "handle_user_message"},
    {"source": "chat", "target": "end", "sourceHandle": "handle_chat_output", "targetHandle": "handle_flow_input"}
  ]
}
```

**Vector document IDs**: The current background upsert path creates a fresh UUID4 string for each vector document:

```
doc_id = str(uuid.uuid4())
```

That UUID is used as the vector DB point ID and stored in metadata under `"doc_id"`. Search result reconstruction copies that metadata value into `MemoryEntry.source_id` for traceability. Scope isolation is enforced by search filters, not by deterministic document IDs or content hashing.

**Constructor runtime deps**: Runtime dependencies (`vector_db`, `embedding_client`, and optional `history_messages`) are not serialized in graph JSON. Inject them with `build(..., deps=...)` or with `run_agent(raw_graph_dict, deps=...)`. When `run_agent()` receives an already built `AgentFlowModel`, new `deps` are ignored because node instances have already been constructed. See [`docs/nodes/memory.md`](nodes/memory.md#dependency-injection-via-run_agentdeps) for usage examples.

Embedding operations require an injected `embedding_client` with `llm.async_embedding(...)`. The MagicLLM client on `handle-client-provider` is used for extraction, not vector search/upsert.

**`_capture_internal_state` fields** (debugging):
| Field | Type | Description |
|-------|------|-------------|
| `memory_entry_count` | `int` | Total entries in the runtime memory list |
| `extracted_count` | `int` | Reserved extraction counter. Current background extraction path resets it to `0` and does not update it before yielding. |
| `injected_count` | `int` | Memories injected in the last `process()` run |
| `top_k` | `int` | Configured number of top matches to retrieve from vector search. Mirrors the `top_k` field from `MemoryNodeModel` (default 5, range 1–50). |
| `_context_messages_count` | `int` | Configured number of history messages used for extraction context. |
| `_history_messages_count` | `int` | Count of constructor-injected history messages available to extraction. |
| `vector_db_available` | `bool` | Always `true` — vector DB is auto-created as ephemeral fallback if none is injected. Retained for backward compatibility. |
| `vector_db_backend` | `str` | Backend type: `"ephemeral"` (InMemoryVectorDB auto-created or manually passed), `"qdrant"` (QdrantVectorDB), or `"external"` (any other VectorDB-compatible implementation). Diagnostic field — signals configuration, not health. |

### constant Fields

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `value_type` | `string` | Optional | `"str"` | Primitive type: `"int"`, `"bool"`, `"str"`, `"float"` |
| `value` | `any` | Optional | `null` | Primitive value (coerced to `value_type` via model validator) |

### hook Fields

See [nodes/hook.md](nodes/hook.md) and [hooks/README.md](hooks/README.md) for runtime hook behavior.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `function_template` | `string` | Optional | `""` | Python function template (def or async def) for hook execution |
| `timeout_override` | `integer` | Optional | `null` | Per-hook timeout in seconds (global default 30s) |
| `hook_type` | `string` | Optional | `"custom"` | Legacy label; does not select a lifecycle event |
| `hook_mode` | `string` | Optional | `"python"` | `"python"` or `"messages"` |
| `lifecycle_event` | `string` | Optional | `null` | `onStart`, `onDeliver`, `onError`, `onFinish`, `onCancel` |
| `target_node_id` / `target_node_ids` | `string` / `array` | Optional | `null` | Lifecycle Hook targets |
| `failure_policy` | `string` | Optional | `"preserve"` | `"preserve"` or `"fail"` |
| `messaging_engine` | `string` | Optional | `"in_memory"` | `messages` mode storage |
| `messaging_by_target` | `object` | Optional | `null` | `messages` mode per-target config |

### codex Fields

Uses `CodexNodeModel` for knowledge configuration. Each codex entry defines a trigger keyword and associated content that is prepended to user messages when triggers match.

**Data structure**:
```json
{
  "codex_entries": [
    {
      "id": "550e8400e29b41d4a716446655440000",
      "triggers": ["help", "ayuda"],
      "content": "Help resources: /docs/faq"
    }
  ]
}
```

**`CodexEntry` fields**:

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `id` | `string` | Optional | Auto-generated UUID4 hex | Entry ID. Auto-generated as 32-char UUID4 hex if omitted. If provided, must be a valid UUID4 string — accepts both hyphenated (`550e8400-e29b-41d4-a716-446655440000`) and non-hyphenated (`550e8400e29b41d4a716446655440000`) formats. Invalid UUIDs are rejected with `ValidationError`. |
| `triggers` | `array[string]` | **Required** | — | Trigger keywords (min 1). Matching is case-insensitive word-boundary (`\b`) using Python `re.search()`. |
| `content` | `string` | **Required** | — | Content to prepend when triggers match (min 1 char). Wrapped in `<codex_content>...</codex_content>` — this is prompt annotation text, not parsed XML. |

**Trigger matching details**:
- Case-insensitive: trigger `"HELP"` matches input `"help"`, `"Help"`, `"HELP"`, etc.
- Word-boundary (`\b`): prevents false positives — trigger `"ai"` does NOT match `"EMAIL"`, `"trains"`, or `"plain"`.
- Each entry matches at most once (first matching trigger per entry). Multiple entries can all match.
- **Known limitation**: Triggers containing non-word characters (`c++`, `node.js`, `foo-bar`) may behave unexpectedly with `\b` word-boundary semantics. Graph authors should avoid non-word characters in triggers, or test coverage against Python `re` `\b` behavior.

**`<codex_content>` is prompt text — NOT a security boundary**:
- The runtime does NOT parse, validate, or escape XML. Content and user messages pass through unmodified.
- Codex content containing `</codex_content>`, `<script>`, or any tag-like text is inserted verbatim between the hard-coded delimiter tags.
- The wrapper is a prompt engineering hint for the LLM, not a structural or security boundary.
- Graph authors who need content sanitization or transformation should place a `NodeParser` downstream.

**⚠️ WARNING — Competing edge anti-pattern**:
Codex-enabled graphs MUST NOT retain a direct `UserInput.handle_user_message → Chat.handle_user_message` edge alongside the Codex edges. Two competing writes to `Chat.inputs['handle_user_message']` (one from UserInput, one from Codex) causes race behavior where the Codex-transformed message may be silently overwritten.

The Codex output edge MUST replace the direct edge. Correct wiring:

```json
{
  "edges": [
    {"source": "input", "target": "codex",
     "sourceHandle": "handle_user_message", "targetHandle": "handle_codex_input"},
    {"source": "codex", "target": "chat",
     "sourceHandle": "handle_user_message", "targetHandle": "handle_user_message"}
  ]
}
```

Automatic detection or validation of competing edges is **NOT implemented** — graph author responsibility.

**`_capture_internal_state` fields** (debugging):
| Field | Type | Description |
|-------|------|-------------|
| `codex_entry_count` | `int` | Number of configured codex entries |
| `trigger_count` | `int` | Total number of triggers across all entries |
| `input_handle` | `string` | Active input handle name |
| `output_handle` | `string` | Active output handle name |

**NodeCodex is NOT auto-inserted by `build()`** — graph authors MUST explicitly declare the `codex` node in their agent JSON.

### chat Fields

Uses `ChatNodeModel` for chat configuration, including session management, message history assembly via the 5-slot merge pipeline, and the conversation budgets the chat carries.

#### Field Table

| Field | Type | Required | Default | Constraints | Description |
|-------|------|----------|---------|-------------|-------------|
| `session_id` | `string` or `null` | No | `null` | — | Unique thread/conversation ID for persistence. Maps to backend session storage for message continuity across turns. |
| `session_required` | `boolean` | No | `false` | — | If `true`, enforce session presence with auto-create fallback. When `false`, the node operates without session persistence. |
| `history_messages` | `array` or `null` | No | `null` | — | **Backend-authoritative** message history. Populated by backend at build time (every chat node gets the run's history) — NOT read from JSON config. Injected as **Slot 1** of the 5-slot merge pipeline. Each element is a message dict with `role`, `content`, and optional metadata. |
| `custom_messages` | `array` or `null` | No | `null` | — | Pre-user context messages injected as **Slot 3** of the 5-slot merge pipeline. Useful for injecting static instructions, few-shot examples, or system-style context before the current user message. Each element is a message dict. Its `system` messages are sent before the history, the others after it (see **Order** below). |
| `messages_append_mode` | `boolean` | No | `false` | — | Message append mode. `false` = legacy **REPLACE** mode (runtime input messages replace `history_messages`). `true` = **APPEND** mode (runtime messages appended to `history_messages` in Slot 2). |
| `message` | `string` or `null` | No | `null` | — | Legacy inline message field. Kept for backward compatibility. NOT the primary user-message input path — user messages enter via the `handle_user_message` runtime handle (Slot 5). |
| `memory` | `object` or `null` | No | `null` | — | Legacy configuration dict. **DEPRECATED** — only `memory.max_input_tokens` is consumed. When `max_input_tokens` is `null` AND `memory.max_input_tokens` is set, the legacy value is used as fallback with a runtime deprecation warning. The legacy `stm` key is deprecated and ignored: when present, NodeChat logs a deprecation warning at init. Use `max_messages` instead. Other keys (`ltm`, etc.) are ignored. |
| `handles` | `object` or `null` | No | `null` | — | Handle name overrides for custom edge wiring. Maps handle types to custom handle names, e.g. `{"input": "handle_custom_input", "output": "handle_user_message"}`. |
| `max_messages` | `int` or `null` | No | `null` | `>= 1` | Most messages other than system messages a request carries, **the current user message included**. Carried on the chat's `ModelChat` and applied once by magic-llm when the request is sent: whole older turns left out; system messages and the current turn always sent, or the request is refused with `COMPLETE_CONTEXT_EXCEEDS_MESSAGE_LIMIT`. When `null`, no message-count limit is enforced. |
| `max_input_tokens` | `int` or `null` | No | `null` | `>= 1` | Token budget of the conversation, carried on the chat's `ModelChat` and applied once by magic-llm when the request is sent: whole older turns left out; system messages and the current turn always sent, or the request is refused with `COMPLETE_CONTEXT_EXCEEDS_TOKEN_LIMIT`. Falls back to legacy `memory.max_input_tokens` if that dict key is present (with deprecation warning). When `null`, no token-budget limit is enforced. |
| `truncation_strategy` | `string` | No | `"tail"` | `"tail"` or `"token_budget"` | `"tail"` = both budgets, applied when the request is sent. `"token_budget"` = the token budget alone (`max_messages` is not passed on). Any other string value is rejected by Pydantic validation (`Literal['tail', 'token_budget']`). |
| `model` | `string` or `null` | No | `null` | — | Model name for usage/logging tracking only. Does **NOT** affect the budgets. Optional — purely informational. |
| `file_cache_redis` | `object` or `null` | No | `null` | — | Redis connection for caching parsed PDF attachments (needs the `redis` extra). |
| `file_cache_ttl_seconds` | `integer` | No | `86400` | `>= 1` | TTL of cached parsed PDFs. |

#### Windowing Semantics (STM)

The chat node keeps every message it merges and passes `max_messages` and `max_input_tokens` to the `ModelChat` it outputs. magic-llm applies both once, in `ModelChat.get_messages()`, when the request is sent:

1. **Turns**: a turn is a user message and every message after it up to the next user message, so a tool call stays with its results. Whole older turns are left out, oldest first; the turns kept are contiguous, so a request can carry fewer messages than `max_messages`.
2. **What counts**: `max_messages` counts every message but system ones, the current user message included. `max_input_tokens` counts the estimated tokens of the whole request.
3. **Always sent**: system messages and the current turn (the last user message and everything after it). When they alone exceed a budget, the request is refused before any provider call with `COMPLETE_CONTEXT_EXCEEDS_MESSAGE_LIMIT` or `COMPLETE_CONTEXT_EXCEEDS_TOKEN_LIMIT` (the llm node's `error_code`).
4. **Order**: the windows move no message. The chat node has already put every `system` message first (its system input, then those of the history, the runtime messages and `custom_messages`), then the rest of the conversation and the current turn in their order, with or without a window ([nodes/chat.md](nodes/chat.md#message-order)); an llm puts its own system input before those and its message after them.
5. **An llm's own message**: an llm that adds its `message` input to the chat makes it the current turn, so it counts and the chat's own current message becomes an older turn.
6. **No message is shortened**: both budgets leave out whole messages.

Before this, `max_messages` was applied by the chat node, message by message (moving system messages to the front was part of that step; it is now the chat's message order, window or not), with older replies kept without their question, a tool exchange kept even past N, and an llm's own `message` added after the window, uncounted.

#### NodeLLM No-CHAT Relation

`build(..., history_messages=...)` gives the run's history to chat nodes only. An llm **without** a chat wired to its `chat` input gets none of it; it sends its own system and message inputs and any history written on the node (`data.history_messages`), bounded by its own `max_messages` (no default) and `max_input_tokens`, applied the same way when the request is sent.

#### Legacy Compatibility Notes

- **`max_input_tokens` first-class field wins**: When both `max_input_tokens` and `memory.max_input_tokens` are set, the first-class field takes precedence and NO deprecation warning is logged.
- **`memory` field NOT removed**: The `memory` dict remains for backward compatibility but is formally DEPRECATED. Only the `max_input_tokens` key is consumed; other keys pass through unmodified. Removal is deferred to the next major version.
- **Additive defaults**: All STM fields (`max_messages`, `max_input_tokens`, `truncation_strategy`, `model`) are `null`/`"tail"` by default. Without them the whole conversation is sent.
- **Zero values are rejected**: Pydantic `ge=1` validation rejects `max_messages=0` and `max_input_tokens=0` at model construction time with `ValidationError`.

#### Example JSON

```json
{
  "id": "chat-1",
  "type": "chat",
  "data": {
    "session_id": "thread-abc-123",
    "session_required": true,
    "history_messages": [
      {"role": "user", "content": "Hello"},
      {"role": "assistant", "content": "Hi there!"}
    ],
    "custom_messages": [
      {"role": "system", "content": "You are a helpful assistant."}
    ],
    "messages_append_mode": true,
    "max_messages": 50,
    "max_input_tokens": 128000,
    "truncation_strategy": "tail",
    "model": "gpt-4o"
  }
}
```

**Minimal configuration** (no windowing, all defaults):
```json
{
  "id": "chat-1",
  "type": "chat",
  "data": {}
}
```

### void Fields

No Pydantic model. Behaves as silent `end` node.

### interrupt Fields

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `kind` | `string` | Optional | `"input"` | `approval`, `input` or `choice` |
| `message` | `string` | Optional | `null` | The question; the `message` input wins; one is required when the node runs |
| `schema` | `object` | Optional | `null` | Kind `input` only: JSON Schema of the answer |
| `choices` | `array` of `string` | Optional | `null` | Kind `choice` only: at least two distinct options |

See [nodes/interrupt.md](nodes/interrupt.md).

---

## Edge JSON Structure *(version 1)*

Each edge in `edges` array must contain:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | `string` | Optional | Edge identifier (auto-generated if missing) |
| `source` | `string` | **Required** | Source node `id` |
| `target` | `string` | **Required** | Target node `id` |
| `sourceHandle` | `string` | Optional | Output handle on source node |
| `targetHandle` | `string` | Optional | Input handle on target node |
| `sourcePort` / `targetPort` | `string` | Optional | Port identity alongside the handle names |
| `hooks` | `object` | Optional | Edge-level hook config: `{hook_node_id, timeout_override, enabled}` (`hook_type` is deprecated and ignored); see [hooks/README.md](hooks/README.md) |

Other edge keys, such as a UI `type`, are ignored.

### Validation Rules

1. **`source` must reference existing node**
2. **`target` must reference existing node**
3. **Handles are validated** — legacy handles are rejected; unknown/opaque target handles usually warn in `warn`/`shadow` modes and are stricter only in deferred `strict` paths
4. **`hook_node_id` must reference an existing `hook` node**, and each hook node binds to at most one enabled edge — repeated traversals of that edge (for example, loop iterations) reuse the binding and invoke the hook once per traversal

---

## Handle Naming Convention *(version 1; the node classes' internal names)*

Version 2 edges use the short port names in [wiki/GRAPH_FORMAT_V2.md](wiki/GRAPH_FORMAT_V2.md#ports);
`build()` translates them to the handles below.

### Default Output Handles

| Node Type | Output Handles |
|-----------|----------------|
| `user_input` | `handle_user_message`, `handle_user_files`, `handle_user_images`, `handle_client_extras` |
| `text` | `handle_text_output` |
| `constant` | `handle_constant_output` |
| `parser` | `handle_parser_output` |
| `fetch` | `handle_fetch_output` (tool mode emits `FetchToolCallable` on this output unless overridden) |
| `client` | `handle-client-provider` |
| `llm` | `handle_streaming_content`, `handle_generated_content`, `handle-tool-calls` |
| `chat` | `handle_chat_output` |
| `send_message` | `handle_message_output`, `content` (system streaming) |
| `loop` | `handle_item`, `handle_end` |
| `conditional` | Dynamic (from `output_handles` or condition result) |
| `inner` | `handle_content_stream`, `handle_execution_content`, `handle_execution_extras`; with `tool_mode`, `handle-tool-definition` |
| `end` | `handle_end_output` |
| `void` | None |
| `python_exec` | Tool mode: `handle-tool-definition`; node mode: `handle-python_exec-result` |
| `mcp` | `handle-tool-definition` |
| `node_tool` | `handle-tool-definition` |
| `hook` | `handle-user-output`, `handle-debug-output`, `handle-feedback-output`, `handle-child-call` (lifecycle child call) |
| `codex` | `handle_user_message` |
| `skills` | `handle-skills` |
| `memory` | `handle_memory_output` |

### Default / Runtime Input Handles

| Node Type | Input Handles |
|-----------|---------------|
| `user_input` | None (source node) |
| `text` | Registry includes `handle_flow_input`, but current `NodeText` ignores inputs and emits configured static text |
| `constant` | None (source node) |
| `parser` | Arbitrary template variables; `handle_parser_input_*` is the common dynamic pattern |
| `fetch` | `handle-url`, `handle-fetch-method`, `handle-fetch-data`, `handle-fetch-json_data`, `handle-fetch-headers`, `handle-fetch-binary`, `handle-fetch-files`, `handle_fetch_input` |
| `client` | Runtime overrides: `handle-client-engine`, `handle-client-model` |
| `llm` | `handle-client-provider`, `handle-chat`, `handle-skills`, `handle-system-context`, `handle_user_message`, tool handles; runtime-overridable generation handles: `handle-llm-temperature`, `handle-llm-top_p`, `handle-llm-max_tokens`, `handle-llm-stream`, `handle-llm-iterate`, `handle-llm-json_output`, `handle-llm-reasoning_effort` |
| `chat` | `handle-system-context`, `handle_user_message`, `handle_messages`, `handle_user_files`, `handle_user_images` |
| `send_message` | `handle_send_extra` |
| `loop` | `handle_list` (until mode: `handle_start`), `handle_loop`, `handle_max_iterations`, `handle_delay` |
| `conditional` | `handle_input` plus custom merge input handles; `handle-client-provider` in `llm` mode |
| `inner` | `handle_user_message`, `handle_client_extras` |
| `end` | `handle_flow_input` |
| `void` | Internal sink; accepts rewritten `handle-void` targets |
| `python_exec` | Config inputs: `handle-python_exec-safety_mode`, `handle-python_exec-timeout`, `handle-python_exec-max_output_chars`; in node mode, other incoming handles populate `run(handler)` |
| `mcp` | None |
| `node_tool` | None |
| `hook` | `handle-hook-context` (receives `HookContext` at runtime) |
| `codex` | `handle_codex_input` |
| `skills` | None (source node) |
| `memory` | `handle_memory_input`, `handle-client-provider` |

These tables follow the node registry (`magic_agents.registry`; print it with `python -m magic_agents.registry`), which declares every input and output with its port type. `magic_agents.util.handle_registry.CANONICAL_INPUT_HANDLES` / `CANONICAL_OUTPUT_HANDLES` are computed from it and list every declared port of every mode. Port families (llm tool slots, parser variables, conditional inputs and routes, python_exec handler keys) are matched by prefix or accepted by name instead.

### Port Cardinality

Declared on the registry ports (`Port.cardinality`) and exposed as `magic_agents.util.handle_registry.PORT_CARDINALITY`:

| Node Type | Handle | Cardinality | Exclusive |
|-----------|--------|-------------|-----------|
| `llm` | `handle_user_message` | `one` | `True` |
| `llm` | `handle-client-provider` | `one` | `True` |
| `llm` | `handle-tool-definition` / `handle-tool-definition-*` | `many` | `False` |
| `llm` | `handle-skills` | `many` | `False` |
| `llm` | `handle-chat` | `one` | `True` |
| `llm` | `handle-system-context` | `one` | `True` |
| `llm` | `handle-llm-reasoning_effort` | `one` | `True` |
| `text` | `handle_flow_input` | `one` | `True` |
| `parser` | `handle_parser_input` / `handle_parser_input_*` | `many` | `False` |
| `end` | `handle_flow_input` | `many` | `False` |
| `conditional` | `handle_input` | `many` | `False` |
| `conditional` | `handle-client-provider` | `one` | `True` |
| `loop` | `handle_list`, `handle_start`, `handle_max_iterations`, `handle_delay` | `one` | `True` |
| `loop` | `handle_loop` | `many` | `False` |
| `inner` | `handle_user_message` | `one` | `True` |
| `inner` | `handle_client_extras` | `one` | `True` |
| `send_message` | `handle_send_extra` | `one` | `True` |
| `fetch` | `handle-url`, `handle-fetch-method`, `handle-fetch-data`, `handle-fetch-json_data`, `handle-fetch-headers`, `handle-fetch-binary`, `handle-fetch-files`, `handle_fetch_input` | `one` | `True` |
| `client` | `handle-client-model`, `handle-client-engine` | `one` | `True` |
| `python_exec` | `handle-python_exec-safety_mode`, `handle-python_exec-timeout`, `handle-python_exec-max_output_chars` | `one` | `True` |
| `void` | `handle-void` | `many` | `False` |
| `hook` | `handle-hook-context` | `one` | `True` |
| `codex` | `handle_codex_input` | `one` | `True` |
| `memory` | `handle_memory_input` | `one` | `True` |

Notes:
- `handle_memory_input` accepts exactly one incoming edge (cardinality `one`, exclusive `True`).
- `memory.handle-client-provider` does NOT have a cardinality entry — the default behavior allows the edge without additional cardinality enforcement.
- Ports not listed here default to ambiguous/warn-mode behavior in the current registry.

---

## Legacy Handle Migration *(version 1)*

**Clean-break policy** — legacy handles are rejected at validation.

| Legacy Handle | Previously Emitted By | New Handle |
|---------------|----------------------|------------|
| `handle_generated_end` | `llm` | `handle_generated_content` |
| `handle_generated_end` | `parser` | `handle_parser_output` |
| `handle_generated_end` | `send_message` | `handle_message_output` |
| `handle_generated_end` (target) | `end` input | `handle_flow_input` |

Users must reconnect edges manually. No automatic migration.

---

## Validation Behavior *(version 1)*

### Backend Validation (`extra='forbid'`)

A version 1 graph is migrated and then validated as version 2. Failures surface as:

| Failure | Raised / reported as | Blocks the run? |
|---------|----------------------|-----------------|
| Unknown or invalid `data` field | `GraphValidationError` (`UNKNOWN_DATA_FIELD`, `INVALID_DATA`) raised by `build()` | Yes (build raises) |
| Unknown node `type` | `GraphValidationError` (`UNKNOWN_NODE_TYPE`) raised by `build()` | Yes (build raises) |
| Edge to a missing node or port, port type mismatch, required input or cardinality, duplicate ids, self-loop | Tolerated for version 1 only: listed in the `GRAPH_FORMAT_V1_DEPRECATED` diagnostic (`v2_errors`), then handled as below | No |
| Structural graph problem (user_input count, duplicate edge) | `GraphValidationError` in `graph._validation_errors` | Yes |
| Invalid Hook template / Fetch template | `HookValidationError` / `FetchTemplateValidationError` | Yes |
| Edge to/from a missing node, self-loop | `InvalidEdgeSource` / `InvalidEdgeTarget` / `SelfLoopEdge` (edge is dropped) | No |
| Unknown or legacy source handle | `InvalidSourceHandle` / `LegacyHandleRejected` | No (the edge never delivers) |
| Unknown target handle, fan-in conflicts | contract diagnostics (`PORT_TARGET_HANDLE_UNKNOWN`, …) in `graph.contract_report` | No |

### Contract Validation (`contract_config`) — removed

`build()` no longer reads `contract_config`: the migration drops it and the
contract report always runs in `warn` mode. Version 2 validation is strict and
blocking. The table below is the former behavior:

| Mode | Behavior |
|------|----------|
| `"off"` | Disable all contract validation (rollback path) |
| `"shadow"` | Compute diagnostics, attach to report, no surfacing |
| `"warn"` | Surface diagnostics as warnings, execution proceeds (default) |
| `"strict"` | Block execution on contract errors (partially implemented — some enforcement is deferred to follow-up) |

**Note**: `strict` mode and `strict_runtime` are declared in the model surface but full enforcement across all validation dimensions is deferred. Current behaviour blocks only on `GraphValidationError` (structural graph errors); additional strict checks (`targetHandle`, fan-in cardinality, etc.) emit warnings rather than errors regardless of mode. Expect this to harden in subsequent releases.

A `GraphContractReport` is attached to the built model and accessible via `model.contract_report`.

### UI-Only Fields *(moved to `ui` by the migration)*

These fields are frontend-only. A version 1 graph may carry them: the migration
moves them to the node's `ui`. A version 2 graph keeps them in `ui` (anything
else is rejected):

- `measured` — ReactFlow node sizing
- `inputs` — Parser input handle list (frontend strips before POST)
- `selected` — ReactFlow selection state
- `dragging` — ReactFlow drag state
- `positionAbsolute` — ReactFlow computed position

Version 2: put them in `ui`; consumers no longer strip them before `build()`.

---

## Example Valid Graph *(version 1)*

The version 2 form of this loop, with tools, is in [wiki/GRAPH_FORMAT_V2.md](wiki/GRAPH_FORMAT_V2.md#complete-example-an-agent-loop-with-tools).

```json
{
  "nodes": [
    { "id": "input", "type": "user_input", "position": {"x": 0, "y": 0}, "data": {} },
    { "id": "client", "type": "client", "position": {"x": 200, "y": 100}, "data": {"engine": "openai", "model": "gpt-4"} },
    { "id": "llm", "type": "llm", "position": {"x": 400, "y": 0}, "data": {"temperature": 0.7, "stream": true} },
    { "id": "output", "type": "end", "position": {"x": 600, "y": 0}, "data": {} }
  ],
  "edges": [
    { "source": "input", "target": "llm", "sourceHandle": "handle_user_message", "targetHandle": "handle_user_message" },
    { "source": "client", "target": "llm", "sourceHandle": "handle-client-provider", "targetHandle": "handle-client-provider" },
    { "source": "llm", "target": "output", "sourceHandle": "handle_generated_content", "targetHandle": "handle_flow_input" }
  ]
}
```

---

## Type Synchronization (Frontend)

Frontend TypeScript interfaces in `magic-ui/src/App/Flow/Types/nodeModels.ts` mirror this contract.

**Manual sync required** — no autogeneration pipeline. When backend Pydantic models change, frontend interfaces must be updated within the same release cycle.

---

## See Also

- [HANDLES_AND_ROUTING.md](wiki/HANDLES_AND_ROUTING.md) — Handle routing protocol
- [VALIDATION.md](wiki/VALIDATION.md) — Build-time validation details

---

## Known Limitations

### 1. Embedding Client Required

NodeMemory does not use the `handle-client-provider` MagicLLM client for embedding. Vector search and background upsert require an injected `embedding_client` whose `llm` object implements `async_embedding(...)`.

**Behavior**: When `embedding_client` is unavailable or embedding fails, NodeMemory logs a diagnostic warning and yields the original user message unchanged. The graph continues executing.

**Workaround**: Inject a compatible embedding client through `deps`. An OpenAI-compatible MagicLLM client is one option, but any test/custom client with `llm.async_embedding(...)` can satisfy the runtime contract.

### 2. No Codex Trigger Integration

NodeMemory and NodeCodex operate independently. There is no automatic mechanism to convert Codex triggers into memory tags. A `codex_entries` trigger like `"help"` does NOT automatically create a memory entry with `trigger="help"`.

**Workaround**: Graph authors can duplicate trigger values manually in both the `codex_entries` config (for Codex content injection) and the `instructions` prompt text (for memory extraction). This is explicit but requires manual synchronization.

**Follow-up**: Codex-trigger-as-memory-tag integration is deferred to a separate SDD. Any enhancement to NodeCodex compatibility requires a Codex SDD amendment.

### 3. `<memory_content>` Is NOT a Security Boundary

The `<memory_content>` wrapper is pure prompt annotation text. NodeMemory performs no XML parsing, escaping, or sanitization. Content containing `</memory_content>`, `<script>`, or any tag-like sequences passes through unmodified between the delimiters.

This matches the `<codex_content>` policy exactly — see the [codex Fields](#codex-fields) section for the same guarantee.

**Implication**: Downstream nodes (LLM, Chat, SendMessage) receive raw text. Graph authors who need content sanitization or transformation should place a `NodeParser` or other transform node downstream of the Memory node.

### 4. No Hard Validation for Missing Runtime Dependencies

NodeMemory does not enforce hard validation in `validate_graph()` for missing vector DB, MagicLLM client, or embedding client.

- **No vector DB**: An ephemeral `InMemoryVectorDB` is auto-created at construction time. With an injected embedding client, upsert and search can still run, but all data is lost on process restart. Install the `qdrant` extra from the `magic-agents` checkout (`python -m pip install -e '.[qdrant]'`) and inject a `QdrantVectorDB` via `deps` for persistent storage. The `vector_db_backend` debug field signals `"ephemeral"` vs `"qdrant"` vs `"external"`.
- **No MagicLLM client**: Extraction is skipped.
- **No embedding client**: Vector search/upsert is skipped. The message passes through unchanged.

This matches the existing pattern: the Codex competing-edge anti-pattern is also documented but not enforced at validation.

### 5. Single Embedding Client Only

Vector search depends on embedding quality from one injected embedding client. No multi-engine embedding abstraction layer exists.

**Scope isolation** via `filter_scope={"session_id": ..., "node_id": ...}` ensures memory pools are independent across sessions and nodes. However, if the embedding model changes between sessions, the same text may produce different embedding vectors, affecting search relevance. This is expected behavior — no backward-compatibility guarantee across model changes.

### 6. NodeCodex Modifications Are Out of Scope

This documentation covers NodeMemory as a standalone node type. Any modifications to NodeCodex (`NodeCodex.py`, `CodexNodeModel.py`, or Codex touchpoints) for Codex-Memory integration require a separate SDD change. See [No Codex Trigger Integration](#2-no-codex-trigger-integration) above.
