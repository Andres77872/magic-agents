# Architecture

This page documents the current build-side architecture from the codebase.

## Main modules

| Path | Role |
| --- | --- |
| `magic_agents/agt_flow.py` | Graph normalization, validation, node factory, recursive inner-flow build |
| `magic_agents/node_system/` | Node implementations, their registry definitions, and graph sorting helpers |
| `magic_agents/registry/` | Node registry: one definition per node type (config model, runtime class, typed ports), port-type compatibility, catalog export |
| `magic_agents/models/factory/` | Pydantic-style graph/node/edge models |
| `magic_agents/execution/` | Reactive runtime, dispatchers, loop execution, conditional bypass |
| `magic_agents/hooks/` | Flow hook protocols, runtime config, execution-scoped registry |
| `magic_agents/debug/` | Debug config, observers, emitters, execution summaries |
| `magic_agents/mcp/` | MCP session management, discovery, namespacing, dispatch |
| `magic_agents/util/` | Graph validation, handle tables (computed from the node registry), env resolution, template helpers |

## Build pipeline

```mermaid
flowchart TD
  A[raw graph dict] --> B[normalize content wrapper]
  B --> C[require_valid_coordination]
  C --> D[private deep copy]
  D --> E[resolve env placeholders in MCP connection fields]
  E --> F[drop JSON 'hooks' key with a warning]
  F --> G[validate_skills_topology]
  G --> H[validate_graph]
  H --> I[filter invalid/self-loop edges]
  I --> J[auto-assign tool handles + edge ids]
  J --> J2[port-type check of the edges]
  J2 --> K[sort nodes and edges]
  K --> L[inject internal void node; missing targetHandle -> handle-void]
  L --> M[instantiate node classes]
  M --> N[build inner graphs]
  N --> O[ConditionalEdgeValidator + validate_edge_handles]
  O --> P[instantiate AgentFlowModel]
  P --> Q[contract validation chain + port-type warnings unless mode is off]
  Q --> R[attach validation report]
```

## Build details worth knowing

### 1. Input normalization

`build()` accepts either:

- a flat graph dict with `nodes` and `edges`
- a nested wrapper with `content.nodes` and `content.edges`

### 2. Environment placeholder resolution

`{{env.VAR_NAME}}` is resolved only in connection settings: `client` credentials
(`api_info`, `extra_data`), `fetch` requests (URL, headers, params, body) and `mcp`
server settings (`command`, `args`, `env`, `cwd`, `url`, `headers`). Anywhere else
(text, prompts, templates, constants) it is kept as literal text, so a graph author
cannot read the server's environment through a node's output.

Other Jinja-like placeholders such as `{{ handle_user_message }}` are preserved for runtime templating.

### 3. Structural validation

`validate_graph()` currently enforces:

- exactly one `user_input` node
- no duplicate edges with the same `(source, target, sourceHandle, targetHandle)`
- existing source/target node references
- self-loop detection
- Fetch request templates (`FetchTemplateValidationError`)
- Hook `function_template` code (`HookValidationError`)
- edge `hooks.hook_node_id` references an existing `hook` node, with at most one enabled edge per Hook
- lifecycle Hook bindings (`validate_lifecycle_hooks`)

Those are only the first-pass structural checks. After node/edge instantiation, the build path also runs conditional validation plus the broader contract-validation chain documented in [VALIDATION.md](VALIDATION.md).

### 4. Tool-edge backfilling

Before node creation, `_assign_tool_handles()` inspects edges from tool-capable nodes (`fetch` in `tool_mode`, tool-mode `python_exec`, `inner` in `tool_mode`, `mcp`, and `node_tool`) into `llm` nodes. Both sides come from the node registry: a tool provider is a type with a `TOOL` output in its current mode, and a tool target is a type with a numbered `TOOL` port family (`llm`).

It auto-fills:

- `sourceHandle` based on the provider node
- `targetHandle` as `handle-tool-definition-N` when missing

Exception: `python_exec` runs as a normal graph node when `tool_mode` is `false`, or when it has `data.code` and `tool_mode` is not `true`; `_assign_tool_handles()` then skips automatic tool-handle assignment and existing handles are preserved so the result routes through graph edges. Without `code` it is a model-written-code tool; with `code` and `tool_mode: true` it is a fixed tool.

### 5. Edge order

`sort_edges()` orders the edges by the topological order of their source nodes (`perform_topological_sort()`). build() assigns no node positions: layout is editor work (`arrange_with_sizes()`, on request).

Important nuance: `perform_topological_sort()` falls back to graph insertion order when `networkx.topological_sort()` is unfeasible. That is why cycle behavior needs careful documentation; see [VALIDATION.md](VALIDATION.md).

### 6. Internal `void` sink injection

Build always appends an internal `void` node and rewrites edges targeting `handle-void` to that node. An edge that still has no `targetHandle` after tool-handle backfilling defaults to `handle-void`, so it is routed to the sink and delivers nothing.

`end` nodes also get an automatic edge to the internal sink.

### 7. Node factory

`create_node()` looks up the node's `type` in the node registry and builds the node through its `NodeDefinition`:

- the config model validates `data` (unknown fields fail; `end` and `void` have none)
- `data.handles` goes to the constructor, which reads the handle renames
- the runtime class is constructed, or the definition's factory for constructors with another signature (`loop`, `conditional`, `inner`, `memory`, `skills`)

This is also where aliases such as `json_mode -> json_output` or `provider -> engine` get normalized through node models.

The registry holds **21** built-in node types, including `codex`, `memory`, `node_tool` and `skills`; a type registered with `register_node()` builds the same way. See [NODE_REGISTRY.md](NODE_REGISTRY.md).

### 8. Recursive inner graphs

`inner` nodes carry embedded `magic_flow` JSON. During build, each valid nested graph is built recursively and attached as `node.inner_graph`.

## Runtime-relevant architecture pieces

Even though execution is covered in detail elsewhere, these components are part of the architecture boundary:

- `GraphEventDispatcher` — dependency maps, input trackers, bypass propagation
- `NodeInputTracker` — readiness/bypass bookkeeping per node, keyed by edge ID for correct fan-in tracking
- `ConditionalRouting` protocol — runtime contract for conditional-like nodes
- `DebugCollector` / `GraphExecutionSummary` (`magic_agents/debug/collector.py`) — whole-graph execution summary of the debug observer
- `RuntimeConfig` / `HookRegistry` — graph/node lifecycle hook registration and invocation
- `ObserverRegistry` — per-execution debug observer resolution (`NullObserver`, `DefaultObserver`, `CompositeObserver`)

See [EXECUTION_MODEL.md](EXECUTION_MODEL.md).
