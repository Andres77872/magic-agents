# Architecture

This page documents the current build-side architecture from the codebase.

## Main modules

| Path | Role |
| --- | --- |
| `magic_agents/agt_flow.py` | Graph validation, lowering, node factory, recursive inner-flow build |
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
  A[Flat graph JSON] --> B[Resolve referenced v2 graphs]
  B --> C[Validate schema, nodes, ports, inputs and roles]
  C --> D[Lower public ports and model bindings]
  D --> E[Check coordination and skills]
  E --> F[Assign missing edge IDs and order dependencies]
  F --> G[Inject run inputs and synthetic END sink]
  G --> H[Construct runtime nodes and child graphs]
  H --> I[Check internal connections and attach report]
```

## Build details

### 1. Authored document

`build()` accepts a graph with `"schema_version": 2`, `nodes` and `edges`.
Every embedded flow and loaded reference follows that contract. Failed
validation raises `GraphValidationError` before node construction. The
runtime works on a private, lowered graph and leaves the input unchanged.

### 2. Environment placeholder resolution

`{{env.VAR_NAME}}` is resolved only in connection settings: `client` credentials
(`api_info`, `extra_data`), `fetch` requests (URL, headers, params, body) and `mcp`
server settings (`command`, `args`, `env`, `cwd`, `url`, `headers`). Anywhere else
(text, prompts, templates, constants) it is kept as literal text, so a graph author
cannot read the server's environment through a node's output.

Other Jinja-like placeholders such as `{{ handle_user_message }}` are preserved for runtime templating.

### 3. Wiring

Both endpoints name public ports. Lowering resolves them against each
node’s active mode and maps them to the handles its class uses. It numbers
LLM tool slots in edge order. Each edge gets its own ID for readiness
tracking, including each automatic connection from an End node to the
internal sink. The sorter orders dependencies where possible and preserves
insertion order for cyclic graphs. Use a Loop node for iteration.

### 4. Node factory

`create_node()` looks up the node type in the [registry](NODE_REGISTRY.md).
The definition validates the lowered settings, supplies run dependencies
and constructs the node. Each `inner` receives its own built `inner_graph`.
An Inner Flow used as a tool gets a fresh graph on every call.

## Runtime-relevant architecture pieces

Even though execution is covered in detail elsewhere, these components are part of the architecture boundary:

- `GraphEventDispatcher` — dependency maps, input trackers, bypass propagation
- `NodeInputTracker` — readiness/bypass bookkeeping per node, keyed by edge ID for correct fan-in tracking
- `ConditionalRouting` protocol — runtime contract for conditional-like nodes
- `DebugCollector` / `GraphExecutionSummary` (`magic_agents/debug/collector.py`) — whole-graph execution summary of the debug observer
- `RuntimeConfig` / `HookRegistry` — graph/node lifecycle hook registration and invocation
- `ObserverRegistry` — per-execution debug observer resolution (`NullObserver`, `DefaultObserver`, `CompositeObserver`)

See [EXECUTION_MODEL.md](EXECUTION_MODEL.md).
