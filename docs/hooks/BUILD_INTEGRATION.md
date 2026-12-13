# Build Integration — JSON/Declarative Hook Support

Graph JSON version 2 uses hook nodes and edge bindings. A JSON value in
the top-level `hooks` field fails validation with `GRAPH_INVALID`.
Python callers can pass a `FlowHooks` instance programmatically.

## Supported Declarative Hook Patterns

### 1. Hook Nodes (`type: "hook"`)

```json
{
  "id": "hook-1",
  "type": "hook",
  "data": {"function_template": "def my_hook(ctx, log): emit.user('processed')"}
}
```

Keep the function in `data.function_template`. Top-level node fields other than
`id`, `type`, `data` and `ui` fail validation.

### 2. EdgeHookConfig (`edges[].hooks`)

```json
{
  "id": "deliver",
  "source": "input",
  "sourceHandle": "message",
  "target": "end",
  "targetHandle": "input",
  "hooks": {
    "hook_node_id": "hook-1",
    "enabled": true
  }
}
```

Works in JSON as a declarative dict on each edge. `EdgeHookConfig` is a Pydantic model that can be deserialized from JSON.

## Programmatic-Only Hook Registration

These patterns cannot be expressed in JSON:

| Pattern | Reason |
|---------|--------|
| `RuntimeConfig.register_global_hook(hook)` | Needs Python FlowHooks instance |
| `RuntimeConfig(graph_hooks=[hook])` | Needs Python FlowHooks instance |
| `AgentFlowModel(hooks=hook_instance)` | Needs Python FlowHooks instance |
| `registry.register_node(node_id, hook)` | Needs Python FlowHooks instance |
| `registry.register_graph(hook)` | Needs Python FlowHooks instance |

## NodeInner Hook Propagation

**Status**: ✅ Implemented (`NodeInner.py`).

`NodeInner` propagates hooks to child graphs by creating a child `HookRegistry` with identity copied from the parent. When building from JSON, this works automatically if the inner graph's `AgentFlowModel.hooks` is set programmatically.
