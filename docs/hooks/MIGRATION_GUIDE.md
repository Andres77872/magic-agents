# Migration Guide

## Purpose

Documents deprecations and recommended migration paths for consumers of the hooks system.

---

## 1. Direct `HookContext()` → `HookContextFactory`

**Status**: ⚠️ Deprecated since Phase 4.

**Evidence**: `flow_hooks.py` — `__post_init__` emits `DeprecationWarning` when `type(self) is HookContext`.

### Before (deprecated)

```python
from magic_agents.hooks.flow_hooks import HookContext

ctx = HookContext(
    execution_id="abc",
    node_id="node-1",
    node_type="LLM",
)
```

### After

```python
from magic_agents.hooks.context_factory import HookContextFactory

ctx = HookContextFactory.build_node_context(
    execution_id="abc",
    node_id="node-1",
    node_type="LLM",
    node_class="NodeLLM",
)
```

The factory:
- Suppresses the deprecation warning (`context_factory.py`)
- Provides per-event-type validation (`context_factory.py`)
- Absorbs unknown kwargs into `inputs` for forward compatibility

---

## 2. `hook_type` → `hook_node_id` in EdgeHookConfig

**Status**: ⚠️ Deprecated.

**Evidence**: `EdgeNodeModel.py` — `hook_type` field marked `deprecated=True`. Warning emitted at `EdgeNodeModel.py`.

### Before (deprecated)

```python
EdgeHookConfig(hook_type="my_custom_type", enabled=True)
```

### After

```python
EdgeHookConfig(hook_node_id="my-hook-node", enabled=True)
```

Edge hook dispatch is determined **solely by `hook_node_id`**. The `hook_type` field is ignored at dispatch time.

---

## 3. Node-specific `HookContext` subclasses (removed)

**Status**: Removed. `NodeLLMHookContext`, `NodeMcpHookContext` and `NodeLoopHookContext` no longer exist in `flow_hooks.py`; nothing in the runtime built them.

- LLM fields (`model`, `streaming`, `iteration`): `HookContextFactory.build_llm_context()` parameters.
- MCP and loop fields (`session_id`, `tools_discovered`, `items_count`, `item_index`, ...): build the context with `HookContextFactory.build_node_context()` and set them in `ctx.metadata` (that factory has no `metadata` parameter; an unknown keyword would land in `ctx.inputs`).

---

## Summary Table

| Deprecated | Replacement | Migration Difficulty |
|------------|-------------|---------------------|
| `HookContext()` constructor | `HookContextFactory.build_*_context()` | Easy — find/replace pattern |
| `EdgeHookConfig.hook_type` | `EdgeHookConfig.hook_node_id` | Easy — field rename |
| `NodeLLMHookContext` subclass (removed) | `HookContextFactory.build_llm_context()` | Medium — restructure to factory |
| `NodeMcpHookContext` subclass (removed) | `HookContext` + `metadata` | Medium — move fields to metadata |
| `NodeLoopHookContext` subclass (removed) | `HookContext` + `metadata` | Medium — move fields to metadata |
