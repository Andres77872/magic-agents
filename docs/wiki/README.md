# Wiki guides

This section explains how Magic Agents is built and how it executes.

## Core guides

- [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) — mental model and repository scope
- [ARCHITECTURE.md](ARCHITECTURE.md) — build pipeline and major runtime components
- [EXECUTION_MODEL.md](EXECUTION_MODEL.md) — reactive executor, loops, conditionals, streaming
- [GRAPH_FORMAT_V2.md](GRAPH_FORMAT_V2.md) — graph JSON version 2: shape, port names, validation, inputs, visibility, model roles, migration
- [CUSTOM_NODES.md](CUSTOM_NODES.md) — custom nodes (`inner` by reference, derived ports, as tools) and the standard library in `library/`
- [GRAPH_FORMAT.md](GRAPH_FORMAT.md) — graph JSON version 1 structure and concrete examples
- [MCP_INTEGRATION.md](MCP_INTEGRATION.md) — MCP node flow, runtime constraints, bundle handoff
- [USAGE_GUIDE.md](USAGE_GUIDE.md) — practical authoring patterns
- [NODE_REFERENCE.md](NODE_REFERENCE.md) — index of all built-in nodes
- [HANDLES_AND_ROUTING.md](HANDLES_AND_ROUTING.md) — handle protocol and routing rules
- [NODE_REGISTRY.md](NODE_REGISTRY.md) — node definitions, port types, adding a node type, the catalog
- [NODE_POLICY.md](NODE_POLICY.md) — `data.policy` on any node: timeout, retry, and what a failure does (fail, skip, route, fallback)
- [RESUMABLE_RUNS.md](RESUMABLE_RUNS.md) — interrupts, tool approval, and continuing a recorded run with answers
- [RUN_EVENTS.md](RUN_EVENTS.md) — every event `run_agent()` yields, the opt-in `run.*` / `node.*` lifecycle events, their JSON Schema and serializer
- [DEBUG_SYSTEM.md](DEBUG_SYSTEM.md) — debug events, presets, payloads
- [VALIDATION.md](VALIDATION.md) — build-time and runtime validation behavior
- [TASK_SUBAGENTS.md](TASK_SUBAGENTS.md) — current task-subagent integration
- [DEVELOPMENT.md](DEVELOPMENT.md) — contributor-facing doc map

## Related sections

- [../nodes/README.md](../nodes/README.md)
- [../hooks/README.md](../hooks/README.md)
- [../JSON_CONTRACT.md](../JSON_CONTRACT.md)
- [../external/README.md](../external/README.md)
- [../../tests/fixtures/graphs/](../../tests/fixtures/graphs/) — complete graph JSON (version 2) used by the tests; `v1/` keeps their version 1 originals for the build() bridge
- [../../library/](../../library/) — the standard library of custom nodes and examples that use them

## Compatibility notes

Legacy wiki filenames still exist as short redirect pages so older links do not break.
