# Validation

This page documents what the current code validates and what it does not.

## Graph JSON version 2 validation (blocking)

Before anything is constructed, `build()` validates the spec with
`magic_agents.spec.validate_spec` and raises `GraphValidationError` listing
every error: unknown node type, unknown or invalid `data` field, edge to or
from a missing node or port, port type mismatch, unconnected required input,
more than one edge into a one-value input unless they are exclusive routes
(see [GRAPH_FORMAT_V2.md](GRAPH_FORMAT_V2.md#one-value-per-input)), duplicate ids, self-loops, named input
and model role errors. Codes and example messages are in
[GRAPH_FORMAT_V2.md](GRAPH_FORMAT_V2.md#validation). A version 1 graph is
migrated first; the errors version 1 did not block on are tolerated for it and
listed in its `GRAPH_FORMAT_V1_DEPRECATED` diagnostic. The checks below run
after that, on the internal graph.

## Build-time validation

`magic_agents.agt_flow.validate_graph()` currently checks:

1. exactly one `user_input` node
2. duplicate edges by `(source, target, sourceHandle, targetHandle)`
3. missing source/target nodes
4. self-loop edges
5. Fetch request templates (`FetchTemplateValidationError`)
6. Hook `function_template` code (`HookValidationError`)
7. edge `hooks.hook_node_id` must reference an existing `hook` node, with at most one enabled edge per Hook
8. lifecycle Hook bindings (`validate_lifecycle_hooks`)

Before it, `build()` also runs `require_valid_coordination()` (a malformed
`coordination` block raises) and `validate_skills_topology()`.

Invalid source/target edges and self-loops are also filtered before sorting/build continues.

That function is only the first layer.

## Broader contract validation chain

After the graph is instantiated as an `AgentFlowModel`, `run_all_validations()` runs a wider validation chain:

1. edge connectivity
2. source handle validation (`validate_edge_handles`) including legacy-handle rejection
3. target-handle validation (`validate_edge_target_handles`)
4. fan-in/cardinality validation (`validate_edge_fan_in_compatibility`)
5. conditional-specific validation

`build()` adds one more check to the same report: the port types of the authored edges (see below).

The resulting diagnostics are attached as a `GraphContractReport` on the built graph model.

The declared input handles, the port cardinalities and the dynamic handle prefixes these checks read come from the node registry ([NODE_REGISTRY.md](NODE_REGISTRY.md)); `magic_agents.util.handle_registry` exposes them under their old names.

### Target-handle validation

The code validates `edge.targetHandle` against the target node's declared input contract.

- unknown target handles usually surface as warnings in `shadow` / `warn` modes
- dynamic `handle-tool-definition-*` targets are allowed for tool wiring into `llm`
- `void` targets are treated specially
- stricter rejection behavior is declared for `strict` mode, but parts of that path are still deferred

### Fan-in / cardinality validation

Every input port declares `cardinality` `"one"` or `"many"`:

- a `many` port (llm `tools`/`skills`, loop `loop`, an unnamed `end`, `void`) accepts every edge
- a one-value port (every other port, every port family, a named `end`) with several incoming edges is accepted only when the edges are pairwise exclusive: guarded by different routes of one `conditional`, or by a node's outputs and its `error` output (`policy.on_error: "route"`), directly or downstream with no unrouted edge joining in (`magic_agents.util.branches`). Otherwise it is `CARDINALITY` (blocking in `validate_spec`, a diagnostic in the legacy `validate_edge_fan_in_compatibility`)

### Port-type check

Each port in the node registry has a type (`TEXT`, `JSON`, `MESSAGES`, `MODEL`, `TOOL`, ...). Before sorting, `build()` resolves both ends of every edge (after `data.handles` renames and the node's mode, for example `fetch` with `tool_mode`) and compares the types with `port_compatibility()`. An edge whose source type the target does not accept, for example a `text` output into an llm's `handle-client-provider` (`TEXT` into `MODEL`), gets a `PORT_TYPE_MISMATCH` warning naming the edge and both types. Only a version 1 graph built through the migration bridge can get here with a mismatch (in version 2 it is a blocking validation error), and the warning is always reported. Edges whose ends do not resolve to a declared port are not checked.

## Conditional validation

After node instantiation, `ConditionalEdgeValidator.validate()` checks conditional nodes for:

- missing edges for declared `output_handles`
- missing edge for `default_handle`
- undeclared outputs as warnings

These results are attached to the built graph and emitted by the executor.

## Validation modes (removed)

`build()` no longer reads `contract_config`: the version 1 migration drops it,
version 2 rejects it, and the contract report always runs in `warn` mode. The
former modes were:

- `off` — skip the contract validation chain (`run_all_validations`); the conditional-edge and source-handle checks still run in every mode
- `shadow` — compute diagnostics and attach the report, but do not surface them
- `warn` — compute diagnostics and surface them as warnings/log output (default)
- `strict` — declared on the model surface, but strict enforcement is still partially deferred in follow-up work

`strict_runtime` also exists on the config surface, but runtime delivery enforcement is currently deferred.

## Runtime handling of validation errors

The executors emit `_validation_errors` as `debug` events.

Only blocking errors abort execution immediately: `error_type` (or `type`) `GraphValidationError`, `HookValidationError` or `FetchTemplateValidationError`. Every other validation error, including `LegacyHandleRejected`, is reported as a `debug` event and the run continues.

Conditional routing validation issues do **not** automatically abort execution. They can still surface as runtime bypass/routing behavior.

Contract diagnostics are attached to `graph.contract_report`; they are not all treated as hard runtime blockers today.

## Actual cycle behavior

The build path calls `sort_edges()`, which uses `perform_topological_sort()` and falls back to insertion order on `NetworkXUnfeasible`. It does **not** hard-fail graphs that contain a cycle.

That means older claims like "all cycles abort execution" are stale.

### What you should rely on instead

- do not author arbitrary cycles
- use `loop` for supported iteration semantics
- treat non-loop cycle handling as a documented limitation, not a supported feature
