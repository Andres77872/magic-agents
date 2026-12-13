# Graph validation

## Before building

`magic_agents.spec.validate_spec(spec)` collects issues for a graph and
its embedded flows. Pass `graphs` to load references. Provide `inputs` and
`clients` to check a concrete invocation. The same validation runs inside
`build()`, which raises `GraphValidationError` with the complete `errors`
list. [Graph JSON version 2](GRAPH_FORMAT_V2.md#validation) lists the error
codes. Graph authors cannot change validation policy.

| Check | What to fix |
| --- | --- |
| `SCHEMA_VERSION` | The root and every child need integer `schema_version` 2. |
| `GRAPH_INVALID` | Supply top-level arrays for `nodes` and `edges`. |
| `UNKNOWN_DATA_FIELD` | Check the node's [configuration fields](../JSON_CONTRACT.md#node-fields) and put editor state in `ui`. |
| `UNKNOWN_PORT` | Name the output and input explicitly, using the active mode of each node. |
| `REQUIRED_INPUT` | Wire a required value, for example a Client to `llm.client` or a list to `loop.list`. |
| `PORT_TYPE_MISMATCH` | Choose compatible ports or transform the value before sending it. |
| `CARDINALITY` | A single-value input may collect several routes only when they are mutually exclusive. |

A definition may be an incomplete draft. `require_graph_format(spec)`
checks the document shape recursively for draft storage and interface
discovery. It allows disconnected ports. Use `validate_spec` for a complete
graph and `build` before running it.

## Runtime checks

After lowering, the runtime checks actual node instances, connections,
conditional output declarations, hook bindings and fan-in. Execution
diagnostics are available on `graph.contract_report`, with error and
warning lists returned by `get_contract_errors()` and
`get_contract_warnings()`. Build-time checks also protect runtime-specific
settings such as Skills topology, environment references and coordination.
A runtime error may occur even when the authored structure is correct.

Use a [Loop](../nodes/loop.md) to express iteration. Arbitrary cycles have
no guaranteed execution order. Self-loops fail validation.
