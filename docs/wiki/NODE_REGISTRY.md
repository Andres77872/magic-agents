# Node registry

Every node type has one `NodeDefinition` in `magic_agents.registry`. It says
what the node is (type, title, category), how it is built (config model and
runtime class) and which typed ports it has. The definition is declared at the
bottom of the node's own module (`magic_agents/node_system/Node*.py`; `mcp` is
in `magic_agents/node_system/__init__.py`) and registers when
`magic_agents.node_system` is imported.

Each port has two names. `name` is its name in graph JSON version 2 (short,
lower snake_case, unique per node, direction and mode): edges, the catalog and
error messages use it. `handle` is the name the node class uses internally
(and version 1 graphs used on edges); `build()` translates `name` to `handle`
at the boundary. See [GRAPH_FORMAT_V2.md](GRAPH_FORMAT_V2.md) for the table of
port names.

## What reads it

| Site | What it takes from the registry |
| --- | --- |
| `spec.validate_spec()` (run by `build()`) | Known types, the version 2 fields of `data` (`v2_fields()`, then the config model), the ports of each edge end in the node's current mode (`v2_port()`, including the ports `derive_ports` derives from the node's config), port type compatibility, `required` and `cardinality`. Every failure is a blocking `GraphValidationError` entry. |
| `spec.lower_spec()` (run by `build()`) | Each version 2 port name becomes the port's `handle` (`Port.resolve()`); the llm `tools` input becomes numbered slots of its internal tool family. |
| `spec.migrate_v1_to_v2()` | Version 1 handles (read through `data.handles` and `rename`) become port names; `field_aliases` collapse; `v1_only_fields` with no effect are dropped. |
| `agt_flow.create_node()` | The definition of the node's type builds the node: `data` is validated with the config model and the internal `data.handles` goes to the constructor. |
| `ModelAgentFlowTypesModel` | Its constants (`LLM`, `TOOL`, ...) are read from the registry: `constant_name` is the type in upper case unless the definition sets `constant` (`node_tool` uses `TOOL`). |
| `spec.tools` / `agt_flow._assign_tool_handles()` | Tool providers are the types with a `TOOL` output; the source handle is that output; generated slot names come from the llm's internal tool port family. |
| `util/handle_registry.py` | `CANONICAL_OUTPUT_HANDLES`, `CANONICAL_INPUT_HANDLES`, `PORT_CARDINALITY` and `DYNAMIC_HANDLE_PATTERNS` are read-only views computed from the declared ports (all modes); family prefixes, the derived `inner` ones included (`handle-inner-input-`, `handle-inner-output-`), are dynamic patterns. `get_port_cardinality()` also reads a built node's `collected_inputs` (an `inner` node's `TOOL` inputs: `many`, `collect`). |
| `util/lifecycle_hook_validation.py` | Which types a lifecycle Hook may target (`hook_target`), how a child call may target them (`child_call`), input renames (`Port.rename`), execution settings (`Port.setting`) and resources (`MODEL` inputs). |
| `build()` contract report | For a version 1 graph built through the bridge, a `PORT_TYPE_MISMATCH` warning for each edge whose source port type the target port does not accept (a version 2 graph with a mismatch does not build). |
| `catalog()` / `python -m magic_agents.registry` | The JSON catalog for editors and graph-designing agents. |

## A definition

```python
register_node(NodeDefinition(
    type='fetch',
    title='HTTP request',
    category='capabilities',
    node_class=NodeFetch,
    config_model=FetchNodeModel,
    inputs=(
        Port('handle-url', PortType.TEXT, 'URL for this run.', cardinality='one', rename=('url',)),
        ...
    ),
    outputs=(
        Port('handle_fetch_output', PortType.JSON, 'The response body.', rename=('output', 'response')),
    ),
    modes=(
        NodeMode('tool', field_truthy('tool_mode'), outputs=(
            Port('handle_fetch_output', PortType.TOOL, 'The request as a tool.', rename=('output', 'response')),
            ...
        )),
    ),
))
```

| Field | Meaning |
| --- | --- |
| `type`, `title`, `category`, `description` | Identity. Categories: `input_output`, `values`, `model`, `control`, `capabilities`, `context`, `composition`. |
| `node_class`, `config_model` | Runtime class (or `'module:Class'`) and the pydantic model of `data`. `config_model=None` (`void`): `data` is not read. |
| `factory(data, extra, context)` | Only for a constructor that does not take `data=<config model>` (`loop`, `conditional`, `inner`, `memory`, `skills`). `context.load_chat` and `context.node_deps()` carry the build arguments. |
| `inputs`, `outputs` | Ordered `Port`s. |
| `input_families`, `output_families` | `PortFamily`s: ports whose names the graph chooses (parser variables, conditional context inputs and routes, python_exec handler keys). A family with `internal=True` (the llm tool slots `handle-tool-*` behind its `tools` input) is how `build()` implements a port: version 2 graphs cannot name its members and the catalog does not list it. A family with `derived_from` (the `inner` node's `inputs` and `outputs`, `derived_from='flow'`) is not chosen by the graph: its members are the ports `derive_ports` derives from that config field; an edge to any other name is `UNKNOWN_PORT`. |
| `derive_ports(data, view)` | Optional. Ports that depend on the node's config beyond its modes: called with the node's `data` and the mode's `PortView`, it returns the node's `PortView`. `inner` uses it to turn its subgraph's named inputs and outputs into ports (`magic_agents.spec.subgraph.derive_inner_ports`, see [CUSTOM_NODES.md](CUSTOM_NODES.md)). |
| `modes` | `NodeMode(name, when, ...)`: a shape the node takes when its config matches a JSON condition (`field_equals`, `field_in`, `field_truthy`, `field_nonblank`, `all_of`, `any_of`, `not_`). The first matching mode replaces the port groups it declares. |
| `constant` | Name on `ModelAgentFlowTypesModel` when it is not `type.upper()`. |
| `hook_target`, `child_call` | Lifecycle Hooks: whether a Hook may target the node, and whether a child call may run it through its data inputs (`data`), never (`resource`), or only inside an Inner Flow (`orchestration`). |
| `field_aliases` | Version 1 field aliases, `{alias: version 2 field}` (`client`: `provider` → `engine`). The migrator collapses them; a version 2 graph may not use them. |
| `v1_only_fields` | Config-model fields a version 2 graph may not set: `build()` fills them, or they have no effect (user_input `value`, chat `message`, hook `hook_type`...). |
| `extra_data` | Whether `data.extra_data` (provider options) applies; only `client` and `llm` set it. |

Version 2 helpers on a definition: `ports_for(data)` (the `PortView` of the
node's current mode, after `derive_ports`), `v2_ports(data)` (the ports in the node's
current mode, without version 1 aliases and internal families),
`v2_port(name, direction, data)` (the port or family an edge end lands on),
`v2_fields()` and `v2_config_schema()` (the `data` fields a version 2 graph may set).

`Port` fields: `name` (version 2 name; derived from `rename` or `handle`
when omitted), `handle` (internal name), `port` (type), `type_field` (a config
field whose value is the port's type: a named input's `port`, a parser's
`port` for its `text` output), `v2` (`False`
for a declaration that only version 1 graphs use, such as an alias output), `required`,
`cardinality` (`'one'`: one value per run, several edges only from exclusive
routes; `'many'`: every edge; every built-in input declares one; `None` is
read as `'one'`), `merge_policy` (for `'many'`), `stream` (chunks go to the run's stream, not over
edges: an llm's `stream` as `content` events, its `reasoning_stream` as
`reasoning` events), `rename` (the `data.handles` keys the node reads, in order), `setting`
(the config field an input overrides at run time) and `alias_of` (another name
for an output; build reroutes it).

## Port types

| Type | Carries |
| --- | --- |
| `TEXT` | A string. A streaming output carries chunks whose text makes up the string. |
| `JSON` | Object, array, number, boolean, string or null. |
| `MESSAGES` | A chat history (`ModelChat` or role/content messages). |
| `MODEL` | A configured model client. |
| `TOOL` | A tool for an llm node. |
| `SKILL` | A catalog of embedded skills. |
| `SCHEMA` | A JSON Schema object (the llm's `schema` input: structured output). |
| `CONTEXT` | Retrieved fragments for a prompt (no built-in port yet). |
| `IMAGE`, `AUDIO`, `FILE` | Media references and file descriptors (`AUDIO` has no built-in port yet). |
| `ANY` | No restriction. |

`port_compatibility(source, target)` decides whether an output may feed an
input: the same type, or `ANY` on either side, is compatible. Different types
are compatible only through a coercion:

| Source → target | Coercion | Why |
| --- | --- | --- |
| `TEXT` → `JSON` | `parse` | Structured inputs parse a JSON string or keep the string. |
| `JSON` → `TEXT` | `stringify` | Text inputs turn a structured value into text. |
| `SCHEMA` → `JSON` | `subtype` | A JSON Schema is JSON. |
| `CONTEXT` → `TEXT` | `subtype` | Fragments are prompt text. |

A custom type string (for example `'VECTOR'`) connects only to itself and to
`ANY`. `port_type_diagnostics(nodes, edges)` runs the check on raw node and
edge dicts without building, so it also works on graphs with symbolic clients
and on each nested `inner` flow.

## Adding a node type

1. Write the node class (subclass `Node`) and, if it reads config, a pydantic
   model with `extra='forbid'`.
2. Register it next to the class:

   ```python
   register_node(NodeDefinition(
       type='upper', title='Upper case', category='values',
       node_class=NodeUpper, config_model=UpperNodeModel,
       inputs=(Port('handle_upper_input', PortType.TEXT, cardinality='one', name='input'),),
       outputs=(Port('handle_upper_output', PortType.TEXT, name='text'),),
   ))
   ```

   A built-in type goes in its `magic_agents/node_system/` module and is
   imported by `magic_agents/node_system/__init__.py`; code outside the package
   may register its own types before building graphs that use them.
3. Nothing else changes: `build()` accepts the type, `ModelAgentFlowTypesModel.UPPER`
   exists, the handle tables and lifecycle validation include its ports, and
   the catalog lists it. `tests/graph/test_node_registry.py` registers such a
   type and runs a graph through it.

Declare ports from what the node really reads and emits. The handle names must
match the attributes the node sets (`INPUT_*` / `OUTPUT_*`), because edge
validation also scans the built instance.

## Catalog

```sh
python -m magic_agents.registry            # indented JSON
python -m magic_agents.registry --compact  # one line
```

`catalog()` returns `catalog_version` (the document's shape, bumped when a
field changes meaning; `2` since ports are listed by their version 2 `name`;
`3` since every input port declares `cardinality` and `one` means one value
per run, several edges only from exclusive routes;
new node types, ports and fields, such as the llm's `schema`, `structured`, `reasoning`,
`reasoning_stream`, `structured_output` and `reasoning_budget_tokens`, the
`store` node (and its `entries` operation), the `end` node's `error` field
(mode `error`), the policy's `retry.statuses` and the parser's `port` field
(its `text` output's type comes from it through `type_field`), change the
content and `catalog_hash`, not the version),
`catalog_hash` (SHA-256 of the content), the port types, the coercions, the
categories and one entry per node type in category order, then by type, with
its ports, families, modes and config JSON Schema, all in version 2 terms:
internal handles, internal families, version 1 alias outputs and version 1
fields are not listed. A derived family is listed with `derived_from` (the
config field its ports come from) and `open: false`: an editor reads the
ports of such a node from the graph it holds (for `inner`, the subgraph's
`graph_interface`), not from the catalog.

## Still outside the registry

- `handle_registry.is_valid_source_handle()` / `is_valid_target_handle()` keep
  their `conditional` and `void` special cases. Deriving them from open port
  families would also change the answers for `parser` and `python_exec`.
- `_assign_tool_handles()` keeps its own `python_exec` rule (skip when
  `tool_mode` is `false`, or when `code` is set and `tool_mode` is not `true`),
  which is stricter than the node's runtime mode rule.
- `build()` still names `user_input`, `chat`, `llm`, `end`, `memory` and `void`
  where it injects the message, history, END edges, dependencies and the sink.
- Lifecycle validation keeps the rule that a Hook may not control a
  `node_tool` (client-executed) tool slot of an llm node.
