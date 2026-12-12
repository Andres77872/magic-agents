# Graph JSON version 2

`build()` works on graph JSON version 2. A graph without `schema_version`
(version 1) still builds: `build()` converts it with `migrate_v1_to_v2` first
and adds one `GRAPH_FORMAT_V1_DEPRECATED` diagnostic to the contract report
(see [Version 1 graphs](#version-1-graphs)).

The code is in `magic_agents/spec/`: `validate_spec`, `migrate_v1_to_v2`,
`graph_interface`, `ClientBinding`, `lower_spec` (version 2 to the
internal form the node classes read), and the custom node pieces: `refs`
(`DirectoryGraphResolver`, `MappingGraphResolver`, `prefetch_graphs`) and
`subgraph` (an `inner` node's derived ports and tool). Custom nodes and the
standard library: [CUSTOM_NODES.md](CUSTOM_NODES.md).

## Top level

```json
{"schema_version": 2, "nodes": [...], "edges": [...]}
```

| Key | Meaning |
| --- | --- |
| `schema_version` | Required, `2`. |
| `nodes`, `edges` | Required lists. |
| `type` | Graph type (`chat` by default). |
| `timeout` | Seconds a node may wait for its inputs. Without it, `build()` uses the sum of the bound llm timeouts of the graph and its inner flows (at least 1). |
| `persistence_enabled`, `debug`, `debug_config`, `coordination` | Runtime settings, as before. |
| `hooks` | A Python `FlowHooks` object a caller passes; JSON cannot express it. |
| `metadata`, `ui` | Opaque. The runtime never reads them. |

Any other key is an error. `contract_config` is gone: validation is strict and
blocking; there are no modes.

## Nodes

```json
{"id": "agent", "type": "llm", "data": {"temperature": 0.3}, "ui": {"position": {"x": 0, "y": 0}}}
```

A node has `id`, `type`, `data` and `ui`, nothing else. `ui` is opaque editor
state (position, size, custom name, collapsed state...). `data` is validated
against the type's config model and unknown fields are rejected, including:

- version 1 aliases (table below);
- `handles` (ports have fixed names) and `position`;
- editor fields (`customName`, `isCollapsed`, `debugInfo`, `metadata`, parser
  and conditional `inputs`, llm `toolInputs`...): they belong in `ui`;
- fields with no effect: hook `hook_type`; user_input `images`, `template` and
  `value`; chat `message` and `memory`; `extra_data` outside `client` and `llm`.

`end` and `void` nodes read no data, except `end`'s `output` (a named output).

One name per field:

| Node | Field | Version 1 aliases (rejected in version 2) |
| --- | --- | --- |
| `text` | `text` | `content` |
| `parser` | `text` | `content`, `template` |
| `user_input` | `text` | `content`, `message` |
| `client` | `engine` | `provider` |
| `client` | `model` | `model_name` |
| `client` | `api_info` | `config`, `credentials` |
| `fetch` | `url`, `params`, `data`, `json_data` | `endpoint`, `query`, `body`, `json_body` |
| `llm` | `max_tokens`, `json_output` | `max_output_tokens`, `json_mode` |
| `send_message` | `message`, `json_extras` | `content`, `extras` |
| `inner` | `flow` | `magic_flow`, `graph`, `subgraph` |

`inner` (a custom node) has its subgraph inline (`data.flow`) or by
reference (`data.ref`, optional `data.revision`), exactly one of them; the
subgraph is itself a version 2 graph and every rule on this page applies to
it. See [Custom nodes](#custom-nodes-inner).

## Edges

```json
{"id": "e1", "source": "in", "sourceHandle": "message", "target": "agent", "targetHandle": "message"}
```

An edge has `id`, `source`, `target`, `sourceHandle`, `targetHandle`, `hooks`
(an edge hook binding) and `ui`. Both handles are required and are port names
from the table below.

## Ports

Every port has one short lower snake_case name, unique per node, direction and
mode. The registry declares them (`Port.name`) and the catalog lists only
these names (`python -m magic_agents.registry`). Families (in italics) are
ports whose names the graph chooses: parser template variables, conditional
context inputs and routes, python_exec handler inputs. An `inner` node's
families are derived instead: its ports are its subgraph's named inputs and
outputs (see [Custom nodes](#custom-nodes-inner)).

| Type | Mode | Inputs | Outputs |
| --- | --- | --- | --- |
| `chat` | default | `system` (TEXT), `message` (TEXT), `messages` (MESSAGES), `files` (FILE), `images` (IMAGE) | `chat` (MESSAGES) |
| `client` | default | `model` (TEXT), `engine` (TEXT) | `client` (MODEL) |
| `codex` | default | `input` (TEXT) | `output` (TEXT) |
| `conditional` | default | `input` (ANY), `client` (MODEL), *context* (ANY) | *routes* (JSON) |
| `constant` | default | — | `value` (TEXT) |
| `constant` | `number_or_bool` | same | `value` (JSON) |
| `end` | default | `input` (ANY, many; one value for a named end) | `end` (TEXT) |
| `end` | `error` (`data.error` true) | `input` (JSON, many): the failure `{code, message, type?, retryable?, details?}` | `end` (TEXT) |
| `fetch` | default | `url` (TEXT), `method` (TEXT), `data` (JSON), `json_data` (JSON), `headers` (JSON), `binary` (JSON), `files` (JSON), `input` (ANY) | `response` (JSON) |
| `fetch` | `tool` | same | `tool` (TOOL) |
| `hook` | default | `context` (ANY) | `user`, `debug`, `feedback`, `child_call` (ANY) |
| `inner` | default | *the subgraph's named inputs* (derived); `input` (ANY, required), `extras` (JSON) for a subgraph with a chat input or no named input; `history` (MESSAGES, context) for a subgraph with a chat input or a chat node | *the subgraph's named outputs* (derived), `stream` (TEXT, stream), `content` (TEXT), `extras` (JSON), `reasoning_stream` (TEXT, stream) |
| `inner` | `tool` | same | `tool` (TOOL) |
| `llm` | default | `client` (MODEL, required), `chat` (MESSAGES), `system` (TEXT), `message` (TEXT), `tools` (TOOL, many), `skills` (SKILL, many), `temperature`, `top_p`, `max_tokens` (JSON), `reasoning_effort` (TEXT), `stream`, `iterate`, `json_output` (JSON), `schema` (SCHEMA) | `stream` (TEXT, stream), `content` (TEXT), `tool_calls` (JSON), `structured` (JSON), `reasoning` (TEXT), `reasoning_stream` (TEXT, stream) |
| `llm` | `json_output` | same | same, with `content` (JSON) |
| `loop` | default | `list` (JSON, required), `loop` (ANY, many), `max_iterations` (JSON), `delay` (JSON) | `item` (ANY), `end` (JSON) |
| `loop` | `until` (`data.until` set) | `start` (ANY, required), `loop` (ANY, many), `max_iterations` (JSON), `delay` (JSON) | same |
| `mcp` | default | — | `tool` (TOOL) |
| `memory` | default | `input` (TEXT), `client` (MODEL) | `output` (TEXT) |
| `node_tool` | default | — | `tool` (TOOL) |
| `parser` | default | *variables* (ANY) | `text` (TEXT; JSON with `data.port: "JSON"`, the value the template renders) |
| `python_exec` | default | `safety_mode` (TEXT), `timeout` (JSON), `max_output_chars` (JSON) | `tool` (TOOL) |
| `python_exec` | `code` | *handler* (ANY) | `result` (ANY) |
| `send_message` | default | `extra` (JSON) | `message` (TEXT), `stream` (TEXT, stream) |
| `skills` | default | — | `skills` (SKILL) |
| `store` | default (`get`) | `key` (TEXT, required) | `value` (ANY), `missing` (TEXT) |
| `store` | `put` | `key` (TEXT, required), `value` (ANY, required) | `key` (TEXT) |
| `store` | `delete` | `key` (TEXT, required) | `deleted` (JSON) |
| `store` | `list` | `prefix` (TEXT) | `keys` (JSON) |
| `store` | `entries` | `prefix` (TEXT) | `entries` (JSON: `{key: value}`) |
| `text` | default | `input` (ANY) | `text` (TEXT) |
| `unique_id` | default | `input` (ANY) | `id` (TEXT) |
| `user_input` | default | — | `message` (TEXT), `files` (FILE), `images` (IMAGE), `extras` (JSON), `history` (MESSAGES) |
| `user_input` | `named` | — | `value` (type from `data.port`) |
| `void` | default | `input` (ANY, many) | — |

The llm has one `tools` input (cardinality many): connect every tool provider
(`node_tool`, `fetch` in tool mode, `python_exec`, `inner` in tool mode,
`mcp`, a TOOL named input) to it. `build()` numbers the internal tool slots in
edge order. The node classes still use the long internal handle names
(`handle-tool-definition-0`, `handle_user_message`...); `build()` translates at
the boundary and nothing an author sees uses them.

A *context* input (the catalog marks it `"context": true`) never makes its
node run on its own: when the route of every other input of the node was not
taken (they were all bypassed), the node is bypassed although the context
input delivered. Today only the `inner` node's `history` is one.

### One value per input

Every input port declares its cardinality (the catalog's `cardinality`):
`many` takes every edge into it (the llm's `tools` and `skills`, the loop's
`loop`, an unnamed `end` or `void`, which join what arrives); `one` takes one
value per run. So does every port of a family (parser variables, conditional
context inputs, python_exec handler keys, an inner node's derived inputs) and
a named `end`. Several edges into a one-value input are valid only when at
most one of them can deliver in a run: they come from different routes of one
`conditional` (directly, or downstream of them with no unrouted edge joining
in), or from a node's outputs and its `error` output (`policy.on_error:
"route"`). Otherwise `validate_spec` reports `CARDINALITY`. This is how
branches converge: each branch feeds the same port and only the taken one
delivers.

### Outputs a node completes without

A node can complete without delivering on some outputs (an llm that called no
tool delivers no `tool_calls`; a conditional delivers only the route it took).
When it completes, the edges of the outputs it did not deliver are bypassed,
like a route not taken: a consumer runs with what did arrive, or is skipped
(`not_ready`) when nothing did. It never waits for the graph timeout. See
[EXECUTION_MODEL.md](EXECUTION_MODEL.md).

### The conversation

`build(..., history_messages=[...])` is the conversation before this turn. It
reaches a model only by a wire:

- the chat input (the `user_input` node without `data.input`) emits it on
  `history` (MESSAGES). Wire it to an llm's `chat` input; the llm sends those
  messages, then its `message`. `chat` takes a chat node's output or such a
  list (any MESSAGES source: a named MESSAGES input works too). The llm's own
  `max_messages` and `max_input_tokens` bound the request, applied by
  magic-llm's `ModelChat` when it is sent (whole turns; the llm's `message`
  counts as the current turn); there is no default window. Without the wire the
  llm has no conversation.
- a chat node takes it as its base (slot 1), then adds its own inputs.
- a subgraph gets one only on its inner node's `history` input: the child's chat
  input emits it on `history` and the child's chat nodes take it as their base.
  Not wired, the child has none (never the parent run's). In tool mode a wired
  `history` is fixed for every call.

An llm with nothing to answer fails at once (`LLM_INPUT_MISSING`, a node
failure): its prompt has a system prompt or a conversation but does not end
with a user message or tool results. A chat input that is not a conversation
(not a ModelChat nor a list of message objects) is `LLM_CHAT_INVALID`. No
message, no system prompt and nothing to continue (the route feeding it was not
taken, or the message is empty) is not an error: no request, `content` is `''`.

`build()` refuses two runs that could not answer, before anything runs
(`GraphValidationError`):

| Code | When |
| --- | --- |
| `HISTORY_NOT_CONNECTED` | The history ends with tool results (a caller-run tool continuation) and no node takes the conversation: no chat node and no edge from the chat input's `history`. |
| `MESSAGE_NOT_GIVEN` | `message` is None, the chat input has no `text`, its `message` is wired to an llm's `message`, and the history is not a tool continuation. |
| `STORE_UNBOUND` | The graph (or a subgraph) has a `store` node and `build()` got no key-value store backend: pass `build(..., store=backend)` ([../nodes/store.md](../nodes/store.md)). |

## Validation

`build()` validates the whole spec before constructing anything and raises
`GraphValidationError` listing every error together (`exc.errors` is a list of
dicts with `code`, `message`, `path` and the offending ids). `validate_spec(spec)`
returns the same list without building; pass `inputs=` and `clients=` to
include the input and binding checks, and `graphs=` (the resolver `build()`
takes) to load and check `inner` references. Errors in an inner flow are
prefixed with its path; errors in a graph loaded by reference also name it
(`In inner flow 'check' (saved graph 'judge'): ...`).

| Code | Example message |
| --- | --- |
| `SCHEMA_VERSION` | The graph must declare schema_version 2, got 3. |
| `UNKNOWN_GRAPH_FIELD` | Unknown graph field 'contract_config'; strict validation is the only mode. |
| `UNKNOWN_NODE_FIELD` / `UNKNOWN_EDGE_FIELD` | Node 'say' (text) has unknown field 'position'; a node has id, type, data and ui (editor state goes in 'ui'). |
| `DUPLICATE_NODE_ID` / `DUPLICATE_EDGE_ID` | Node id 'say' is used by 2 nodes. |
| `UNKNOWN_NODE_TYPE` | Node 'odd' has unknown type 'teleporter'; known types: chat, client, ... |
| `UNKNOWN_DATA_FIELD` | Node 'say' (text) has unknown data field 'content'; it is a version 1 alias, use 'text'. |
| `INVALID_DATA` | Node 'sub' (inner) has invalid data: flow: Input should be a valid dictionary. (values are never echoed) |
| `EDGE_UNKNOWN_NODE` | Edge 'e1' starts at node 'ghost', which does not exist. |
| `SELF_LOOP` | Edge 'loop' starts and ends at node 'say'; a node cannot feed itself. |
| `UNKNOWN_PORT` | Edge 'e3' ends at input port 'handle_flow_input' of void node 'sink', which it does not have; its input ports are: input. |
| `PORT_TYPE_MISMATCH` | Edge 'bad' connects text 'say' output 'text' (TEXT) to llm 'llm' input 'client' (MODEL); a MODEL input does not accept TEXT. |
| `REQUIRED_INPUT` | llm node 'llm' needs its input port 'client' (MODEL) connected. Also an llm using structured output with no schema: llm node 'llm' needs its input port 'schema' (SCHEMA) connected: structured_output has no schema. (or: its output 'structured' is connected and there is no schema in data.) Also an until loop with no bound: loop node 'poll' needs its input port 'max_iterations' (JSON) connected or data.max_iterations: an until loop must say how many times it may run. |
| `CARDINALITY` | Input port 'input' of text node 'say' takes one value, but 2 edges connect to it (e1, e3) and e1 and e3 can both deliver in one run; several edges into a one-value input must come from different routes of one conditional (or from a node's outputs and its error output). |
| `MCP_SERVER_COUNT` | Node 'tools' (mcp) lists 2 servers; an mcp node connects to exactly one server: use one mcp node per server. |
| `OUTPUT_DUPLICATE` / `INPUT_DUPLICATE` | Two `end` nodes name one output / two `user_input` nodes declare one input. |
| `INPUT_MISSING` | Required input 'topic' (TEXT, node 'topic') was not passed; pass it as build(..., inputs={'topic': ...}). |
| `INPUT_UNKNOWN` | Input 'tone' is not declared by the graph; its inputs are: settings, topic. |
| `INPUT_SHAPE` | Input 'topic' (TEXT, node 'topic') must be a string, got int. |
| `CLIENT_ROLE_UNBOUND` | Model role 'writer' (client node 'model') has no binding; pass it as build(..., clients={'writer': {'engine': ..., 'model': ...}}). |
| `CLIENT_BINDING_INVALID` | The binding of model role 'writer' is invalid: model: Field required. |
| `POLICY_UNSUPPORTED` | Node 'loop' (loop) cannot take a policy: it runs other nodes; give the policy to the nodes it runs. ([NODE_POLICY.md](NODE_POLICY.md)) |
| `POLICY_FALLBACK_PORT` | The policy fallback of node 'get' (fetch) names output 'nope', which does not exist; its output ports are: response. |
| `LOOP_BODY_OVERLAP` | The bodies of loop nodes 'rows' and 'cells' overlap, and neither loop is inside the other's body: a node runs once per item of a loop only when its loops nest. (The error's `node_ids` lists both loops.) |
| `CHAT_BUDGET_CONFLICT` | Chat node 'chat' feeds llm nodes whose roles set different conversation budgets (...); give each llm its own chat node. |
| `INNER_FLOW_MISSING` | Inner node 'sub' has no subgraph; set 'flow' (an embedded graph) or 'ref' (the id of a saved graph). (`flow` and `ref` together: `INVALID_DATA`.) |
| `INNER_PORT_NAME` / `INNER_PORT_CONFLICT` | A named input or output of the subgraph cannot be a port of the inner node: its name is not lower snake_case, or it is named like a generic port (`input`/`extras`/`history` while those exist, `stream`, `reasoning_stream`). |
| `REF_UNRESOLVED` | Inner node 'check' references saved graph 'judge', but no graph resolver was given; pass build(..., graphs=resolver), a callable (ref, revision) -> graph. |
| `REF_NOT_FOUND` / `REF_RESOLVE_FAILED` / `REF_INVALID` | The resolver has no such graph (it raised `LookupError` or returned None) / raised another exception or returned an awaitable / returned something that is not a graph object. |
| `REF_CYCLE` | In inner flow 'x > y': Inner node 'y' references saved graph 'a', which is already being loaded: the references form a cycle (a > b > a). (The error's `cycle` lists the ids.) |

Port compatibility is the registry's `port_compatibility` (same type, `ANY`,
or a declared coercion such as TEXT → JSON).

## Interface: inputs and outputs are nodes

```python
graph_interface(spec, graphs=None)
# {"schema_version": 2,
#  "inputs": [{"name": "topic", "port": "TEXT", "required": true, "node_id": "topic",
#              "description": "What to write about."}, ...],
#  "chat_input": {"node_ids": ["in"], "ports": ["message", "files", "images", "extras", "history"]},
#  "outputs": [{"name": "reply", "port": "TEXT", "node_id": "out"}],
#  "streams": [{"node": "agent", "type": "llm", "port": "stream", "event": "content"}],
#  "client_roles": [{"role": "assistant", "nodes": ["model"]}],
#  "refs": [{"ref": "judge", "revision": null, "nodes": ["check"]}]}
```

- `inputs[].description` is the input's `data.description` (omitted when unset).
- `outputs[].port` is the type of what feeds that `end` node: the source port's type when every edge into it has the same one, else `ANY`.
- `streams` lists what reaches the caller's event stream besides outputs:
  every streaming output (`llm` `stream` / `reasoning_stream`, `send_message`
  `stream`) of the graph's own nodes, and of an `inner` node's subgraph only
  when that node's `stream` / `reasoning_stream` is connected or it sets
  `forward_streams` (`node` is then the path `inner id/child id`).
- `refs` lists the `inner` references (`nodes` are node paths). With
  `graphs=` the references are loaded: `refs` and `client_roles` then include
  those of the loaded graphs, transitively (`nodes` as paths into them).

- **Chat input.** A `user_input` node without `data.input` is the chat input:
  `build(spec, message=..., images=..., files=..., extras=...)` feeds its
  `message`, `images`, `files` and `extras` ports as before.
- **Named inputs.** `{"type": "user_input", "data": {"input": "topic", "port": "TEXT", "required": true, "default": ..., "description": "..."}}`
  declares an input. It emits the caller's value on its `value` port, typed
  as declared. `required` defaults to true unless a `default` is given;
  `"required": false` without a default emits null. `description` says what
  the input is for (editors show it; a custom node used as a tool uses it as
  the parameter's description). Pass values with `build(spec, inputs={"topic": "cats"})`.

  | Port | Value |
  | --- | --- |
  | `TEXT`, `CONTEXT` | a string |
  | `JSON` | any JSON value |
  | `SCHEMA` | a JSON object |
  | `MESSAGES` | a list of messages with a `role` (or a ModelChat) |
  | `TOOL` | a list of function tool definitions (`{"type": "function", "function": {...}}`; only `function.name` is required, `description`, `parameters` and `strict` are optional and passed through, see [tool.md](../nodes/tool.md#data-contract)); connect it to an llm's `tools`. They are schema-only, like `node_tool`: the llm returns their calls on `tool_calls`. In a graph used as a custom node the parent connects any number of tool providers instead (executed or schema-only), passed as they are. |
  | `IMAGE`, `FILE` | a list |
  | `ANY`, `AUDIO`, `SKILL`, custom | anything |

  A `MODEL` named input takes a client node's output; it exists for a graph
  used as a custom node (the parent connects a client to that port).
  `build(inputs=...)` cannot pass one (`INPUT_MISSING` when it is required,
  `INPUT_SHAPE` when passed) and it cannot have a default (`INVALID_DATA`).
  In a graph used as a custom node every named input is a port of the
  `inner` node, so an input inside an inner flow needs no default.

  Input values are data. `{{env.NAME}}` in a value passed with
  `build(inputs=...)`, or in the chat input's `message`, `extras` or
  `history`, is not resolved: it reaches the graph as that text.
  Placeholders are resolved only in connection settings (a client's
  `api_info` and `extra_data`, a fetch node's own request fields, MCP server
  settings).

  A named input's `default` is written by the graph, so an `{{env.NAME}}` in
  it (a TEXT default, or a string inside a JSON default) is an **env
  reference**: everywhere it is the text the graph wrote (prompts,
  templates, outputs, run records), and it is resolved only when it reaches,
  unchanged, a fetch request field on an input port (`url`, `headers`,
  `data`, `json_data`), a connection setting. This is how a custom node such
  as `web_search` or `http_request` takes a key: the parent graph's named
  input with `"default": {"X-API-KEY": "{{env.SERPER_API_KEY}}"}` wired to
  its `headers`. A value changed on the way (rendered by a `parser`, built
  by `python_exec`) is plain text again, and so is a value passed with
  `build(inputs=...)`. A reserved name fails the fetch (`TemplateError`).
- **Outputs.** `{"type": "end", "data": {"output": "reply"}}` names an output.
- **Visibility.** What a caller of `run_agent` sees: see [Visibility](#visibility).

## Visibility

What a run shows its caller, by output kind:

| Output | Visible to the caller |
| --- | --- |
| A named output (`end` with `data.output`) | Always: the value that reached that `end` (`graph.nodes[id].inputs`); `graph_interface` lists it. |
| An `llm` `stream` (`content` events), `reasoning_stream` (`reasoning` events), `send_message` `stream` | Always for the graph's own nodes, connected or not. |
| The same streams inside an `inner` node's subgraph | Only when that `inner` node's `stream` (content) or `reasoning_stream` (reasoning) output is connected, or it sets `forward_streams: true`. The usage of a hidden provider response is still reported, as a `TOOL_USAGE` debug event. |
| An `inner` node in tool mode | Never streams: the model gets the result; usage is reported as `TOOL_USAGE`. |
| Debug events (`debug`, `SUBGRAPH_START`/`SUBGRAPH_END`, errors) | Always, by the debug settings. |

An edge from a streaming output (`llm.stream`, `inner.stream`, ...) delivers
the whole streamed text to its target when the stream ends; the chunks still
go to the run.

## Custom nodes (`inner`)

An `inner` node runs a subgraph: embedded (`data.flow`) or a saved graph
loaded by reference (`data.ref`, `data.revision`) through
`build(spec, graphs=resolver)`. Its ports are the subgraph's interface: one
input per named input, one output per named output (plus the generic ports).
In tool mode the tool's name, description and parameters are derived from the
subgraph (its `metadata` and named inputs) unless given. Details:
[../nodes/inner.md](../nodes/inner.md) and [CUSTOM_NODES.md](CUSTOM_NODES.md).

## Model roles

```json
{"id": "model", "type": "client", "data": {"ref": "assistant"}}
```

```python
build(spec, message="hi", clients={"assistant": {
    "engine": "openai", "model": "gpt-x",
    "api_info": {"api_key": "{{env.OPENAI_API_KEY}}", "base_url": "https://api.example.com/v1"},
    "max_tokens": 2000, "temperature": 0.3, "timeout": 60,
    "max_messages": 40, "max_input_tokens": 100000, "truncation_strategy": "token_budget",
}})
```

A binding (`magic_agents.spec.ClientBinding`) carries:

| Fields | Applied to |
| --- | --- |
| `engine`, `model` (required), `api_info`, `endpoint`, `extra_data` | the client the role becomes |
| `max_tokens`, `temperature`, `top_p`, `reasoning_effort`, `timeout` (seconds per provider request), `request_options` | every llm whose `client` input that client feeds |
| `max_messages`, `max_input_tokens`, `truncation_strategy` | every chat node feeding those llms (and the llm's own window when it has no chat) |

A field the binding sets wins over the graph's value (`null` removes it); a
field it leaves out keeps the graph's. A chat node that feeds llms of roles
with different budgets is an error. A missing binding is an error naming the
role. Concrete clients (`{"engine": ..., "model": ..., "api_info": ...}`) are
still allowed. Roles inside inner flows use the same `clients` mapping.

## Complete example: an agent loop with tools

The four-node loop (chat input, client by role, llm, end) with a fetch tool,
an MCP server and a client-side `node_tool` connected to `tools`:

```json
{
  "schema_version": 2,
  "nodes": [
    {"id": "in", "type": "user_input", "ui": {"position": {"x": 0, "y": 120}}},
    {"id": "model", "type": "client", "data": {"ref": "assistant"}},
    {"id": "search", "type": "fetch", "data": {
      "tool_mode": true,
      "tool_name": "search_web",
      "tool_description": "Search the web and return the top results as JSON.",
      "tool_parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
      "method": "POST",
      "url": "https://google.serper.dev/search",
      "headers": {"X-API-KEY": "{{env.SERPER_API_KEY}}", "Content-Type": "application/json"},
      "json_data": "{\"q\": \"{{query}}\", \"num\": 5}"
    }},
    {"id": "docs", "type": "mcp", "data": {"servers": [
      {"transport": "http", "url": "https://mcp.example.com/mcp"}
    ]}},
    {"id": "handoff", "type": "node_tool", "data": {"tool": {
      "type": "function",
      "function": {
        "name": "handoff_to_human",
        "description": "Ask the caller's application to hand the conversation to a person.",
        "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}
      }
    }}},
    {"id": "agent", "type": "llm", "data": {"iterate": true}},
    {"id": "out", "type": "end", "data": {"output": "reply"}}
  ],
  "edges": [
    {"id": "ask", "source": "in", "sourceHandle": "message", "target": "agent", "targetHandle": "message"},
    {"id": "use-model", "source": "model", "sourceHandle": "client", "target": "agent", "targetHandle": "client"},
    {"id": "tool-search", "source": "search", "sourceHandle": "tool", "target": "agent", "targetHandle": "tools"},
    {"id": "tool-docs", "source": "docs", "sourceHandle": "tool", "target": "agent", "targetHandle": "tools"},
    {"id": "tool-handoff", "source": "handoff", "sourceHandle": "tool", "target": "agent", "targetHandle": "tools"},
    {"id": "answer", "source": "agent", "sourceHandle": "content", "target": "out", "targetHandle": "input"}
  ]
}
```

```python
graph = build(spec, message="What changed in the docs this week?",
              clients={"assistant": {"engine": "openai", "model": "gpt-x",
                                     "api_info": {"api_key": "{{env.OPENAI_API_KEY}}"},
                                     "timeout": 60, "max_tokens": 2000}})
```

`node_tool` (and a TOOL named input) is schema-only: the caller runs it.
`fetch` and `mcp` are executed by the runtime. The agent loop runs the
executed calls; when the model calls `handoff_to_human` the run ends at that
turn and the llm's `tool_calls` output carries the pending call and the
`messages` the caller adds to its history before its `role: tool` result (the
assistant turns of the run and the results of the calls already executed). The
caller continues by running the graph again with that history. History reaches an
llm only by a wire to its `chat` input (the chat input's `history`, or a chat
node), so a graph that continues wires one
(`library/examples/handoff_continuation.json`); without it the continuation is
`HISTORY_NOT_CONNECTED`. See
[docs/nodes/llm.md](../nodes/llm.md#caller-run-tools-schema-only).

## Version 1 graphs

`migrate_v1_to_v2(spec)` is a pure function (the input is not modified, and
migrating a version 2 graph returns an unchanged copy). It changes a graph's
shape, never what it does:

1. A `{"content": {...}}` wrapper is flattened (outer keys win).
2. `schema_version: 2` is added; `contract_config` and a JSON `hooks` object are dropped.
3. Other graph keys the runtime never read (`name`, `version`...) move to `metadata`.
4. `note` and `section` nodes and their edges move to the graph's `ui`.
5. Node keys other than `id`/`type`/`data` (`position`, `width`, `selected`...) and
   editor fields kept in `data` move to the node's `ui`; so does all `end`/`void` data.
6. Aliases collapse into the version 2 name, with the precedence the config
   models applied (the first value that is not null).
7. Fields with no effect are dropped (hook `hook_type`, user_input `template`
   and `images`, chat `message`, `extra_data` outside client/llm, an edge
   hook's `hook_type`); chat `memory.max_input_tokens` becomes `max_input_tokens`
   when that is unset. llm `iterate` stays.
8. Memory entries lose `id`, `source_id` and `created_at` (generated); codex
   entries without a trigger or content move to `ui.codex_drafts`.
9. `{"client_binding": "<role>"}` becomes `{"ref": "<role>"}`.
10. Edge handles become port names, read through `data.handles` renames (which
    move to `ui.handles`) and the node's mode. Tool edges into an llm
    (`handle-tool-<n>` slots, or no targetHandle) become `tool` → `tools`, in
    the order version 1 gave the provider. Any handle into a `void` becomes
    `input`. Names the graph chooses stay as written.
11. Other edge keys (`_comment`, styling...) move to the edge's `ui`.
12. Inner flows are migrated the same way (into `data.flow`). An `inner` node
    not in tool mode gets `forward_streams: true`, so its subgraph's streams
    reach the run as they did in version 1.
13. Version 1 gave every llm without a chat input the run's history, and every
    subgraph's chat nodes the parent's. The migrator wires that explicitly from
    the graph's chat input (its first `user_input`): an edge
    `history-<llm id>` from `history` to the `chat` input of every llm with no
    `chat` edge, and one to the `history` input of every `inner` node whose
    subgraph has an llm or a chat node (at any depth) and no `history` edge.
    Not reproduced: version 1's default window of 30 messages for such an llm
    (the llm's own `max_messages` applies, none by default, and counts the
    llm's `message`); an llm with
    authored `history_messages` gets them followed by the run's history (version
    1 replaced them); a version 1 graph without a chat input gets no edge.
14. Version 1 parsed the text of every parser variable as JSON (a text that
    is not JSON stayed the text). A version 2 parser parses a variable fed by
    a JSON-typed output or listed in `parse_json` (see
    [parser.md](../nodes/parser.md)). Each parser gets `parse_json` listing
    the variables its edges feed that its template reads as JSON: used in any
    way other than written out as they are (`{{ v }}`), for example
    `{{ v.name }}`, `{% for x in v %}`, `{% if v %}`, `{{ v | tojson }}`;
    every variable when the template does not parse. Not reproduced: a
    variable only written out, which version 1 wrote as a Python repr of the
    parsed JSON (`{'a': 1}`), is written as its text.
15. Version 1 started the agent loop's system prompt with a tool manifest
    (cut at 4096 characters) and offered magic-llm's `todowrite`/`todoread`
    tools. Version 2 does each only when the llm declares it
    ([llm.md](../nodes/llm.md#the-agent-loop)). Every llm gets
    `tool_manifest: true` and `agent_config.builtin_todo_tools: true`; an llm
    without `agent_config` gets one, and the agent-loop keys of its
    `extra_data` (`max_iterations`, `wall_clock_timeout`, `per_tool_timeout`,
    `max_parallel_tools`, `max_output_chars`) move into it. Not reproduced:
    the 4096-character cut (the manifest is sent whole), and version 1 sent
    the last four of those keys to the provider as request options.

### The build() bridge

`build()` calls the migrator in one place, `magic_agents.agt_flow._as_v2`.
To remove version 1 support, delete that function's call and the `migrated`
branches of `build()` (`V1_TOLERATED_ERRORS`, the deprecation diagnostic and
`keep_v1_handles`).

A migrated graph is validated like any other, with one difference: the errors
version 1 `build()` did not block on (`EDGE_UNKNOWN_NODE`, `UNKNOWN_PORT`,
`PORT_TYPE_MISMATCH`, `REQUIRED_INPUT`, `CARDINALITY`, `DUPLICATE_NODE_ID`,
`DUPLICATE_EDGE_ID`, `SELF_LOOP`, `MCP_SERVER_COUNT`, and a malformed inner flow) are tolerated
so existing callers keep working. The `GRAPH_FORMAT_V1_DEPRECATED` diagnostic
lists them in `v2_errors` and has severity `warning` (`info` when there are
none). The node's version 1 handle renames stay its internal handle names,
so a version 1 graph runs exactly as before. A version 2 graph is never
lenient.
