# `llm`

## Purpose

Run LLM generation in batch or streaming mode, optionally with tools, a JSON Schema for the reply (structured output) or JSON parsing.

## Runtime class

- `NodeLLM`
- model: `LlmNodeModel`

## Version 2

Graph JSON version 2 edges use these port names ([GRAPH_FORMAT_V2.md](../wiki/GRAPH_FORMAT_V2.md)). The `handle…` names elsewhere on this page are the internal names that version 1 graphs used; `build()` translates.

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| in | `client` | MODEL | required, one edge |
| in | `chat` | MESSAGES | one edge: a chat node's output, or a list of messages (the chat input's `history`, a MESSAGES named input); see [The conversation](#the-conversation) |
| in | `system` | TEXT | one edge |
| in | `message` | TEXT | one edge |
| in | `tools` | TOOL | many edges |
| in | `skills` | SKILL | many edges |
| in | `temperature` | JSON |  |
| in | `top_p` | JSON |  |
| in | `max_tokens` | JSON |  |
| in | `reasoning_effort` | TEXT | one edge |
| in | `stream` | JSON |  |
| in | `iterate` | JSON |  |
| in | `json_output` | JSON |  |
| in | `schema` | SCHEMA | one edge; the reply's JSON Schema for this run (turns structured output on, replaces `structured_output.schema`) |
| out | `stream` | TEXT | streams to the run (`content` events); in an agent loop every turn's text, in order (see [The agent loop](#the-agent-loop)) |
| out | `content` | TEXT | the answer; in an agent loop the final turn's text only, streamed or not |
| out | `tool_calls` | JSON | emitted whenever the `tools` input is connected (an empty tools list included); see [Caller-run tools](#caller-run-tools-schema-only) |
| out | `structured` | JSON | the reply parsed and validated against the schema; `null` when the run ended at calls the caller runs |
| out | `reasoning` | TEXT | the model's reasoning text, every response's joined by a blank line; `""` when there is none |
| out | `reasoning_stream` | TEXT | streams to the run (`reasoning` events) |

Mode `json_output` (json_output (or json_mode): the complete reply is parsed as JSON) changes `content` to JSON; the other outputs stay.

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| out | `content` | JSON |  |

Version 1 field aliases, rejected in version 2: `json_mode` → `json_output`, `max_output_tokens` → `max_tokens`.

One `tools` input (cardinality many) takes every tool provider: `node_tool`, `fetch` in tool mode, `python_exec`, `inner` in tool mode, `mcp` and TOOL named inputs. There are no numbered `handle-tool-N` ports in version 2; `build()` numbers the internal slots in edge order. `iterate` is unchanged. Schema-only tools (`node_tool`, TOOL inputs) and executed ones (`fetch`, `mcp`, `python_exec`, `inner`) can share one llm: see [Caller-run tools](#caller-run-tools-schema-only).

## Config fields

| Field | Default | Notes |
|-------|---------|-------|
| `stream` | `false` | Streaming mode. |
| `json_output` | `false` | `json_mode` aliases this field. |
| `temperature` | `null` | Can be overridden at runtime. |
| `top_p` | `null` | Can be overridden at runtime. |
| `max_tokens` | `null` | `max_output_tokens` aliases this field. |
| `iterate` | `false` | Re-run inside loop iterations when true. |
| `history_messages` | `null` | Version 1 only: history written on the node; a list on the `chat` input follows it. `build(..., history_messages=...)` never reaches an llm by itself: wire the chat input's `history` (or a chat node) to `chat`. |
| `max_messages` | `null` | Most messages other than system messages a request carries when no chat is wired, the current message included; magic-llm's `ModelChat` applies it when the request is sent (whole older turns left out; `COMPLETE_CONTEXT_EXCEEDS_MESSAGE_LIMIT` when the current turn alone exceeds it). No default: unset, the conversation is sent whole. See [chat.md](chat.md#stm-windowing). |
| `max_input_tokens` | `null` | Token budget of the request when no chat is wired; magic-llm's `ModelChat` applies it once when the request is sent (whole older turns left out; `COMPLETE_CONTEXT_EXCEEDS_TOKEN_LIMIT` when system messages and the current turn alone exceed it). See [chat.md](chat.md#max_input_tokens-precedence). |
| `truncation_strategy` | `"tail"` | `"tail"` (both budgets) or `"token_budget"` (the token budget alone). |
| `model` | `null` | Usage/logging only. |
| `reasoning_effort` | `null` | Provider-defined reasoning effort (OpenAI suggests `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`); empty/null inherits provider defaults. Sent as magic-llm's `reasoning_config`, which each engine maps to its own setting (an engine with no mapping fails the call before any request, `PROVIDER_FEATURE_UNSUPPORTED`). A `reasoning_effort` only in `extra_data` stays a raw provider option. |
| `reasoning_budget_tokens` | `null` | Reasoning token budget (≥ 1), in the same `reasoning_config`. Providers with a budget take it (Anthropic, Gemini); OpenAI Chat Completions refuses it before any request (`PROVIDER_FEATURE_UNSUPPORTED`). |
| `structured_output` | `null` | `{"schema": <JSON Schema>, "name": "response", "strict": true, "description": null}`: the provider is asked for a reply that follows the schema (magic-llm `StructuredOutput`) and the reply is validated. `schema` may be left out when the `schema` input is connected (the input wins). An invalid JSON Schema is `INVALID_DATA`. |
| `agent_config` | `null` | Agent-loop settings: `max_iterations` (150), `wall_clock_timeout`, `per_tool_timeout` (30 s), `max_parallel_tools` (8), `max_output_chars` (50000, at least 70: the most characters one tool result may hand the model, so it stays within the context window; a larger result becomes a `ToolOutputLimitError` result and the `TOOL_RESULT` debug frame carries `output_limit_exceeded`, `output_chars` and `output_limit_chars`), `deduplicate` (`false`), `builtin_todo_tools` (`false`; see [The agent loop](#the-agent-loop)). |
| `tool_manifest` | `false` | Start the agent loop's system prompt with a manifest of its tools; see [The agent loop](#the-agent-loop). |
| `messaging` | `null` | Coordination participant settings (`enabled`, `role`, `description`, `peers`, `canWakePeers`, `wakeOnMessage`, `tools`); requires a graph-level `coordination` block. |

## Default inputs

- `handle-client-provider`
- `handle-chat`
- `handle-skills` (collects distinct embedded Skills sources, alias `handles.skills`)
- `handle-system-context`
- `handle_user_message`
- dynamic tool handles with prefix `handle-tool-`

## Runtime-overridable inputs

The runtime also supports input handles that can override selected generation settings at execution time:

- `handle-llm-temperature`
- `handle-llm-top_p`
- `handle-llm-max_tokens`
- `handle-llm-stream`
- `handle-llm-iterate`
- `handle-llm-json_output`
- `handle-llm-reasoning_effort`
- `handle-llm-schema` (the `schema` input; `handles.schema` renames it)

## Default outputs

- `handle_streaming_content` — streaming chunks during generation
- `handle_generated_content` — complete response after generation
- `handle-tool-calls` — tool call requests (when tools are present)
- `handle_structured_output` — the validated reply (when structured output is on)
- `handle_reasoning_content` — the reasoning text (always)
- `handle_streaming_reasoning` — reasoning chunks; the executor sends them to the run as `reasoning` events

## Structured output

`structured_output` (data) or a `schema` edge turns it on. The request carries
magic-llm's `structured_output` (`schema`, `name`, `strict`, `description`);
each engine maps it to its own mechanism (OpenAI-compatible
`response_format: {"type": "json_schema", ...}`, Anthropic
`output_config.format`, Gemini `responseFormat`). The final answer is then
checked with `magic_llm.validate_structured_output` and the parsed value goes
out on `structured`; `content` still carries the text.

- With tools the schema is sent on every request of the agent loop and applies to
  the final answer only.
- A reply that is not valid JSON or breaks the schema fails the node:
  `StructuredOutputValidationError`, `error_code: "STRUCTURED_OUTPUT_INVALID"`,
  `context: {json_path, schema_path, validator}` (never the reply's text). Nothing
  is delivered on `content` or `structured`; a streamed reply has already streamed.
- A provider path with no structured-output mechanism fails before any request:
  `UnsupportedFeatureError`, `error_code: "PROVIDER_FEATURE_UNSUPPORTED"`,
  `context: {provider, feature}`. That is `structured_output.on_unsupported:
  "fail"` (the default). With `"json_output"` the node asks once more without
  the option: a system message (after the graph's own) holds
  `structured_output.instruction`, or the constant
  `magic_agents.node_system.NodeLLM.STRUCTURED_OUTPUT_JSON_INSTRUCTION`
  (`Reply with only a JSON value, and no other text, that is valid against this
  JSON Schema:`), then the schema as JSON on the next line. The JSON of the reply
  (a code block, else the outermost braces, else the whole text) is validated
  against the same schema, with the same failure (`STRUCTURED_OUTPUT_INVALID`).
- The content event's `extras.structured_output` records the path: `{"path":
  "native"}`, or `{"path": "json_output", "unsupported": {"provider",
  "feature"}}` (on the non-streamed content event, or on each streamed chunk
  that carries a `finish_reason`). Options that contradict each other (for example
  `response_format` in `extra_data` too) fail with `INVALID_REQUEST_OPTIONS`.
- When the run ends at calls the caller runs, there is no final answer: `structured` is `null`.

`json_output` is a different, older thing: nothing is sent to the provider; the
reply text is searched for JSON (a code block, else the outermost braces) and
`content` becomes the parsed value, with no schema. Both can be set; they act
independently. A reply with no JSON, or whose JSON does not parse, fails the
node at once with `LLM_JSON_OUTPUT_INVALID` (`details.reason`: `no_json` or
`invalid_json`; `reply_length`, and `position` for a parse error; the reply
text is never echoed). A failed node delivers nothing; an `onError` lifecycle
hook can recover it. When the run ends at calls the caller runs, the text is
not the answer: `tool_calls` carries the calls and `content` is `null`.

## Reasoning

A provider's reasoning text never enters `content`. Streamed, every chunk that
carries reasoning is split: its reasoning goes to the run as a `reasoning` event
(`{"type": "reasoning", "content": <chunk with only reasoning_content /
reasoning / reasoning_details>, "source_node", "source_node_path"}`) and the
rest, if anything is left, as the usual `content` event. Not streamed, each
response's reasoning is one `reasoning` event before the `content` event. A
reply without reasoning produces no `reasoning` event and its `content` events
are unchanged. The `reasoning` output joins every response's reasoning (agent
loop turns included) with a blank line. An `inner` node forwards a child's
`reasoning` events as its own `reasoning_stream`.

Under execution storage, `reasoning` events carry their own visible-output
marker (`extras.native_execution_output`, a separate `response_id`): the
markers of `content` events never count reasoning.

## Provider records

The `extras` of the run's `content` events are the one place for what the
provider path reports about a request:

- streamed: each provider response's chunks pass through unchanged, so a
  response's records arrive in the `extras` of its first chunk (magic-llm's own
  contract), for example `request_adjustments`;
- not streamed: the `content` event's `extras` are the response's
  `provider_extra`; in an agent loop, `request_adjustments` lists the entries of
  every request in order and any other key keeps the last response's value.
  `extras` stays `null` when there are none.

`request_adjustments` entries are `{"option", "requested", "sent", "reason"}`,
for example a forced `tool_choice` sent as `auto` to a model that rejects forced
tool use (`reason: "model_rejects_forced_tool_use"`).

The last `content` event of a reply carries `choices[0].finish_reason`
(magic-llm's normalized value, for example `length` for a reply cut by
`max_tokens`) and `choices[0].native_finish_reason` (the provider's own),
streamed or not; after an agent loop it is the last response's. Its `usage` is
magic-llm's `UsageModel` as reported: `prompt_tokens_details`,
`completion_tokens_details`, `cached_tokens_write` and the raw `provider_usage`
pass through unchanged.

## The conversation

The llm's prompt is the conversation on its `chat` input, its `system` input
(an extra system message) and its `message` input (a user message). `chat`
takes a chat node's output (copied, so one chat node can feed several llms) or
a list of role/content messages: wire the chat input's `history` to it for the
run's conversation (`build(..., history_messages=...)`). Nothing else gives an
llm a conversation.

The request is in this order:

1. **System messages**: the `system` input, then the `system` messages of the
   conversation in their order (a chat node's output already has its own first:
   see [chat.md](chat.md#message-order); a list, or history written on the node,
   may have them anywhere, a caller's mid-conversation system message included).
2. **The conversation**: its other messages, in their order.
3. **The `message` input**, the current turn.

Every `system` message is moved first and nothing else moves; only the `system`
role moves. This holds with or without `max_messages`/`max_input_tokens`,
which magic-llm applies to the request in this order (system messages are never
counted and always sent). With
`structured_output.on_unsupported: "json_output"`, the schema's system message
comes after these system messages. In the agent loop the system messages are
joined into the loop's one system prompt, in this order.

For example, the `system` input `LS`, a chat node's output
`[system S, user u1, assistant a1, user now]` and the `message` input `more`:
`[system LS, system S, user u1, assistant a1, user now, user more]`.

| Inputs | Result |
| --- | --- |
| no `message`, no `system`, and the conversation does not end with tool results | no request; `content` is `''` (and `tool_calls` is `[]` when tools are connected). The route that feeds the llm was not taken, or the message is empty. |
| the prompt does not end with a user message or tool results (for example a system prompt and a conversation that ends with the model's turn) | `LLM_INPUT_MISSING`: the node fails at once, the run error carries the code |
| `chat` is neither a ModelChat nor a list of message objects | `LLM_CHAT_INVALID`: the node fails at once |
| the conversation ends with tool results and there is no `message` | a continuation: the request is the conversation as is |

## The agent loop

An llm with executed tools (`fetch`, `python_exec`, `inner` in tool mode,
`mcp`), task subagents or a coordination role runs magic-llm's agent loop. Its
requests hold the graph's system text, the conversation and the connected
tools, and nothing else unless the llm declares it:

| Declared | Effect |
| --- | --- |
| `tool_manifest: true` | The system prompt starts with a markdown manifest: `## Available Tools` with, per tool, its name, description, parameter names and types and source node; `## Subagent Tools`; `## Usage Guidance` with the instructions of connected MCP servers. Then a blank line and the graph's system text. Sent whole (no length cut). Not on a continuation (a conversation that ends with tool results), and not for an llm whose tools are all schema-only (no agent loop). |
| `agent_config.builtin_todo_tools: true` | magic-llm's `todowrite`/`todoread` tools are added to the request's tools (their schemas only, no system text). Never offered to a messaging participant, nor to an llm with executed tools in a graph with a `coordination` block (coordination runs those loops). |

Without them, an MCP server's instructions do not reach the model. A version
1 graph declares both (migration rule 15,
[GRAPH_FORMAT_V2.md](../wiki/GRAPH_FORMAT_V2.md#version-1-graphs)).

`extra_data` is sent with every request of the loop. A key that names an
agent-loop argument (`stream`, `messages`, `chat`, `user_input`,
`system_prompt`, `extra_messages`, `initial_chat`, `continuation`,
`task_executor`, `heartbeat_cb`, `control_clock`) or a value that is not JSON
data fails the node with magic-llm's `TypeError`. `max_iterations` in
`extra_data` is taken as the loop's iteration budget when `agent_config` is
not set.

### Host-connected tools

A host can bind a subset of connected function schemas to a private service.
For example, a node with `search`, `quantity` and `answer` on its `tools` port
can use this `data.agent_config` fragment.

```json
{"remote_tools":{"connection":"tools","execute":["search","quantity"]}}
```

The host supplies a run-local [ToolService](../../magic_agents/remote_tools.py)
with the same alias in `deps={("agent",): {"tool_service": service}}` for a
root LLM whose ID is `agent`. A nested node has its own full path. The host
owns authentication and routing. Credentials and network destinations stay
outside the graph and its checkpoint.

Before each model round the service selects a subset of the connected
catalog. Only selected executable names may be batched, subject to the
service's `batchable` and `max_calls`. Each invocation gets its stable call ID,
round and position. Independent calls may finish out of order. A terminal
schema such as `answer` returns the pending call and ends this run. Its
output excludes the internal retrieval transcript. The host handles the
decision. A missing service or a selection outside the catalog fails the run.

Use a schema-only catalog for this option. Local executable tools, the tool
manifest, skills and built-in todo tools are incompatible with the connection.

### What the loop delivers, and in what order

- **`content`** is the answer: the final turn's text (with `json_output`, its
  parsed value; with structured output, `structured` validates the same
  text). The text the model wrote beside its tool calls in earlier turns is
  never part of it. When the run stops at calls the caller runs, `content` is
  the text of that last turn (`null` with `json_output`). Streamed or not, the
  value is the same.
- **`stream`** (the run's `content` events) is everything the model wrote, in
  order. Streamed: every turn's text as it arrives, with magic-llm's separator
  (`"\n\n"`) before the text that follows a turn's tool results; an edge from
  `stream` gets all of it. Not streamed: one `content` event with the answer.
- **Tool events** (`debug` `TOOL_CALL`, `TOOL_USAGE`, `HOOK_RESULT`,
  `TOOL_RESULT`) come in the order the loop ran them. magic-llm starts every
  call of a turn, runs them in parallel and reports their results once the
  turn's calls are done, in the order the model made them. So each turn gives:
  its `TOOL_CALL`s (call order), then what its tools reported while running
  (`TOOL_USAGE` of a sub-flow tool, `HOOK_RESULT` of a controlled tool), then
  its `TOOL_RESULT`s (call order, an over-limit or rejected result included).
  Streamed, they are emitted when the loop yields its next chunk (the
  separator or the next turn's first chunk): after the turn's text and before
  the next turn's. Not streamed, every turn's events come, turn by turn, before
  the answer's `content` event. The loop yields nothing while its tools run, so
  no event comes from this node until they are done: with
  `lifecycle_events=True`, the `node.*` events of a sub-flow tool (which the
  sub-flow reports as it runs) come before that call's `TOOL_CALL`.

A streamed loop with two parallel calls:

```text
content "Checking both."                     turn 1
debug TOOL_CALL c1, debug TOOL_CALL c2
debug TOOL_RESULT c1, debug TOOL_RESULT c2
content "\n\n", content "Both found."         turn 2 (the answer)
```

`content` is `"Both found."`; an edge from `stream` gets
`"Checking both.\n\nBoth found."`. Not streamed: `TOOL_CALL c1`, `TOOL_CALL
c2`, `TOOL_RESULT c1`, `TOOL_RESULT c2`, `content "Both found."`.

At a stop for calls the caller runs, the executed calls of that turn and their
results come first (not streamed, then the turn's `content` event), then the
envelope's `TOOL_CALL` (the pending calls). A turn that waits for an approval
(`approval` on a tool) runs none of its calls and emits no `TOOL_CALL`: the run
ends with the request (`INTERRUPTED`, its `payload.tool_call_id`). The
continuation emits that call's `TOOL_CALL` and `TOOL_RESULT` (a rejected call:
`error_type` `ToolCallRejected`) before the next turn's text. A loop that
fails emits the calls that started and the results that arrived before the
error.

## Caller-run tools (schema-only)

A `node_tool` (or a TOOL named input) is a definition only: the caller runs it.

- Only schema-only tools: one provider call; its calls come out on `tool_calls`.
- With executed tools too: the agent loop runs the executed calls. At the first
  turn that calls a schema-only tool the run ends: the executed calls of that
  turn run first, the schema-only ones are returned. A schema-only call whose
  arguments are not valid JSON gets the executor's error result and the loop
  goes on, so the model can retry.

`tool_calls` then carries
`{"execution": "client", "source": "schema_only", "node_id", "tool_calls": [...], "messages": [...]}`:
`tool_calls` are the pending calls (OpenAI format), `messages` what the caller
adds to its history before its own `{"role": "tool", "tool_call_id", "content"}`
results: every assistant turn of this run that called tools (OpenAI format)
followed by the results of the calls the runtime executed. Both are empty when
nothing is pending (the loop answered). To continue, run the graph again with
that history ending in the tool results and no message; it reaches the llm
through the chat input's `history` (or a chat node) wired to its `chat` input
(see `library/examples/handoff_continuation.json`). A graph where nothing takes
the conversation is refused by `build()` (`HISTORY_NOT_CONNECTED`).
Tool hooks and `TOOL_CALL`/`TOOL_RESULT` events cover the executed calls; the
pending ones appear only in the envelope (and its `TOOL_CALL` event).

Not supported with schema-only tools: Skills (`SKILLS_TOOL_CONFLICT`: the
`skills_load` exchange is private and cannot be returned in `messages`), task
subagents and coordination participants.

## Canonical output

`handle_generated_content` is the canonical routed output for downstream nodes. Use this handle for edge connections.

## Important behavior

- supports streaming and non-streaming execution
- supports `json_output` with code-block extraction before JSON parsing
- supports `iterate: true` so the node re-runs on each loop iteration
- accepts enabled Skills metadata and registers the model-selected `skills_load` batch loader; see [skills.md](skills.md). A `tool_choice` that rules `skills_load` out (`none`, or one named tool other than `skills_load`) is `SKILLS_TOOL_CONFLICT`, with a message naming the choice; `auto`, `required`/`any` and a choice naming `skills_load` are allowed. On a model that rejects forced tool use (Claude 5.5-class, Anthropic manual extended thinking) magic-llm sends `required` as `auto` and reports it in `request_adjustments`, so the run goes on with an unforced choice
- collects tools from `fetch`, `python_exec`, `inner` in `tool_mode`, `mcp`, task-subagent bundles, and schema-only `node_tool` definitions
- passes schema-only `node_tool` definitions directly through provider `tools=` and emits client-executable `handle-tool-calls` envelopes
- runs executed tools and schema-only `node_tool` inputs on the same llm (see Caller-run tools)
- warns for engines known to have weak/no tool support

## Gotchas

- if debug is enabled, consumers must handle non-content debug events too
- `handle-tool-calls` is emitted whenever the `tools` input is connected (an empty list of tools included): the client envelope when a schema-only tool is connected, else the calls of the final turn (`[]` when none)
- schema-only `node_tool` calls use `{execution: "client", source: "schema_only", node_id: <llm node id>, tool_calls: [...], messages: [...]}`; clients execute them
- in an agent loop, `content` (and `structured`, and the parsed `json_output` value) is the final turn's text, streamed or not; a streamed loop sends every turn's text on `stream` (with a separator between turns), so an edge from `stream` gets all of it. See [The agent loop](#the-agent-loop)
- a Chat input is copied before the node adds its system context and user message, so one Chat node can feed several LLM nodes (or Loop iterations) without their prompts leaking into each other
- `handle-system-context` is inserted as an additional system message, before the Chat input's; when the Chat input already has one, the provider receives both (see [../external/magic-llm.md](../external/magic-llm.md), ML-2)
- a provider reply with `content: null` is treated as empty text
- with `json_output`, a reply that contains no parseable JSON fails the node at once (`LLM_JSON_OUTPUT_INVALID`, see [Structured output](#structured-output)); the run error carries the code

## Example

```json
{
  "id": "answer",
  "type": "llm",
  "data": {
    "stream": true,
    "temperature": 0.2,
    "max_tokens": 512
  }
}
```

## Hook Lifecycle

NodeLLM is the primary driver of LLM and tool hook events in the hooks system. It bridges magic-llm's agent loop to magic-agents' `FlowHooks` protocol through two paths: `HookRelay` (for callable tools) and direct `self._hooks.invoke()` (for schema-only tools and no-tools paths).

### Hook Events Fired by NodeLLM

| Hook Event | Trigger | Source | Path |
|------------|---------|--------|------|
| `on_llm_start` | LLM generation begins | HookRelay translation or direct `self._hooks.invoke()` | HookRelay + Direct |
| `on_llm_end` | LLM generation completes | HookRelay translation or direct `self._hooks.invoke()` | HookRelay + Direct |
| `on_llm_loop_end` | Agent loop completes (or single call finishes) | HookRelay translation (callable tools) or direct invoke (schema/no tools) | HookRelay + Direct |
| `on_tool_start` | Tool execution begins | HookRelay translation | HookRelay only |
| `on_tool_end` | Tool execution completes | HookRelay translation | HookRelay only |

### Path Distinction

1. **HookRelay path** (agent loop required: callable tools, registered task subagents, or a coordination participant): `NodeLLM` creates a `HookRelay` with `_create_hook_relay()` and passes it as `hooks=` to magic-llm's `run_agent_async()` / `run_agent_stream_async()`. HookRelay bridges magic-llm's sync `AgentHooks` protocol to magic-agents' async `FlowHooks`. All 5 LLM/tool events fire through HookRelay translation. Tool events carry `node_type="TOOL"` via `_build_tool_context()`.

2. **Direct path** (schema-only tools or no tools): `NodeLLM` calls `self._hooks.invoke()` directly for `on_llm_start`, `on_llm_end`, and `on_llm_loop_end`. Tool events (`on_tool_start`, `on_tool_end`) only fire from the HookRelay path (they require an agent loop). The direct path sets `total_iterations=1` for `on_llm_loop_end` since it's a single-call path (no multi-iteration agent loop).

### flush_pending_hooks() Behavior

- Called at the **end of every execution** (both streaming and non-streaming)
- On both the streaming and non-streaming agent-loop paths it is called in a `finally` block, so hooks are flushed even on error exit or cancellation
- Drains all pending async futures in `HookRelay._pending_futures` — prevents `Task was destroyed but it is pending!` warnings

### Debug Emission Consolidation

`NodeLLM` previously emitted parallel debug events via `_emit_llm_generation()` (yield-based) alongside hook events. This has been consolidated:

- **HookRelay paths** (callable tools): `_emit_llm_generation` has been removed — `on_llm_end` carries the same data (`model`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `provider_request_id`)
- **Direct paths** (schema-only/no tools): `_emit_llm_generation` retained as fallback with TODO — detail token fields (`cached_tokens_read`, `cached_tokens_write`, `reasoning_tokens`, `audio_tokens`) are not yet in the direct-path `on_llm_end` context
