# Resumable runs: interrupts and continuations

A run can stop to ask a person something and continue later with the answer,
in the same process or another one, without running again what already ran.
Two things ask: the [`interrupt`](../nodes/interrupt.md) node, and a tool
whose node declares `approval` (each call waits for a yes or no).

## What it builds on

A recorded run keeps an execution record (`magic_agents/execution/storage.py`):
each node's start, outputs and end, each delivered edge value, each confirmed
model response and each tool call's effect. A continuation of a record
(`RuntimeConfig(execution_restore=record)`) replays the nodes that ended
(their outputs are read back), runs again the ones that did not, replays a
confirmed model response instead of asking the provider again, and returns a
recorded tool result instead of calling the tool again. Interrupts add one
thing to the record: the requests (`checkpoint['interrupts']`, each
`pending` or `answered` with its answer).

What a continuation runs again is decided per node:

| In the record | The continuation |
| --- | --- |
| A node that ended | Replays its outputs; times its templates read (`now()`) stay as recorded |
| A node in flight | Runs it again when its type is safe to repeat (parser, end, user input, client, skills, tool, inner, interrupt, store; an llm from its checkpoint), else the record is not continuable (`node_recovery_unqualified`, for example a `fetch` whose request may have been sent) |
| A node with a retry policy | Goes on with the attempt that was running (same number), or waits out the backoff it stopped in ([NODE_POLICY.md](NODE_POLICY.md#retry)) |
| A loop | Each loop run's own cursor: the first iteration not completed; an until loop keeps the decision recorded for its last completed iteration |

A conversation's [`store`](../nodes/store.md) is not part of the record: it
belongs to the host's backend and outlives the run, so a continuation reads
what is saved there now (a `put` that ran is not undone, and runs again when
the node was in flight). The library's `web_scrape` saves a page there, so a
continuation that runs it again finds the page and does not download it again.
The library's image nodes are `fetch` requests in a loop: a record stopped
while one of their requests is in flight (the job's submission included) is
not continuable, by the rule above.

An env reference (the `{{env.NAME}}` text of a named input's default) is
recorded as its placeholder text with its own type, never as the env value; a
replayed value is an env reference again, so a `fetch` that receives it
resolves it as on the first run.

## The run

```python
from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.execution import MemoryExecutionStore, execution_snapshot, pending_interrupts
from magic_agents.hooks.runtime_config import RuntimeConfig

store, snapshot = MemoryExecutionStore(), execution_snapshot(graph_json)
runtime = RuntimeConfig(execution_store=store, execution_snapshot=snapshot)
async for event in run_agent(build(graph_json, message='...'), hooks=runtime, lifecycle_events=True):
    ...  # the last event is run.interrupted with content.interrupts
record = await store.load(snapshot.identity)
record.state.status          # 'blocked'
pending_interrupts(record)   # [{interrupt_id, node_id, node_path, kind, message, schema, payload}]
```

A node that asks and has no answer records its request and raises
`InterruptPending`. The executor marks it and everything that depends on it
`interrupted`: those nodes never start. Every other branch finishes. The run
then ends without raising: the record's status is `blocked`, `run.interrupted`
lists the requests (with `lifecycle_events=True`), each asking node yields a
`debug` event `INTERRUPTED`, and `execute_graph_reactive(..., result=...)`
fills `result['interrupts']`. When a node also failed, the run is `failed`
(nothing to continue); `result['interrupts']` still lists the requests.

## The continuation

```python
runtime = RuntimeConfig(execution_store=store, execution_snapshot=record.snapshot,
                        execution_restore=record)
async for event in run_agent(build(graph_json, message='...'), hooks=runtime,
                             resume={interrupt_id: answer}):
    ...
```

`resume=` is the same as `RuntimeConfig(execution_resume=...)`. Build the
graph again from the same JSON and inputs: the continuation checks that each
node gets the inputs it was recorded with.

Before anything is claimed or run, the answers are checked against the record
(`InterruptError`, a typed `ExecutionStorageError` with `code`):

| Code | When |
| --- | --- |
| `interrupt_unknown` | The record has no request with this id. |
| `interrupt_already_answered` | An earlier continuation answered it. |
| `interrupt_answer_invalid` | The answer is not JSON or does not match the request's `schema`. |
| `interrupt_resume_requires_record` | Answers without `execution_restore`. |
| `execution_terminal` (existing) | The record already completed, failed or was cancelled. |

A refused continuation changes nothing in the record. The answers are kept in
the record before any node runs. The asking node runs again with the same
invocation id (so the same `interrupt_id`), finds its answer and emits it.
Requests left unanswered are asked again: the run ends `blocked` with them.

**Resuming twice is refused, not repeated.** A continuation that used an
answer moved the record on: giving the same answer again is
`interrupt_already_answered`, or `execution_terminal` once the run completed.
While a continuation runs, another one is refused by the record's lease
(`execution_owned` from the store).

## Where an interrupt may be

| Place | Continuation |
| --- | --- |
| The top graph | From the asking node. |
| An inner flow used as a node | The inner node and its flow wait; the flow runs again from its record, from the asking node. |
| A loop body | The iteration is not complete: the loop enters the same iteration; earlier iterations are not run again. Each loop (several in a graph, nested ones included) keeps its own cursor. |
| Several branches | One request each, in one list. Answer them together or one by one. |
| An inner flow used as a tool | Refused before the run (`interrupt_inside_tool_unsupported`): use `approval` on the tool. |
| A coordinated run | Refused before the run (`unsupported_coordination_capability`). |
| A run without an execution store | Refused before the run (`interrupt_requires_execution_store`). |

## Tool approval

`data.approval` on a tool node (`inner` with `tool_mode`, `python_exec` as a
tool, `fetch` with `tool_mode`):

```json
{"id": "read", "type": "inner", "data": {"ref": "web_read", "tool_mode": true, "approval": {
  "message": "Read this page?",
  "rejection": "The user did not allow reading this page."}}}
```

When the model's turn calls such a tool, the llm's agent loop runs none of
that turn's calls. It records one `approval` request per call to an approval
tool, with `payload` `{"tool", "tool_call_id", "arguments"}`, and the run ends
`blocked`. The model's response is already recorded: the continuation replays
it (no new provider request), then runs the turn's calls. An approved call
runs. A rejected call does not run: the model reads the person's `message`, or
the declared `rejection` when there is none, as an error result
(`error_type` `ToolCallRejected` in the `TOOL_RESULT` debug event). Calls of
the turn to tools without `approval` run with the approved ones. A turn with
several approval calls waits until every one is answered.

`rejection` is required: the text the model reads is always declared. `approval`
on a node that runs no tool call (a `python_exec` graph step, a `fetch` or
`inner` step) is a build error. An `mcp` tool cannot declare it: its tools are
discovered from the server, and a continuation cannot rebuild them without
contacting it.

The same semantics elsewhere: the OpenAI Agents SDK pauses on a tool with
`needs_approval`, and `RunState.approve` / `RunState.reject(rejection_message=...)`
continue the run, the rejection message being "sent back to the model"
(https://openai.github.io/openai-agents-python/human_in_the_loop/). MCP's
elicitation asks the user for data matching a `requestedSchema`, answered with
`accept` (with content), `decline` or `cancel`
(https://modelcontextprotocol.io/specification/2025-11-25/client/elicitation):
an `input` interrupt with a `schema` is the same question; not answering
leaves the run blocked, as `cancel` leaves it unanswered.

## Without a database: the caller keeps the record

`MemoryExecutionStore` holds records in the process. The record is JSON:

```python
kept = (await store.load(snapshot.identity)).model_dump(mode='json')
# later, anywhere:
record = ExecutionRecord.model_validate(kept)
runtime = RuntimeConfig(execution_store=MemoryExecutionStore([record]),
                        execution_snapshot=record.snapshot, execution_restore=record)
```

Whoever holds a record can change it. A server that gives records to its
clients must sign them, or keep them and give out only the run id.

## A tool provider in a continuation

A tool is a live object (a callable), recorded as a reference to the node that
made it. A continuation builds the tool again from its node's configuration
and inputs (no hooks, no observers; building a tool has no effect) for
`inner` with `tool_mode`, `python_exec` as a tool and `fetch` with
`tool_mode`, and binds it to the recorded reference. This also lets a
recorded llm with such tools continue after any interruption. An `mcp`
bundle is not rebuilt (`execution_resource_unavailable`).

## Over HTTP

The runtime gives a server what it needs; the server (api.magic_llm) decides
the routes:

- persist the record through its `ExecutionStatePort` adapter, as it does now;
  a run that ends `blocked` with requests in `checkpoint['interrupts']` is
  waiting for answers (`pending_interrupts(record)`);
- send `run.interrupted` (or the `INTERRUPTED` debug events) to its client;
- accept the answers on a continuation request for the run id, load the
  record, and run with `execution_restore=record` and `execution_resume=answers`,
  mapping `InterruptError` codes to client errors.
