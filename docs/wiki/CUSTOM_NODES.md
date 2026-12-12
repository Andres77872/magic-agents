# Custom nodes and the standard library

Everything is a node. The built-in node types are primitives (`llm`, `client`,
`fetch`, `parser`, `conditional`, ...). Anything bigger is a **custom node**: a
saved version 2 graph with a declared interface, used through an `inner`
node, either as a node of another graph or as an llm tool. A custom node has
no behavior the graph does not show: it is that graph.

The node reference is [../nodes/inner.md](../nodes/inner.md); the format is
[GRAPH_FORMAT_V2.md](GRAPH_FORMAT_V2.md).

## A custom node is a graph

```json
{
  "schema_version": 2,
  "metadata": {"id": "judge", "title": "Judge", "description": "Judge a candidate answer against criteria ..."},
  "nodes": [
    {"id": "candidate", "type": "user_input", "data": {"input": "candidate", "port": "TEXT", "description": "The answer to judge."}},
    {"id": "criteria", "type": "user_input", "data": {"input": "criteria", "port": "TEXT", "description": "What a passing answer must do."}},
    {"id": "model", "type": "client", "data": {"ref": "judge"}},
    ...
    {"id": "verdict", "type": "end", "data": {"output": "verdict"}}
  ],
  "edges": [...]
}
```

| Part | Declared by | Becomes |
| --- | --- | --- |
| Identity | `metadata.id` (and optional `metadata.revision`) | the key a reference uses; the default tool name |
| Description | `metadata.description` (else `metadata.title`) | the default tool description |
| Inputs | `user_input` nodes with `data.input` (`port`, `required` / `default`, `description`) | input ports of the `inner` node; in tool mode, the tool's parameters |
| Outputs | `end` nodes with `data.output` | output ports of the `inner` node; in tool mode, the tool's result |
| Chat input | a `user_input` without `data.input` | the `inner` node's generic `input` / `extras` ports |
| Conversation | a chat input or a chat node | the `inner` node's `history` input (a context input); the parent wires its own chat input's `history` to it. Never implicit: an unwired subgraph has no conversation |
| Models | `client` nodes with `data.ref` (a role) | bound from the same `build(..., clients=...)` as the parent's roles |
| Saved values | `store` nodes | the same backend as the parent (`build(..., store=...)`) and the same scope: the run's conversation, so every call of a tool and every later turn read what an earlier one saved ([../nodes/store.md](../nodes/store.md)) |

`graph_interface(graph)` reads all of this (see [GRAPH_FORMAT_V2.md](GRAPH_FORMAT_V2.md#interface-inputs-and-outputs-are-nodes)).

## Using one

```json
{"id": "check", "type": "inner", "data": {"ref": "judge"}}
{"id": "check", "type": "inner", "data": {"ref": "judge", "revision": 3}}
{"id": "check", "type": "inner", "data": {"ref": "judge", "tool_mode": true}}
{"id": "check", "type": "inner", "data": {"flow": {"schema_version": 2, "nodes": [...], "edges": [...]}}}
```

```python
from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.spec import DirectoryGraphResolver

graph = build(spec, message="...", graphs=DirectoryGraphResolver("library/nodes"),
              clients={"judge": {"engine": "openai", "model": "gpt-x", "api_info": {...}}})
```

- **As a node**: connect the parent's values to its input ports (named like
  the subgraph's inputs) and read its output ports. Ports are validated like
  any port (name, type, required, cardinality). A `TOOL` input takes any
  number of tool edges; a `MODEL` input takes a client node's output.
- **As a tool** (`tool_mode: true`): connect `tool` to an llm's `tools`. The
  tool's name, description and parameters are derived (`tool_name`,
  `tool_description`, `tool_parameters` override them); an input the parent
  connects is fixed for every call and is not a parameter. The result is the
  subgraph's outputs: one output gives its value, several an object by name.
- **Nested**: a custom node's graph may use other custom nodes, by reference
  or inline, to any depth.

### What the caller sees

A custom node's named outputs are its result. The streams inside it (its
llms' text and reasoning) reach the run only when the `inner` node's `stream`
/ `reasoning_stream` output is connected, or it sets `forward_streams: true`;
otherwise only their usage is reported (`TOOL_USAGE` debug events). See
[Visibility](GRAPH_FORMAT_V2.md#visibility).

### Failing with its own error

A custom node fails with its own typed error through an error end: an `end`
with `"error": true` whose `input` receives `{code, message, type?,
retryable?, details?}` (an object, or its JSON text, for example from a
parser). `type` is a name (default `GraphError`), `retryable` defaults to
false. The run of the subgraph fails there, and:

| The custom node is used | It fails with |
| --- | --- |
| as a node | the declared code and message (`error_code` of its failure frame); with `policy.on_error: "route"` its `error` output is `{code, message, type, retryable, details}` as declared |
| as a tool | a tool error the model reads as `{"error": message, "type": type}`; the run's `TOOL_RESULT` debug event has `error_code` (next to its `data`, whose `status` is `error`, `error_type` the type and `tool_error` the message) |
| nested in other custom nodes | the same failure at every level |

A value that is not such a failure is `END_ERROR_INVALID`. Without an error
end, a failed step makes the custom node fail with `INNER_FLOW_FAILED` (as a
tool: an `OperationFailure` whose message names the step). See
[../nodes/end.md](../nodes/end.md).

```json
{"id": "timed_out", "type": "parser", "data": {"text": "{\"code\": \"IMAGEGEN_TIMEOUT\", \"type\": \"ImageGenError\", \"message\": \"The image generation request timed out.\"}"}},
{"id": "fail", "type": "end", "data": {"error": true}}
```

## Loading saved graphs

`build(..., graphs=resolver)`: `resolver(ref, revision) -> graph` is a
synchronous callable (`revision` is None when the node gives none). The same
argument goes to `validate_spec(spec, graphs=...)` and
`graph_interface(spec, graphs=...)`.

- References are loaded recursively; each `(ref, revision)` once per build.
- A cycle is `REF_CYCLE`; its error lists the cycle (`cycle: ["a", "b", "a"]`).
- No resolver: `REF_UNRESOLVED`. The resolver raises `LookupError` or returns
  None: `REF_NOT_FOUND`; raises anything else or returns an awaitable:
  `REF_RESOLVE_FAILED`; returns something that is not a graph object: `REF_INVALID`.
- A saved graph may be version 1: it is migrated and built through the same
  bridge as a version 1 top-level graph, and the build's contract report gets
  one `GRAPH_FORMAT_V1_DEPRECATED` diagnostic (`severity: "info"`) with its
  `node_path`.
- Errors inside a loaded graph name it: `In inner flow 'check' (saved graph 'judge'): ...`.

Resolvers in `magic_agents.spec`:

| Resolver | Use |
| --- | --- |
| `DirectoryGraphResolver(*directories)` | Every `*.json` under the directories (recursively) whose `metadata.id` is a string, keyed by `metadata.id` and `metadata.revision`. A reference without a revision needs exactly one file with that id. Two files with the same id and revision are an error when the resolver is created. `.ids`, `.path(ref, revision)`. |
| `MappingGraphResolver({(ref, revision): graph})` | Graphs already in memory. |
| `await prefetch_graphs(spec, loader)` | For an asynchronous source (a database): loads every graph `spec` needs, recursively, with a sync or async `loader`, and returns a `MappingGraphResolver` to pass to `build()`. |

## The standard library

`library/nodes/` holds custom nodes built only from primitive nodes, one
version 2 graph per file (`<metadata.id>.json`). Load them with
`magic_agents.library.standard_library()` (a `DirectoryGraphResolver` over
`magic_agents.library.LIBRARY_NODES`, read once per process) or with
`DirectoryGraphResolver("library/nodes")`. `LIBRARY_NODES` is `library/nodes`
next to the package in a source checkout or an editable install; an installed
wheel ships the same files as data files, in
`share/magic_agents/library/nodes` under the install's data directory (the
virtual environment's root).

| `ref` | Inputs | Outputs | Model role | What it does |
| --- | --- | --- | --- | --- |
| `agent_loop` | `message` (TEXT), `system` (TEXT, optional), `tools` (TOOL, any number), `history` (MESSAGES, the generic conversation input) | `reply` (TEXT), `tool_calls` (JSON) | `agent` | A chat node (the conversation, then the message) into an llm (streamed) with the connected tools, run until it answers or calls a caller-run tool. |
| `judge` | `candidate` (TEXT), `criteria` (TEXT) | `verdict` (JSON: `pass`, `score` 0–1, `reason`) | `judge` | An llm with structured output judges the candidate. |
| `guardrail_llm` | `text` (TEXT), `policy` (TEXT) | `decision` (JSON: `allowed`, `violations`, `reason`) | `guardrail` | An llm with structured output checks a text against a policy. |
| `compact_history` | `messages` (MESSAGES), `instructions` (TEXT, optional) | `summary` (TEXT) | `summarizer` | Renders the messages as a transcript and summarizes it. |
| `web_read` | `url` (TEXT) | `text` (TEXT) | — | GET the URL; HTML becomes its visible text (scripts, styles and tags removed, common entities decoded); other text as is; JSON as JSON text. |
| `web_search` | `query` (TEXT), `endpoint` (TEXT), `headers` (JSON, optional) | `results` (JSON) | — | GET `endpoint` with the query as its `q` parameter; returns the response. No search vendor is built in. |
| `serp_search` | `query` (TEXT), `max_results` (JSON, default 10), `provider` (TEXT, default `serper`), per provider `<provider>_endpoint` (TEXT, default the provider's search URL) and `<provider>_headers` (JSON, default the provider's headers with its key by env reference: `SERPER_API_KEY`, `TAVILY_API_KEY`, `EXA_API_KEY`) | `results` (TEXT: one JSON text) | — | One POST to the selected provider (`serper`: `{"q", "num"}`; `tavily`: `{"query", "max_results", "search_depth": "advanced"}`; `exa`: `{"query", "num_results", "use_autoprompt": true}`), its answer normalized to `{ok, search_id, query, normalized_query, results, warnings}` (each result: `result_id`, `rank`, `title`, `url`, `canonical_url_hash`, `display_url`, `source_domain`, `snippet`, `result_type`, `published_at`), as JSON with sorted keys. The query is stripped and must be 1 to 500 characters, `max_results` an integer 1 to 20: otherwise no request is sent and the text is `{ok: false, error_code: "BROWSING_INTERNAL_ERROR", ...}`. An unknown provider gives `BROWSING_PROVIDER_UNSUPPORTED`; a failed request or an answer that is not a JSON object gives `BROWSING_PROVIDER_ERROR` with the provider. A failure is a result, not a node failure, so a model using it as a tool reads it. |
| `web_scrape` | `url` (JSON), `reason` (JSON, optional, not used to fetch), `serper_endpoint` (TEXT, default `https://scrape.serper.dev`), `serper_headers` (JSON, default `{"X-API-KEY": "{{env.SERPER_API_KEY}}", "Content-Type": "application/json"}`), `jina_endpoint` (TEXT, default `https://r.jina.ai/`), `jina_headers` (JSON, default `{}`) | `result` (TEXT: one JSON text) | — | Download a page's text into the conversation's store: POST `{"url"}` to Serper's scrape endpoint, then, when Serper fails or has no text, GET `<jina_endpoint><url>` (Jina Reader). The page (`Content from <canonical URL>:` and its text) is saved under `page/<sha256 of the canonical URL>` for one day (a `store` node, so the host's store backend); a page the conversation already saved is not downloaded again (`status: already_registered`). The result: `ok`, `status` (`ready`, `already_registered`, `failed`, `blocked`), `url`, `canonical_url`, `canonical_url_hash`, `content_key`, `char_length`, `retryable`, `read_hint`; a URL that is not http(s), or both providers failing, is `ok: false` with `error_code` and `message`. Needs a store backend. |
| `page_read` | `url` (JSON, optional), `limit` (JSON, optional), `offset` (JSON, default 0), `query` (JSON, optional), `max_chars` (JSON, default 12000) | `result` (TEXT: one JSON text) | — | Read what `web_scrape` saved in this conversation (never downloads). With a `url`: its text from `offset`, at most `limit` and at most `max_chars` characters, wrapped as untrusted web content, with `returned_chars`, `total_chars`, `next_offset` and `is_truncated` saying which part it is and how much there is; with a `query`, the passages around each match (`snippets`). Without a `url`: the saved pages (`resources`, a `store` `entries` read), or with a `query` the matches in all of them. A page not saved is `error_code: resource_not_scraped_in_session` (`next_action: call_scrape`). Needs a store backend. |
| `image_generate_hosted` | `prompt` (JSON), `models` (JSON: `{name: queue model id}`), `model` (JSON, optional: a name of `models`, case and spaces ignored), `default_model` (JSON, default `general`), `queue_endpoint` (TEXT, default `https://queue.fal.run`), `headers` (JSON, default `{"Authorization": "Key {{env.FAL_AI_API_KEY}}", "Content-Type": "application/json"}`), `parameters` (JSON, default the job's fixed fields: low quality, 1024×1024, webp 85, one image, no safety checker), `poll_interval` (JSON, default 1), `timeout` (JSON, default 60), `upload_endpoint` (TEXT, default `https://shr.arz.ai/file`), `upload_fields` (JSON, default `{"expires_in": "4320", "max_downloads": "0"}`), `upload_headers` (JSON, default `{"accept": "application/json"}`) | `result` (JSON: an object) | — | Make an image on a job queue (fal.ai's protocol) and publish it: POST `{"prompt", ...parameters}` to `<queue_endpoint>/<model id>` (sent again on 429/503 only, up to three times, 1 s then 2 s apart), poll its `status_url` every `poll_interval` seconds (a poll answered 429/5xx or not at all is asked again), GET its result, download the first image and upload it (multipart, part `file` named `img.<ext>`) to the file host. `result` is `{url, prompt, width, height, media_type, duration_ms}`: `url` is the file host's, or the provider's when downloading or uploading fails; `duration_ms` runs from the call to the result. Queue URLs on another origin are not followed (the key never leaves the queue). A job still running when the next poll would pass `timeout` is cancelled (PUT its `cancel_url`). A failure ends the node on its error end with a typed `ImageGenError` (`IMAGEGEN_INTERNAL_ERROR` bad input, `IMAGEGEN_PROVIDER_INVALID` 401/403, `IMAGEGEN_INVALID_PROMPT` 400/422 with the queue's detail, `IMAGEGEN_RATE_LIMITED` 429, `IMAGEGEN_PROVIDER_ERROR` other statuses, a job `COMPLETED` with an `error`, an unknown status or no image, `IMAGEGEN_TIMEOUT`). |
| `image_edit_hosted` | `prompt` (JSON), `image_url` (JSON), `model` (TEXT: the queue's edit model id), `allowed` (JSON, default null), `source` (JSON, default null), `source_filename` (TEXT, default `image.png`), and `image_generate_hosted`'s queue, polling, timeout and upload inputs | `result` (JSON: an object) | — | Edit an image on the queue: as `image_generate_hosted`, with the body `{"prompt", ...parameters, "image_urls": [image_url]}` (the address written as a URL parser writes it). `allowed` (a list) limits the images a call may name (others fail with `image_edit_source_unauthorized`); `source` (a `data:` URI or a binary value) is an image a call names by an address that is not a web one: it is uploaded to the file host first (as `source_filename`) and its URL edited (a host failure is `IMAGEGEN_PUBLISH_ERROR`). `result` adds `source_image_url` (the image edited) and `provider_url`. |
| `http_request` | `url` (TEXT), `method` (TEXT, default GET), `headers` (JSON, optional), `body` (JSON, optional) | `response` (JSON) | — | One HTTP request; the response body (JSON decoded, other content as text). |
| `ask_when_missing` | `value` (TEXT, default blank), `question` (TEXT) | `value` (TEXT) | — | The value when it is not blank; otherwise an `interrupt` (kind `input`) asks `question` and the answer is returned. The run must be recorded ([RESUMABLE_RUNS.md](RESUMABLE_RUNS.md)). |
| `image_generate` | `prompt` (TEXT), `endpoint` (TEXT), `model` (TEXT, optional), `parameters` (JSON, default `{}`), `headers` (JSON, default `{}`) | `image` (TEXT), `response` (JSON) | — | POST `endpoint` with an OpenAI Images API body (`prompt`, `model` when given, then every `parameters` field). `image` is the first image of the answer: `data[0].url`, or a `data:image/<output_format or png>;base64,...` URI for `data[0].b64_json`, or `images[0].url` (a fal.ai synchronous endpoint, `https://fal.run/<model>`); empty when the answer holds no image. `response` is the answer as received. |
| `image_generate_queue` | `prompt` (TEXT), `endpoint` (TEXT), `parameters` (JSON, default `{}`), `headers` (JSON, default `{}`), `poll_interval` (JSON, default 1), `max_polls` (JSON, default 60) | `image` (TEXT), `response` (JSON) | — | An asynchronous job API (fal.ai's queue, `https://queue.fal.run/<model>`): POST `{"prompt", ...parameters}` to `endpoint`; then an until `loop` GETs the job's `status_url` every `poll_interval` seconds until its `status` is `COMPLETED`; then GETs the result (`response_url` of the last status, else of the submit answer). `image` is the first image URL of the result (`images[0].url` or `data[0].url`), empty when it holds none; `response` is the result as received. A job not `COMPLETED` after `max_polls` checks fails the node (`LOOP_MAX_ITERATIONS_EXCEEDED`); `headers` go with every request. |
| `file_upload` | `file` (JSON), `endpoint` (TEXT), `field` (TEXT, default `file`), `filename` (TEXT, optional), `fields` (JSON, default `{}`), `headers` (JSON, default `{}`) | `response` (JSON) | — | POST one `multipart/form-data` file part named `field` to `endpoint`, with `fields` as text form fields; returns the endpoint's answer (a file host answers with the file's URL). `file` is a binary value (`{content_type, base64}`, what a `fetch` returns for an image download), a `data:` URI or a chat file descriptor; `filename` overrides its name. |
| `retrieve` | `query` (TEXT), `embedding_endpoint` (TEXT), `embedding_model` (TEXT), `embedding_headers` (JSON, default `{}`), `search_endpoint` (TEXT), `search_headers` (JSON, default `{}`), `limit` (JSON, default 5), `vector_name` (TEXT, optional), `filter` (JSON, optional) | `results` (JSON) | — | POST the query to an OpenAI-compatible embeddings endpoint (`{"model", "input"}`), then POST `{"query": <data[0].embedding>, "limit", "with_payload": true, "using"?, "filter"?}` to a Qdrant collection's `points/query` URL. Returns the store's answer (`result.points`: `id`, `score`, `payload`). |
| `a2a_call` | `url` (TEXT), `message` (TEXT), `context_id` (TEXT, optional), `task_id` (TEXT, optional), `headers` (JSON, default `{"A2A-Version": "1.0"}`) | `response` (JSON) | — | One A2A (Agent2Agent protocol 1.0, JSON-RPC binding) `SendMessage` request: a `unique_id` gives the `messageId` (also the JSON-RPC `id`), the message is `role: "ROLE_USER"` with one text part, plus `contextId`/`taskId` when given. Returns the JSON-RPC response as received (`result.task` or `result.message`, or `error`). |

Notes:

- `agent_loop`'s `tools` input takes executed tools (`fetch` or `inner` in
  tool mode, `mcp`, `python_exec`) and schema-only ones (`node_tool`). A call
  to a schema-only tool ends its run: `tool_calls` carries the pending calls and
  the messages to add to the history. To continue, run the parent again with
  that history (ending in the tool results) wired to `history` and an empty
  message. Used as a tool, its result is the object `{reply, tool_calls}`.
- Multi-turn: wire the parent's chat input `history` to `agent_loop`'s
  `history` (`draft_and_judge.json`, `guarded_agent.json`).
- `web_search` and `http_request` take headers as an input value. A key is
  passed by the caller (`build(..., inputs=...)`, as the key itself) or by env
  reference: a named input of the parent graph whose `default` holds
  `{{env.NAME}}` (`{"X-API-KEY": "{{env.SERPER_API_KEY}}"}`), wired to the
  custom node's `headers`. The reference crosses the custom node unchanged
  and the fetch inside resolves it; the model and every output see only the
  placeholder text. See [GRAPH_FORMAT_V2.md](GRAPH_FORMAT_V2.md) (named
  inputs).
- `http_request` follows the `fetch` node's step rules: a request without a
  body is sent with no body, whatever its method.
- `image_generate`, `image_generate_queue`, `file_upload` and `retrieve`
  take keys like `web_search` does (headers, by value or env reference).
- `serp_search` holds its own env references: each `<provider>_headers`
  default names the provider's key variable, so a graph only wires `provider`
  (and, to point it elsewhere, an endpoint). As an llm tool, give it
  `tool_parameters` with `query` and `max_results`: the model's arguments only
  fill the inputs those parameters declare, so it cannot change the provider,
  an endpoint or a header ([../nodes/inner.md](../nodes/inner.md)).
- `web_scrape` and `page_read` share the conversation's store: a page
  scraped in one turn is read in any later turn of the same conversation
  (`build(..., store=..., )` and the run's `id_chat`), never in another one
  ([../nodes/store.md](../nodes/store.md)). Their results are one JSON text
  each, keys sorted, as a browsing tool answered; a provider failure is a
  result the model reads, not a node failure.
- `image_generate_hosted` and `image_edit_hosted` are tools whose result is an
  object (their render parser has `port: JSON`): the model reads it as the
  object's JSON. Their failures are typed errors on an error end
  ([GRAPH_FORMAT_V2.md](GRAPH_FORMAT_V2.md)): the model reads
  `{"error": <message>, "type": "ImageGenError"}`, a node of a parent graph
  fails with the `IMAGEGEN_*` code. Retries are node policy
  ([NODE_POLICY.md](NODE_POLICY.md)), the deadline is the `now()` clock.
  When the run is cancelled, the provider's job is not cancelled; only a job
  past `timeout` is.
- `image_generate_queue` is built from a `loop` in until mode
  ([../nodes/loop.md](../nodes/loop.md#until-mode)). It does not cancel the
  provider's job when the run is cancelled or fails: the job runs to its end
  at the provider. A job the provider reports `COMPLETED` with an error is
  returned as the result endpoint answers it: an error status fails the
  result fetch (`HTTPError`), a 2xx answer without images leaves `image`
  empty.
- To host an image under your own URL, wire a `fetch` GET of the image URL
  (its `response` is the binary value) into `file_upload`'s `file`. A base64
  answer of `image_generate` is a data URI, which `file_upload` takes as is.
- `a2a_call` speaks A2A 1.0 (method `SendMessage`, `ROLE_USER`, parts
  without `kind`); an agent that only implements 0.3 (`message/send`) answers
  with a JSON-RPC error, returned on `response`. A non-2xx HTTP status fails
  the node (`HTTPError`). Streaming (`SendStreamingMessage`) and task polling
  (`GetTask`) are not part of it. Its `headers` input replaces the default:
  pass `A2A-Version` with any header you add.

`library/examples/` holds graphs that use the library (no `metadata.id`, so a
resolver over `library/` does not list them):

| Example | Shows |
| --- | --- |
| `guarded_agent.json` | Custom nodes as nodes: `guardrail_llm`'s structured decision routes through a `conditional` to `agent_loop` or a refusal. |
| `research_tools.json` | Custom nodes as tools: `web_search` (endpoint and headers fixed by graph inputs, so the model only gives the query) and `web_read`. |
| `provider_search_and_read.json` | A search provider as a tool: `serp_search` named `search` (provider and Serper endpoint fixed by graph inputs, keys from serp_search's own env references; the model gives the query and the number of results) and `web_read` named `read`. |
| `queued_image.json` | Image generation on a job queue: the message is `image_generate_queue`'s prompt; endpoint, body fields and poll interval are graph inputs, the key is `{{env.FAL_AI_API_KEY}}` in the `headers` default; the output is the image URL. |
| `scrape_and_read.json` | Pages that last for the conversation: `web_scrape` named `scrape` and `page_read` named `read` as tools; a page scraped in one turn is read (by query, or by offset and limit) in a later turn without a second download, with the host's store backend. |
| `image_studio.json` | Images as tools: `image_generate_hosted` named `generate_image` and `image_edit_hosted` named `edit_image`, the models, queue and file host fixed by graph inputs (the key by the nodes' own env reference); the model edits the URL the first tool returned. |
| `nested_researcher.json` | Nesting: an inline custom node used as a tool runs `agent_loop` whose tools are `web_search` and `web_read`. |
| `draft_and_judge.json` | Structured output: `agent_loop` drafts, `judge` returns a validated verdict object; both are outputs. |
| `approved_tool_call.json` | Human approval before a tool: `web_read` as a tool with `approval`; the run stops before each call and continues with the person's answer ([RESUMABLE_RUNS.md](RESUMABLE_RUNS.md)). |
| `ask_for_missing_input.json` | Asking inside a custom node: `ask_when_missing` stops the run for the city only when the caller left it blank. |
| `handoff_continuation.json` | A custom node as an executed tool next to a schema-only `node_tool`: the run ends with the pending call on `pending`, the caller continues with the history, which reaches the llm on its `chat` input, wired from the chat input's `history`. |

`tests/library/` runs every entry by reference, once as a node and once as an
llm tool, and every example, with a scripted model provider and a loopback
HTTP server.
