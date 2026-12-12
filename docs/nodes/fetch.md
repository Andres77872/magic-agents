# `fetch`

## Purpose

Perform an HTTP request, or expose an HTTP request as a callable tool.

## Runtime class

- `NodeFetch`
- model: `FetchNodeModel`
- request rendering, execution and typed errors: `magic_agents/node_system/fetch_request.py`

## Version 2

Graph JSON version 2 edges use these port names ([GRAPH_FORMAT_V2.md](../wiki/GRAPH_FORMAT_V2.md)). The `handle…` names elsewhere on this page are the internal names that version 1 graphs used; `build()` translates.

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| in | `url` | TEXT | one edge |
| in | `method` | TEXT | one edge |
| in | `data` | JSON | one edge |
| in | `json_data` | JSON | one edge |
| in | `headers` | JSON | one edge; a context input: it never makes the node run on its own (a key wired from a named input does not send a request) |
| in | `binary` | JSON | one edge; raw bytes body ([Bytes](#bytes)) |
| in | `files` | JSON | one edge; multipart/form-data file parts ([Bytes](#bytes)) |
| in | `input` | ANY | one edge |
| out | `response` | JSON |  |

Mode `tool` (tool_mode: the node emits a tool instead of sending) replaces the outputs:

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| out | `tool` | TOOL |  |

Version 1 field aliases, rejected in version 2: `endpoint` → `url`, `query` → `params`, `body` → `data`, `json_body` → `json_data`.

In tool mode (`tool_mode: true`) connect `tool` to an llm's `tools` input.

## Default output

- `handle_fetch_output`

## Runtime-overridable inputs

- `handle-url`
- `handle-fetch-method`
- `handle-fetch-data`
- `handle-fetch-json_data`
- `handle-fetch-headers`
- `handle-fetch-binary`, `handle-fetch-files` — a bytes body ([Bytes](#bytes))
- `handle_fetch_input` — template context only; exposed to Jinja rendering and does not override a request field

`params`/`query` has no input handle; it always comes from the node data.

## Templates and data

Only the node's own static fields are templates: `url`, `headers`, `params`,
`data`, `json_data` in the node data, and the non-schema entries of
`tool_parameters`. `{{env.NAME}}` placeholders are resolved only there.

Everything that arrives at runtime is **data**: values on the input handles
above, a Hook's request content, the model's tool arguments, and anything an
upstream node produced (web content included). Data is inserted into the
rendered request as a value. It is never compiled as a Jinja template and
`{{env.NAME}}` inside it stays literal text. A request field that arrives on
its input handle (`handle-url`, `handle-fetch-headers`, `handle-fetch-data`,
`handle-fetch-json_data`) replaces the static field and is sent verbatim:
JSON text on `handle-fetch-headers`/`handle-fetch-json_data` is parsed as
JSON, not rendered.

One exception: an **env reference**, the `{{env.NAME}}` text of a named
input's graph-authored `default`, is resolved when it arrives unchanged on one
of those four request-field inputs (in step and tool mode). Its env values are
scrubbed from diagnostics like the node's own; a reserved name fails with
`TemplateError` before sending. The same text reaching any other node stays
the placeholder ([GRAPH_FORMAT_V2.md](../wiki/GRAPH_FORMAT_V2.md), named
inputs).

All Fetch rendering (step mode, Hook-controlled mode, tool mode,
`tool_parameters`) uses one `jinja2.sandbox.SandboxedEnvironment` with the
project filters `fromjson` (with an optional fallback for text that is not
JSON, `fromjson(none)`), `regex_replace`, `regex_findall`, `tojson`
(`tojson(indent=None, sort_keys=False, ensure_ascii=True)`), `sha256` (hex
digest of the UTF-8 text), `urlsplit` (a dict of `scheme`, `netloc`,
`hostname`, `port`, `path`, `query`, `fragment`; none for a URL Python
cannot split, such as a non-numeric port), `urlquote` and `urlunquote`
(as in [parser.md](parser.md)), the function `now()` (the current
time, `{"epoch_ms": <int>, "iso": "...Z"}`, as in [parser.md](parser.md)), plus the Jinja built-ins (`urlencode`, `default`, ...). The sandbox blocks
attribute escapes (`__globals__`, `__class__`, `str.format`) with
`TemplateError`; ordinary idioms such as `{% set _ = items.append(x) %}`
work. Inputs are copied for each request, so a template that mutates a list
or dict changes only its own copy, never another node's data.

How each field is rendered:

- **URL, header values, `tool_parameters.method`**: plain text. Inserted values
  are not URL-encoded; use `{{ value | urlencode }}` for a query value. A header
  name or value that contains a line break fails with `TemplateError`.
- **Method** (node data, `handle-fetch-method` or `tool_parameters.method`):
  must be an HTTP token (RFC 9110: letters, digits and symbols such as `-`, `_`, `.`); anything else,
  such as a line break or a space, fails with `TemplateError` before the
  request is logged or sent.
- **Body fields (`json_data`, `data`, `params`)**: every string leaf, including
  nested dict values and list items, is rendered in a JSON string context and
  decoded back. `{{ value }}` inserts the exact text, so quotes, newlines,
  backslashes, braces, HTML and JSON-looking text arrive unchanged and can
  never add keys. Every expression result is escaped, Markup included
  (`| e` gives HTML-escaped text, `| safe` the exact text), and so is the
  output of `{% filter %}` and `{% call %}` blocks. Non-string leaves
  (numbers, booleans, null) are untouched; dict keys are not templated. The
  legacy idiom `{{ (value | tojson)[1:-1] }}` still produces the exact value.
  A leaf that is only `{{ value | tojson }}` holds that JSON text as a string.
- **`json_data`/`params` given as a string**: text that is valid JSON before
  rendering is parsed and rendered per leaf. Other text, such as
  `{"n": {{ count }}}`, `{"tags": {{ tags }}}` or `{"items": {{ items | tojson }}}`,
  is rendered as a whole and then parsed. Each expression result is placed by
  where it sits in the rendered JSON:
  - inside a JSON string literal it is escaped (exact text);
  - outside one it is inserted raw when it is exactly one JSON value:
    `tojson` output, a number, or JSON text such as `["a", "b"]` or
    `{"q": "x"}` (from an input or an `{{env.NAME}}` holding JSON);
  - anything else outside a string (`1, "admin": true`, plain words) is
    escaped and the text fails to parse.

  An inserted value therefore fills one value position and never adds a key
  or a sibling list item. Text that does not parse fails with `TemplateError`.
- **`data` given as a string** is the raw body: rendered as one leaf and sent
  as text.
- **`binary`, `files`** (static): every string leaf is rendered as plain text,
  so `"data:image/png;base64,{{ b64 }}"` works. From an input they are data.

## Bytes

A fetch sends and receives bytes as one JSON value, the **binary value**:

```json
{"content_type": "image/png", "base64": "iVBORw0KGgo..."}
```

`base64` is standard, padded base64 of the exact bytes. Nothing is decoded,
re-encoded or cut on the way.

### Binary responses

The response's `Content-Type` decides how its body is returned (step mode,
Hook-controlled mode and tool mode alike):

| Content-Type | Output |
| --- | --- |
| `application/json`, `*+json` | decoded JSON |
| `text/*`, any type with a `charset` parameter, `*+xml`, `*+yaml`, and the text application types (`application/xml`, `javascript`, `ecmascript`, `x-www-form-urlencoded`, `x-ndjson`, `yaml`, `x-yaml`, `toml`, `graphql`, `sql`) | text |
| any other declared type (`image/png`, `application/pdf`, `application/octet-stream`, `audio/mpeg`, ...) | binary value, `content_type` = the header as sent |
| none | text when the body is UTF-8, else a binary value with `content_type` `application/octet-stream` |

A body declared as text that is not valid in its charset fails with
`UnexpectedError`, as before. In tool mode the model receives the binary value
as JSON text.

### Sending bytes

Two request fields (static in `data`, or on the `binary` / `files` inputs)
send bytes. Each accepts, for one file:

- a binary value `{"content_type", "base64", "filename"?}` (what a fetch returns, so a download can be sent on as is);
- a `data:` URI (RFC 2397), base64 or percent-encoded; without a media type it is `text/plain;charset=US-ASCII`;
- a chat file descriptor `{"name", "mime_type"?, "data": <data: URI>}` (what `user_input.files` delivers); `name` is the filename.

A bare base64 string is refused: it does not say its type.

| Field | Body sent | Combines with |
| --- | --- | --- |
| `binary` | the raw bytes, `Content-Type` from the value unless `headers` set one | nothing: with `json_data`, `data` or `files` it fails with `TemplateError` ("A request has one body") |
| `files` | `multipart/form-data`: an object of `field name: file`, one file part per entry (filename = the value's `filename`/`name`, else the field name) | `data` as an object of text form fields (a non-string value is sent as its JSON text; on the `data` input, the object or its JSON text, as a parser renders it); not `json_data` |

Malformed values fail with `TemplateError` before anything is sent (invalid
base64, a value that is none of the three shapes, `files` that is not an
object, `data` text with `files`, a field name with a line break).

Under coordination (the controlled transport) a binary or multipart request
is refused with `CoordinationError` `external_request_limit`: the controlled
transport admits text and JSON bodies only.

## Step mode

- a step Fetch that runs sends its request, also with no input set: a source
  node (no incoming edge) or inputs that delivered `null`. To not send, do not
  run the node (route around it with a `conditional`)
- a request without a body (any method: `POST`, `DELETE`, `PUT`...) is sent with no body
- a JSON response (`Content-Type: application/json`) is decoded; a text
  response is returned as text and a binary one as a binary value
  ([Bytes](#bytes))
- the same node sends the same request and returns the same output when a
  lifecycle Hook controls it: the Hook-controlled operation runs this
  step-mode core. Only the failure surface differs, see below
- a Hook child call or redirect into a step Fetch sends its request, also
  with empty content (`await context.call(edge, {})` into a static-URL Fetch)

### Failures

A failed step-mode Fetch raises a typed error. The node is marked failed, its
downstream nodes are bypassed at once (no input timeout), `on_node_error`
hooks and observers fire, and an `onError` lifecycle Hook can recover it. In
a Loop the failed iteration's slot aggregates `null`.

This holds for a Fetch without downstream nodes too (a best-effort
notification or webhook): its failure is a node error, so the run ends with
a graph error (`Graph execution failed: 1 node error(s)`) even though the
other branches delivered their answer. Before, such a failure was silent and
the run reported success. To keep a best-effort call from failing the run,
add an `onError` Hook that returns a success outcome (degrade).

| Error class | When |
|---|---|
| `HTTPError` | 4xx/5xx response; message `HTTP request failed with status <code>: <reason>` |
| `NetworkError` | no HTTP answer: connection refused, DNS, TLS, timeout |
| `TemplateError` | the request could not be built: URL/header/body rendering, invalid JSON text, a line break in a header |
| `UnexpectedError` | anything else, including a malformed JSON response body |

For an uncontrolled Fetch the class name is the `error_type` in executor
trace frames, debug SSE `node_error` events and observers. Both also carry a
sanitized `context`: `method`, `url` as `scheme://host[:port]/path` (no
query, fragment or user info) and `status_code`, or the failing `field` for
template errors. Messages are built from the status and reason, never from
the full URL, and response headers are never included.

Env values resolved for the request (4 characters or longer) are replaced by
`[REDACTED]` in every message, context, log line, Hook error body and
tool-mode error string, also in their encoded forms: percent-encoded as
aiohttp/yarl send them (query params, path, normalized URL), form-encoded,
and JSON-escaped. Successful response bodies are not modified.

A downstream node that has other inputs (fan-in) waits for them and runs
once without the failed Fetch's value, as with any other failed node; the
cascade bypasses only the Fetch's own edges, whatever order the inputs
finish in.

Under Hook control the failure becomes a typed outcome:

| Step error | Hook outcome `error.code` | `details` |
|---|---|---|
| `HTTPError` | `HTTP_ERROR` (429 and 5xx retryable) | `http_status`, `status_code`, `response_body` |
| `NetworkError` | `NETWORK_ERROR` (retryable) | `exception_type` |
| `TemplateError`, `UnexpectedError` | `NODE_EXCEPTION` | `exception_type` (`TemplateError`, `UnexpectedError`) |

Each of these `details` also carries `context`, the same sanitized dict as
above. When the Hook does not recover the failure, the node fails with
`OperationFailure`: that is the `error_type` in its trace frame and debug SSE
`node_error` event, the typed code is in the Hook outcome
(`HOOK_RESULT` frame), and the frame and event carry the same `context`.

The content of a child call or redirect into a step Fetch is that Fetch's
input map (its template context), so another step Fetch's
`context.request["content"]` can be replayed as is.

## Tool mode

- in `tool_mode`, the node does **not** execute immediately; it yields a
  `FetchToolCallable`
- the model's arguments are the template context; they are inserted as data
- without `tool_parameters`, the tool schema lists every `{{name}}`
  placeholder of the static fields, nested body values and list items
  included (the renderer fills those too); `tool_parameters` entries that are
  dicts or lists expose their nested placeholders the same way
- `tool_parameters` non-schema entries override request fields and are
  rendered exactly once; unknown keys become extra JSON body fields; a
  `headers` entry may be a dict or JSON object text
- the tool returns a string to the model: the JSON-normalized body, the text
  body, the binary value as JSON ([Bytes](#bytes)), or `HTTP <code>: <reason>` plus the full response body on non-2xx
  (env values used by the request scrubbed); logs carry a redacted preview
- a call without a body (any method) is sent with no body
- a network failure returns `{"error": "Network error: <text>"}`; an invalid
  URL is named only as `scheme://host[:port]/path` (no query, user info or
  secrets), other client errors name at most host and port

### Tool mode fields

- `tool_mode`
- `tool_name`
- `tool_description` — optional explicit description exposed in the tool schema
- `tool_parameters`
- `approval` — `{"rejection": ..., "message"?: ...}`: each call waits for a person's approval ([RESUMABLE_RUNS.md](../wiki/RESUMABLE_RUNS.md))

## Gotchas

- uncoordinated step mode has no HTTP timeout of its own; a slow endpoint
  holds the node until aiohttp's default (300 s total). Under coordination,
  requests use the controlled transport: a finite timeout of at most 300 s, no
  redirects and a bounded response body
- the uncoordinated transport follows redirects. aiohttp drops
  `Authorization` on a cross-origin redirect, but other headers (for example
  `X-Api-Key: {{env.KEY}}`) are sent to the redirect target; use URLs that do
  not redirect across origins when headers carry secrets
- successful response bodies are passed on unmodified (see above): a server
  that echoes the request back puts the resolved env values into the output,
  and in tool mode into the model's context
- inserted URL values are not encoded: `?q={{ handle_fetch_input }}` with
  `a&b=1` sends two parameters; write `{{ handle_fetch_input | urlencode }}`

## Example

```json
{
  "id": "fetch-user",
  "type": "fetch",
  "data": {
    "url": "https://api.example.com/users/{{ handle_fetch_input | urlencode }}",
    "method": "POST",
    "headers": {"Authorization": "Bearer {{env.API_TOKEN}}"},
    "json_data": {"query": "{{ handle_fetch_input }}", "filters": {"tags": ["{{ handle_fetch_input }}"]}}
  }
}
```
