# `parser`

## Purpose

Render a Jinja2 template against the node inputs. Templates render in a Jinja2 `SandboxedEnvironment`: attribute escapes such as `lipsum.__globals__` raise `SecurityError`, so a template cannot read the server environment.

## Runtime class

- `NodeParser`
- model: `ParserNodeModel`

## Version 2

Graph JSON version 2 edges use these port names ([GRAPH_FORMAT_V2.md](../wiki/GRAPH_FORMAT_V2.md)). The `handle…` names elsewhere on this page are the internal names that version 1 graphs used; `build()` translates.

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| in | *variables* | ANY | names chosen by the graph; one value each (several edges only from exclusive routes) |
| out | `text` | TEXT, or JSON with `port: JSON` | the rendered template; with `port: JSON`, the JSON value it renders |

Version 1 field aliases, rejected in version 2: `content` → `text`, `template` → `text`.

Template variables are input ports whose names the template chooses (`{{ topic }}` → input `topic`).

A variable is used as it arrives: text stays text (`{{ v | tojson }}` of a
text is a JSON string). Its text is parsed as JSON first when:

- the edge comes from a JSON-typed output (`JSON` or `SCHEMA`: a JSON named
  input, a conditional route, `fetch.response`, `llm.tool_calls`...), or
- the variable is listed in `data.parse_json` (`"parse_json": ["facts"]`).

A text that is not JSON stays the text. A version 1 graph parsed every
variable; the migrator lists in `parse_json` the variables its template reads
as JSON (anything but writing them out as they are: `{{ v.name }}`,
`{% for x in v %}`, `{% if v %}`, `{{ v | tojson }}`), every variable when
the template does not parse. A variable only written out is its text (version
1 wrote a Python repr of the parsed value there).

| Field | Default | Notes |
| --- | --- | --- |
| `text` | `""` | The template. |
| `parse_json` | `[]` | Variables whose text is parsed as JSON before rendering. |
| `port` | `TEXT` | `TEXT`: `text` is the rendered text. `JSON`: the rendered text is parsed as JSON and `text` is that value (an object, a list, a number...), typed JSON for the nodes it feeds; a rendering that is not JSON fails the node (`Parser '<id>' has port JSON, but its template rendered text that is not JSON`). A tool graph whose result comes from such a parser returns the object, which the model reads as its JSON. |

Filters: the Jinja built-ins plus `fromjson` (text that is not JSON fails the
template, unless a fallback is given: `body | fromjson(none)` is none for such
text), `regex_replace`, `regex_findall`,
`tojson(indent=None, sort_keys=False, ensure_ascii=True)`,
`sha256` (hex digest of the UTF-8 text), `urlsplit` (a dict of `scheme`,
`netloc`, `hostname`, `port`, `path`, `query`, `fragment`; none for a URL
Python cannot split, such as a non-numeric port), `urlquote(safe='/')`
(percent-encoding, Python's `urllib.parse.quote`) and `urlunquote` (its
inverse; an invalid escape stays as it is).

Functions: `now()`, the current time read once, `{"epoch_ms": <int>, "iso":
"2025-12-11T05:48:20.123Z"}` (milliseconds since 1970-01-01 UTC and the same
instant in ISO 8601, UTC). A duration is the difference of two readings:
`{{ now().epoch_ms - (start | fromjson).epoch_ms }}` with `start` a parser that
rendered `{{ now() | tojson }}` earlier. A durably recorded run that continues
after an interruption gets the outputs its finished nodes recorded, so a time
read before the interruption stays the same; a node that had not finished reads
the clock again.

## Default output

- `handle_parser_output` — canonical routed output for downstream nodes

## Input handles

Parser nodes accept arbitrary input handles via template references (e.g., `{{ handle_parser_input_0 }}`). The frontend may declare `inputs` arrays for UX purposes, but these are stripped before sending to backend.

## Important behavior

- parses a variable's text as JSON only when it comes from a JSON-typed output or is listed in `parse_json`
- resolves template from `text`, `content`, or `template`
- works with any routed input handles, not just parser-specific names

## Example

```json
{
  "id": "format",
  "type": "parser",
  "data": {
    "template": "Hello {{ handle_user_message }}"
  }
}
```
