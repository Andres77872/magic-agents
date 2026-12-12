# `python_exec`

## Purpose

Expose a Python execution tool to an `llm` node, or execute configured Python code as a normal graph node.

## Runtime class

- `NodePythonExec`
- model: `PythonExecNodeModel`

## Version 2

Graph JSON version 2 edges use these port names ([GRAPH_FORMAT_V2.md](../wiki/GRAPH_FORMAT_V2.md)). The `handle…` names elsewhere on this page are the internal names that version 1 graphs used; `build()` translates.

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| in | `safety_mode` | TEXT | one edge |
| in | `timeout` | JSON | one edge |
| in | `max_output_chars` | JSON | one edge |
| out | `tool` | TOOL |  |

Mode `code` (code without tool_mode: runs run(handler) as a graph step) replaces the inputs and outputs:

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| in | *handler* | ANY | names chosen by the graph |
| out | `result` | ANY |  |

In code mode, handler inputs keep the names the code reads.

## Modes

| Mode | Trigger | Output |
|------|---------|--------|
| Tool mode (model-written code) | `data.code` is absent or empty, `tool_mode` not `false` | `handle-tool-definition` |
| Fixed tool | `data.code` is a non-empty string and `tool_mode: true` | `handle-tool-definition` (a `FixedPythonTool` whose arguments match `tool_parameters`) |
| Node mode | `data.code` is a non-empty string and `tool_mode` is not `true` | `handle-python_exec-result` |

`tool_mode: false` without `code` is rejected at build ("Python node mode requires code defining run(handler)").

## Config fields

- `safety_mode`
- `timeout`
- `max_output_chars` (default 8000, at least 70) — the most characters a tool result may hand the model. The limit keeps one tool result within the model's context window. It applies to tool mode and fixed tools only: a node-mode result (`data.code` run as a graph step) is delivered whole. A value under 70 is a build error (`INVALID_DATA`): the error result that replaces an oversized output needs 70 characters. A runtime value on the `max_output_chars` input is checked the same way (`PYTHON_OUTPUT_LIMIT_INVALID`).
- `output_limit` — `"error"` (default) or `"preview"`. What a tool result over `max_output_chars` becomes. `"error"`: a `ToolOutputLimitError` result that names the output size and the limit; nothing of the output reaches the model. `"preview"`: a result that starts with `[Output preview: …]` and says how much was left out. The `TOOL_RESULT` debug frame carries `output_limit_exceeded`, `output_chars` and `output_limit_chars` in both cases.
- `code` — optional Python source for direct node-mode execution via the `run(handler)` contract
- `tool_name` — optional tool-mode name; defaults to `execute_python`
- `tool_mode` — `null` (default) infers the mode from `code`; `true` with `code` makes a fixed tool; `false` forces node mode
- `tool_description` — fixed-tool description (default "Run the configured Python function with structured arguments.")
- `tool_parameters` — fixed-tool JSON Schema of the arguments
- `approval` — tool modes only: `{"rejection": ..., "message"?: ...}`; each call waits for a person's approval ([RESUMABLE_RUNS.md](../wiki/RESUMABLE_RUNS.md)). On a graph step it is a build error.
- `handles` — supports `safety_mode`, `timeout`, `max_output_chars`, and `output`

## Important behavior

- wraps MagicLLM's `PythonExecutor`
- warns when `safety_mode == "in_process"` because arbitrary code execution is then enabled
- commonly acts as a tool provider for an `llm` node
- with `data.code`, all non-config input handles become entries in the `handler` dict passed to `run(handler)`
- build skips automatic LLM tool-handle assignment for node-mode `python_exec`

## Example

```json
{
  "id": "pytool",
  "type": "python_exec",
  "data": {
    "safety_mode": "subprocess",
    "timeout": 20
  }
}
```

Node-mode example:

```json
{
  "id": "py-node",
  "type": "python_exec",
  "data": {
    "code": "def run(handler):\n    return handler.get('value', 0) + 1"
  }
}
```
