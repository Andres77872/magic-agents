# `client`

## Purpose

Construct and yield a `MagicLLM` client instance.

## Runtime class

- `NodeClientLLM`
- model: `ClientNodeModel`

## Version 2

Graph JSON version 2 edges use these port names ([GRAPH_FORMAT_V2.md](../wiki/GRAPH_FORMAT_V2.md)). The `handle…` names elsewhere on this page are the internal names that version 1 graphs used; `build()` translates.

| Direction | Port | Type | Notes |
| --- | --- | --- | --- |
| in | `model` | TEXT | one edge |
| in | `engine` | TEXT | one edge |
| out | `client` | MODEL |  |

Version 1 field aliases, rejected in version 2: `provider` → `engine`, `config` → `api_info`, `credentials` → `api_info`, `model_name` → `model`.

`data: {"ref": "<role>"}` is a client by role: the caller binds the role with `build(spec, clients={"<role>": {"engine": ..., "model": ..., "api_info": ..., ...}})`. The binding also sets `max_tokens`, `temperature`, `top_p`, `reasoning_effort` and `timeout` of every llm this client feeds, and `max_messages`, `max_input_tokens` and `truncation_strategy` of the chat nodes feeding those llms. An unbound role is a build error naming it. Concrete clients (`engine`, `model`, `api_info`) are still allowed. Version 1 `client_binding` becomes `ref`.

## Default output

- `handle-client-provider`

## Runtime-overridable inputs

- `handle-client-engine`
- `handle-client-model`

## Important behavior

- aliases `provider -> engine`, `config/credentials -> api_info`, `model_name -> model`
- runtime input handles can override `engine` and `model` before client creation/yield
- resolves `{{env.NAME}}` in API info and extra data
- maps `api_key` to `private_key` when needed for MagicLLM
- `endpoint: "responses"` selects `/responses` for `engine: "openai"`;
  `"chat_completions"` selects `/chat/completions` (the default)
- an explicit node endpoint overrides `api_info.endpoint` and `extra_data.endpoint`;
  omitted values preserve nested configuration and existing graphs
- use Responses for reasoning with function tools, including GPT-6 Luna;
  compatible providers must implement the selected endpoint
- yields a debug configuration error instead of crashing on client init failure

## Example

```json
{
  "id": "openai-client",
  "type": "client",
  "data": {
    "engine": "openai",
    "model": "gpt-4o-mini",
    "api_info": {"api_key": "{{env.OPENAI_API_KEY}}"}
  }
}
```
