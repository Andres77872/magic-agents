# Build and run a graph

Use [Graph JSON version 2](GRAPH_FORMAT_V2.md) for the root graph, embedded
flows and graph references. Save one complete example as `graph.json`.

## Echo a message

```json
{
  "schema_version": 2,
  "nodes": [
    {"id": "ask", "type": "user_input"},
    {"id": "format", "type": "parser", "data": {"text": "Received {{ question }}"}},
    {"id": "finish", "type": "end", "data": {"output": "reply"}}
  ],
  "edges": [
    {"id": "prompt", "source": "ask", "sourceHandle": "message", "target": "format", "targetHandle": "question"},
    {"id": "answer", "source": "format", "sourceHandle": "text", "target": "finish", "targetHandle": "input"}
  ]
}
```

Load the graph in Python. No provider credentials are needed. The final line reads the End node’s internal input after execution.

```python
import asyncio
import json
from pathlib import Path

from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.spec import graph_interface, validate_spec

spec = json.loads(Path("graph.json").read_text())
assert not validate_spec(spec)
print(graph_interface(spec))

async def main():
    graph = build(spec, message="hello")
    async for event in run_agent(graph):
        print(event)
    print(graph.nodes["finish"].inputs["handle_flow_input"])

asyncio.run(main())
```

## Process each item in a list

For this graph use `message='["red", "green", "blue"]'` in the same Python
example. Feed a JSON array into `loop.list`. Connect `loop.item` to the body
and return the body's result to `loop.loop`. The `end` output carries the
completed list. A loop without a list reports `REQUIRED_INPUT`.

```json
{
  "schema_version": 2,
  "nodes": [
    {"id": "ask", "type": "user_input"},
    {"id": "each", "type": "loop"},
    {"id": "format", "type": "parser", "data": {"text": "{{ color | upper }}"}},
    {"id": "finish", "type": "end", "data": {"output": "colors"}}
  ],
  "edges": [
    {"id": "items", "source": "ask", "sourceHandle": "message", "target": "each", "targetHandle": "list"},
    {"id": "next", "source": "each", "sourceHandle": "item", "target": "format", "targetHandle": "color"},
    {"id": "result", "source": "format", "sourceHandle": "text", "target": "each", "targetHandle": "loop"},
    {"id": "all", "source": "each", "sourceHandle": "end", "target": "finish", "targetHandle": "input"}
  ]
}
```

## More examples

- [Model connections and tools](GRAPH_FORMAT_V2.md#complete-example-an-agent-loop-with-tools)
- [Graph references and named ports](CUSTOM_NODES.md)
- [Executable examples](../../library/examples/)
- [Test fixtures](../../tests/fixtures/graphs/)
