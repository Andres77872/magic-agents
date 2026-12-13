"""Every complete JSON graph in the runtime documentation uses the public contract."""
import json
import re
from pathlib import Path

import pytest

from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.library import standard_library
from magic_agents.spec import validate_spec

DOCS = Path(__file__).resolve().parents[2] / 'docs'
BLOCK = re.compile(r'^```json\n(.*?)\n```', re.MULTILINE | re.DOTALL)


def graph_examples(path):
    for match in BLOCK.finditer(path.read_text(encoding='utf-8')):
        try:
            value = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue  # snippets with placeholders
        if isinstance(value, dict):
            graph = value.get('content', value)
            if isinstance(graph, dict) and 'nodes' in graph and 'edges' in graph:
                yield value


def test_all_documented_graphs_use_public_ports_and_current_schema():
    library = standard_library()
    checked = []
    for path in sorted(DOCS.rglob('*.md')):
        for i, graph in enumerate(graph_examples(path)):
            errors = validate_spec(graph, graphs=library)
            assert not errors, (path, i, errors)
            checked.append(path)
    assert DOCS / 'wiki/GRAPH_FORMAT_V2.md' in checked


@pytest.mark.asyncio
@pytest.mark.parametrize('index, message, expected', [
    (0, 'hello', 'Received hello'),
    (1, '["red", "green", "blue"]', ['RED', 'GREEN', 'BLUE']),
])
async def test_quick_start_graphs_run_as_documented(index, message, expected):
    examples = list(graph_examples(DOCS / 'wiki/GRAPH_FORMAT.md'))
    graph = build(examples[index], message=message)
    async for _ in run_agent(graph):
        pass
    assert graph.nodes['finish'].inputs['handle_flow_input'] == expected
