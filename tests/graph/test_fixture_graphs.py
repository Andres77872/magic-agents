"""Contract checks for every tracked graph fixture in ``tests/fixtures/graphs``.

These graphs are linked from the docs as complete authored examples, so they
must stay credential-free and build without error diagnostics. They are graph
JSON version 2; ``tests/fixtures/graphs/v1`` keeps their version 1 originals
as the fixtures of the build() bridge.
"""

import json
import re

import pytest

from magic_agents.agt_flow import build
from magic_agents.execution.event_dispatcher import GraphEventDispatcher
from magic_agents.spec import migrate_v1_to_v2
from magic_agents.spec import validate_spec
from tests.support import FIXTURE_GRAPHS, V1_FIXTURE_GRAPHS, load_fixture_graph, load_v1_fixture_graph

FIXTURES = sorted(path.name for path in FIXTURE_GRAPHS.glob("*.json"))

# Real provider credentials have recognizable shapes; placeholders such as
# ``{{env.JINA_API_KEY}}`` are the only allowed way to reference a secret.
CREDENTIAL_PATTERNS = [
    re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}"),
    re.compile(r"\bsk-or-v1-[0-9a-f]{20,}"),
    re.compile(r"\bjina_[A-Za-z0-9]{20,}"),
    re.compile(r"Bearer\s+(?!\{\{env\.)[A-Za-z0-9_-]{16,}"),
]


ENV_PLACEHOLDER = re.compile(r"\{\{\s*env\.[A-Z0-9_]+\s*\}\}")


def _content(graph):
    return graph.get("content", graph)


def test_fixture_set_is_the_documented_one():
    assert FIXTURES == ["browsing.json", "browsing_provider_fallback.json", "deep_research.json", "image.json"]
    assert sorted(path.name for path in V1_FIXTURE_GRAPHS.glob("*.json")) == FIXTURES


@pytest.mark.parametrize("name", FIXTURES)
def test_fixture_is_a_strictly_valid_version_2_graph(name):
    graph = load_fixture_graph(name)
    assert graph["schema_version"] == 2
    assert validate_spec(graph) == []


@pytest.mark.parametrize("directory", [FIXTURE_GRAPHS, V1_FIXTURE_GRAPHS], ids=["v2", "v1"])
@pytest.mark.parametrize("name", FIXTURES)
def test_fixture_contains_no_embedded_credentials(name, directory):
    text = (directory / name).read_text(encoding="utf-8")
    graph = json.loads(text)

    assert [pattern.pattern for pattern in CREDENTIAL_PATTERNS if pattern.search(text)] == []
    for node in _content(graph)["nodes"]:
        if node["type"] == "client":
            api_key = (node.get("data", {}).get("api_info") or {}).get("api_key")
            assert api_key is None or ENV_PLACEHOLDER.fullmatch(api_key), node["id"]


@pytest.mark.parametrize("name", FIXTURES)
def test_fixture_builds_with_clean_contract_and_preserved_edge_identity(name):
    authored = _content(load_fixture_graph(name))
    graph = build(load_fixture_graph(name), message="hello", load_chat=None)

    assert graph.contract_report.mode == "warn"
    assert graph.get_contract_errors() == []
    assert [e for e in (graph._validation_errors or []) if e.get("severity") != "warning"] == []
    built_ids = [edge.id for edge in graph.edges]
    assert len(built_ids) == len(set(built_ids))
    assert {edge["id"] for edge in authored["edges"]} <= set(built_ids)

    dispatcher = GraphEventDispatcher(graph.nodes, graph.edges)
    control_edges = set(dispatcher.invocation_control.connections)
    for node_id in graph.nodes:
        # Lifecycle-Hook control connections (child calls) are invoked on
        # demand, never awaited; edge-hook triggers are extra virtual inputs.
        incoming = {edge.id for edge in graph.edges if edge.target == node_id} - control_edges
        expected = dispatcher.get_tracker(node_id).expected_edges
        assert incoming <= expected, node_id
        assert all(edge_id.startswith("__edge_hook__:") for edge_id in expected - incoming), node_id


@pytest.mark.parametrize("name", FIXTURES)
def test_version_1_fixture_carries_one_deprecation_notice_and_its_migration_none(name):
    # The bridge fixtures are graph JSON version 1; build() migrates them and says so once.
    graph_def = load_v1_fixture_graph(name)
    graph_def["contract_config"] = {"mode": "off"}  # version 1 only; the migration drops it

    v1 = build(graph_def, message="hello", load_chat=None)
    v2 = build(migrate_v1_to_v2(graph_def), message="hello", load_chat=None)

    def notices(graph):
        return [d for d in graph.contract_report.diagnostics if d["code"] == "GRAPH_FORMAT_V1_DEPRECATED"]

    assert [d["severity"] for d in notices(v1)] == ["info"]
    assert notices(v2) == []
    assert v1.contract_report.mode == v2.contract_report.mode == "warn"


def test_deep_research_exposes_its_fetch_nodes_as_llm_tools():
    authored = _content(load_fixture_graph("deep_research.json"))
    fetch_nodes = {n["id"]: n["data"] for n in authored["nodes"] if n["type"] == "fetch"}
    llm_ids = {n["id"] for n in authored["nodes"] if n["type"] == "llm"}

    graph = build(load_fixture_graph("deep_research.json"), message="research", load_chat=None)

    assert len(fetch_nodes) >= 2
    assert all(data.get("tool_mode") is True and data.get("tool_name") for data in fetch_nodes.values())
    tool_edges = [e for e in graph.edges if e.source in fetch_nodes and e.target in llm_ids]
    assert {e.source for e in tool_edges} == set(fetch_nodes)
    assert all(e.targetHandle.startswith("handle-tool-definition-") for e in tool_edges)
