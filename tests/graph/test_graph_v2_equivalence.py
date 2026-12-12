"""Migration does not change behavior: each tracked version 1 graph fixture
(``tests/fixtures/graphs/v1``) runs the same through the build() bridge as its
tracked version 2 file and as its ``migrate_v1_to_v2`` form.

Both runs use the same scripted provider; the event streams (less run ids,
timestamps and durations), the clients built and every provider request
(messages, tools, options) must be identical.
"""
import asyncio
import copy
import json

import pytest

from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.spec import migrate_v1_to_v2, validate_spec
from tests.support import FIXTURE_GRAPHS, load_fixture_graph, load_v1_fixture_graph
from tests.support.scripted_llm import ScriptedProvider

FIXTURES = sorted(path.name for path in FIXTURE_GRAPHS.glob('*.json'))
VOLATILE = frozenset({'timestamp', 'run_id', 'parent_run_id', 'duration_ms', 'elapsed_ms', 'started_at',
                      'ended_at', 'created', 'id'})


def normalized(value):
    if hasattr(value, 'model_dump'):
        value = value.model_dump()
    if isinstance(value, dict):
        return {key: normalized(item) for key, item in value.items() if key not in VOLATILE}
    if isinstance(value, (list, tuple)):
        return [normalized(item) for item in value]
    return value


def run(spec):
    # The deep research planner parses JSON; every other llm takes any text.
    provider = ScriptedProvider(text=json.dumps({'queries': []}), stream=('final ', 'answer'))

    async def go():
        with provider.installed():
            graph = build(copy.deepcopy(spec), message='What is new?')
            return [normalized(event) async for event in run_agent(graph)]

    events = asyncio.run(go())
    return events, provider


def test_every_fixture_is_covered():
    assert FIXTURES == ['browsing.json', 'browsing_provider_fallback.json', 'deep_research.json', 'image.json']


@pytest.mark.parametrize('name', FIXTURES)
def test_a_version_1_fixture_and_its_migration_run_identically(name):
    v1 = load_v1_fixture_graph(name)
    v1_events, v1_provider = run(v1)
    assert v1_provider.requests, f'{name}: no provider request was made'
    assert [event['type'] for event in v1_events].count('content') >= 1

    for v2 in (migrate_v1_to_v2(v1), load_fixture_graph(name)):
        assert validate_spec(v2) == []
        v2_events, v2_provider = run(v2)
        assert v2_provider.clients == v1_provider.clients
        assert v2_provider.requests == v1_provider.requests
        assert json.dumps(v2_events, sort_keys=True, default=str) == json.dumps(v1_events, sort_keys=True, default=str)
