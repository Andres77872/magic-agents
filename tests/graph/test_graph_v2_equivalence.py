"""Building and reloading a graph must preserve its provider requests and event stream."""
import asyncio
import copy
import json

import pytest

from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.spec import validate_spec
from tests.support import FIXTURE_GRAPHS, load_fixture_graph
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
def test_a_graph_runs_identically_after_json_round_trip(name):
    spec = load_fixture_graph(name)
    assert validate_spec(spec) == []
    events, provider = run(spec)
    assert provider.requests, f'{name}: no provider request was made'
    assert [event['type'] for event in events].count('content') >= 1

    again, replay = run(json.loads(json.dumps(spec, sort_keys=True)))
    assert replay.clients == provider.clients
    assert replay.requests == provider.requests
    assert json.dumps(again, sort_keys=True, default=str) == json.dumps(events, sort_keys=True, default=str)
