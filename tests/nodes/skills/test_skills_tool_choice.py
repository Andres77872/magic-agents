"""Skills with a forced tool choice.

A Skills catalog is only usable when the model may call ``skills_load``. A tool
choice that rules it out (``none``, or one named tool other than
``skills_load``) is a conflict; ``required``/``any`` leave it callable and run.
On a model that rejects forced tool use, magic-llm sends ``auto`` instead and
reports the change in ``request_adjustments`` (on the content events).
"""
from __future__ import annotations

import pytest

from tests.support.openai_wire import OpenAIWire, call, failures, llm_graph, node, of_type, out, reply, run

pytestmark = pytest.mark.asyncio

SKILL = {'id': 'release-notes', 'name': 'release-notes', 'description': 'Write clear release notes',
         'prompt': 'PRIVATE_SKILL_BODY', 'props': {}}


def skills_graph(tool_choice, *, model='fake'):
    spec = llm_graph({'stream': False, 'extra_data': {'tool_choice': tool_choice}}, model=model)
    spec['nodes'].append(node('skills', 'skills', {'schema_version': 1, 'skills': [SKILL]}))
    spec['edges'].append({'id': 'e-skills', 'source': 'skills', 'sourceHandle': 'skills',
                          'target': 'llm', 'targetHandle': 'skills'})
    return spec


async def test_required_on_a_model_that_rejects_forced_tool_use_runs_with_auto(monkeypatch):
    wire = OpenAIWire(reply(None, calls=[call('c1', 'skills_load', {'skill_ids': ['release-notes']})]),
                      reply('Notes written.', response_id='reply-2')).install(monkeypatch)
    built, events = await run(skills_graph('required', model='claude-sonnet-5-5'))
    assert failures(events) == []
    assert [request['tool_choice'] for request in wire.requests] == ['auto', 'auto']
    assert out(built, 'handle_generated_content') == 'Notes written.'
    (frame,) = of_type(events, 'content')
    assert frame['content'].extras['request_adjustments'][0] == {
        'option': 'tool_choice', 'requested': 'required', 'sent': 'auto', 'reason': 'model_rejects_forced_tool_use'}


async def test_required_on_a_model_that_accepts_it_is_sent_as_required(monkeypatch):
    wire = OpenAIWire(reply(None, calls=[call('c1', 'skills_load', {'skill_ids': ['release-notes']})]),
                      reply('Notes written.', response_id='reply-2')).install(monkeypatch)
    _, events = await run(skills_graph('required'))
    assert failures(events) == []
    assert wire.requests[0]['tool_choice'] == 'required'
    assert 'skills_load' in [tool['function']['name'] for tool in wire.requests[0]['tools']]


async def test_forcing_skills_load_by_name_is_allowed(monkeypatch):
    wire = OpenAIWire(reply(None, calls=[call('c1', 'skills_load', {'skill_ids': ['release-notes']})]),
                      reply('Notes written.', response_id='reply-2')).install(monkeypatch)
    _, events = await run(skills_graph({'type': 'function', 'function': {'name': 'skills_load'}}))
    assert failures(events) == []
    assert wire.requests[0]['tool_choice'] == {'type': 'function', 'function': {'name': 'skills_load'}}


@pytest.mark.parametrize('choice, message', [
    ('none', "Skills need the model to be able to call skills_load; tool_choice 'none' allows no tool call"),
    ({'type': 'function', 'function': {'name': 'other_tool'}},
     "Skills need the model to be able to call skills_load; tool_choice forces the tool 'other_tool'"),
])
async def test_a_choice_that_rules_out_skills_load_is_a_conflict(monkeypatch, choice, message):
    wire = OpenAIWire().install(monkeypatch)
    _, events = await run(skills_graph(choice))
    (failure,) = [item for item in failures(events) if item.get('node_id') == 'llm']
    assert failure['error_code'] == 'SKILLS_TOOL_CONFLICT'
    assert failure['error_message'] == message
    assert wire.requests == []
