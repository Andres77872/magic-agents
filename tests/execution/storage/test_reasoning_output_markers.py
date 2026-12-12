"""Visible-output markers of an llm whose reply streams reasoning.

Reasoning goes to the run's 'reasoning' events, marked under their own
response identity: the markers of the 'content' events never count it, so a
consumer that resumes from committed offsets keeps working whether or not it
reads the reasoning events.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from magic_agents.agt_flow import build
from magic_agents.execution.reactive_executor import execute_graph_reactive
from magic_agents.execution.recorder import current_scope
from tests.execution.storage.test_recorder import Store, config
from tests.support.openai_wire import OpenAIWire, chunks, llm_graph

pytestmark = pytest.mark.asyncio

REPLY = chunks({'reasoning_content': 'Think '}, {'reasoning_content': 'hard.'}, {'content': 'Li'},
               {'reasoning_content': ' More.', 'content': 'ma'})


class LlmStore(Store):
    # The state size bound core LLM storage checks responses against.
    limits = SimpleNamespace(max_state_bytes=1_000_000)


def marker_of(event):
    extras = dict(event['content'].extras or {})
    return extras.pop('native_execution_output')


@pytest.mark.parametrize('read_reasoning', [False, True])
async def test_content_markers_never_count_reasoning(monkeypatch, read_reasoning):
    OpenAIWire(REPLY).install(monkeypatch)
    built = build(copy.deepcopy(llm_graph({'stream': True})), message='hi')
    store = LlmStore()
    text, reasoning, ids = '', '', {'content': set(), 'reasoning': set()}
    async for event in execute_graph_reactive(built, runtime_config=config(store)):
        kind = event.get('type')
        if kind not in ('content', 'reasoning') or (kind == 'reasoning' and not read_reasoning):
            continue
        marker = marker_of(event)
        ids[kind].add(marker['response_id'])
        delta = event['content'].choices[0].delta
        # The consumer's own resume filter (api.magic_llm), then its commit.
        part, thought, offsets = current_scope().filter_visible_output(
            delta.content or '', delta.reasoning_content or '', marker)
        text, reasoning = text + part, reasoning + thought
        await current_scope().commit_visible_output(assistant_message_id='message', assistant_text=text,
                                                    reasoning=reasoning, **offsets)
    assert text == 'Lima'
    assert reasoning == ('Think hard. More.' if read_reasoning else '')
    assert len(ids['content']) == 1
    if read_reasoning:
        assert len(ids['reasoning']) == 1 and ids['reasoning'] != ids['content']
    assert store.output.assistant_text == 'Lima'
