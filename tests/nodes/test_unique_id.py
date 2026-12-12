"""The ``unique_id`` node: a new random UUID (version 4) each time it runs."""
from __future__ import annotations

import uuid

import pytest

from tests.support.openai_wire import edge, failures, node, run

pytestmark = pytest.mark.asyncio


def is_uuid4(value) -> bool:
    try:
        parsed = uuid.UUID(value)
    except (TypeError, ValueError, AttributeError):
        return False
    return parsed.version == 4 and str(parsed) == value


def two_ids_graph() -> dict:
    return {'schema_version': 2, 'nodes': [
        node('in', 'user_input'), node('first', 'unique_id'), node('second', 'unique_id'),
        node('out-first', 'end', {'output': 'first'}), node('out-second', 'end', {'output': 'second'}),
    ], 'edges': [
        edge('a', 'first', 'id', 'out-first', 'input'), edge('b', 'second', 'id', 'out-second', 'input'),
    ]}


def ids(built) -> list:
    return [built.nodes[end].inputs.get('handle_flow_input') for end in ('out-first', 'out-second')]


async def test_each_node_and_each_run_has_a_new_id():
    first_run, events = await run(two_ids_graph())
    assert failures(events) == []
    second_run, _ = await run(two_ids_graph())
    values = ids(first_run) + ids(second_run)
    assert all(is_uuid4(value) for value in values)
    assert len(set(values)) == 4


async def test_a_trigger_value_is_not_used():
    spec = {'schema_version': 2, 'nodes': [
        node('in', 'user_input'), node('make', 'unique_id'), node('out', 'end', {'output': 'id'}),
    ], 'edges': [edge('t', 'in', 'message', 'make', 'input'), edge('o', 'make', 'id', 'out', 'input')]}
    built, events = await run(spec, message='not an id')
    assert failures(events) == []
    assert is_uuid4(built.nodes['out'].inputs.get('handle_flow_input'))
