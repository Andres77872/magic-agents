"""A parser variable is used as it arrives: text stays text. Its text is parsed as
JSON when the variable is fed by a JSON-typed output or listed in ``parse_json``.
A version 1 graph keeps parsing a variable its template reads as JSON (the migrator
lists those); a variable it only writes out (``{{ v }}``) is text.

Built with build() and run with run_agent().
"""
from __future__ import annotations

import copy

import pytest

from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.spec import migrate_v1_to_v2

pytestmark = pytest.mark.asyncio

TEXT = '{"name": "Ada", "n": 1}'


def node(node_id, node_type, data=None):
    return {'id': node_id, 'type': node_type, **({'data': data} if data is not None else {})}


def edge(edge_id, source, source_port, target, target_port):
    return {'id': edge_id, 'source': source, 'sourceHandle': source_port, 'target': target, 'targetHandle': target_port}


def graph(parser_data, *, feed=('in', 'message')):
    nodes = [node('in', 'user_input'), node('p', 'parser', parser_data), node('out', 'end', {'output': 'text'})]
    if feed[0] != 'in':
        nodes.append(node(feed[0], 'user_input', {'input': feed[0], 'port': 'JSON'}))
    return {'schema_version': 2, 'nodes': nodes,
            'edges': [edge('a', feed[0], feed[1], 'p', 'v'), edge('b', 'p', 'text', 'out', 'input')]}


async def rendered(spec, **kwargs):
    built = build(copy.deepcopy(spec), **kwargs)
    events = [event async for event in run_agent(built)]
    assert not [event for event in events if event.get('type') == 'debug'
                and isinstance(event.get('content'), dict) and event['content'].get('error_type')]
    return built.nodes['out'].inputs['handle_flow_input']


async def test_a_text_variable_stays_text():
    assert await rendered(graph({'text': '{{ v | tojson }}'}), message=TEXT) == \
        '"{\\"name\\": \\"Ada\\", \\"n\\": 1}"'


async def test_a_variable_listed_in_parse_json_is_parsed():
    assert await rendered(graph({'text': '{{ v.name }} {{ v.n + 1 }}', 'parse_json': ['v']}), message=TEXT) == 'Ada 2'


async def test_a_listed_variable_whose_text_is_not_json_stays_the_text():
    assert await rendered(graph({'text': '{{ v }}', 'parse_json': ['v']}), message='plain words') == 'plain words'


async def test_a_variable_fed_by_a_json_output_is_parsed():
    spec = graph({'text': '{{ v.name }}'}, feed=('payload', 'value'))
    assert await rendered(spec, message='hi', inputs={'payload': TEXT}) == 'Ada'
    assert await rendered(spec, message='hi', inputs={'payload': {'name': 'Bo'}}) == 'Bo'


def v1_parser(template):
    return {'nodes': [{'id': 'in', 'type': 'user_input'},
                      {'id': 'p', 'type': 'parser', 'data': {'text': template}},
                      {'id': 'out', 'type': 'end'}],
            'edges': [edge('a', 'in', 'handle_user_message', 'p', 'handle_parser_input_0'),
                      edge('b', 'p', 'handle_parser_output', 'out', 'handle_flow_input')]}


def parse_json_of(v1):
    return next(n for n in migrate_v1_to_v2(v1)['nodes'] if n['id'] == 'p')['data'].get('parse_json')


@pytest.mark.parametrize('template,message,expected', [
    ('{{ handle_parser_input_0.name }}', TEXT, 'Ada'),
    ("{{ handle_parser_input_0['n'] + 1 }}", TEXT, '2'),
    ('{% for key in handle_parser_input_0 %}{{ key }};{% endfor %}', TEXT, 'name;n;'),
    ('{% if handle_parser_input_0 %}yes{% else %}no{% endif %}', 'false', 'no'),
    ('{{ handle_parser_input_0 | tojson }}', TEXT, '{"name": "Ada", "n": 1}'),
])
async def test_a_version_1_parser_that_reads_a_variable_as_json_keeps_parsing_it(template, message, expected):
    v1 = v1_parser(template)
    assert parse_json_of(v1) == ['handle_parser_input_0']
    assert await rendered(v1, message=message) == await rendered(migrate_v1_to_v2(v1), message=message) == expected


async def test_a_version_1_variable_only_written_out_is_text():
    """Version 1 turned JSON-looking text written as ``{{ v }}`` into a Python repr; the migrated graph writes the text."""
    v1 = v1_parser('Said: {{ handle_parser_input_0 }}')
    assert parse_json_of(v1) is None
    assert await rendered(v1, message=TEXT) == 'Said: ' + TEXT


async def test_a_version_1_template_that_does_not_parse_keeps_every_variable_parsed():
    assert parse_json_of(v1_parser('{{ handle_parser_input_0 ')) == ['handle_parser_input_0']


async def test_a_variable_edge_is_a_known_port_of_the_parser(caplog):
    built = build(graph({'text': '{{ v }}'}), message='x')
    assert [d.get('code') for d in built._validation_errors or []] == []
    assert 'not in canonical registry' not in caplog.text


# ── a JSON output ──────────────────────────────────────────────────────────


async def test_a_parser_whose_port_is_json_gives_the_value_its_text_renders():
    from magic_agents.spec import graph_interface
    spec = graph({'text': '{"url": {{ v.name | tojson }}, "n": {{ v.n }}, "tags": ["a"]}', 'port': 'JSON',
                  'parse_json': ['v']})
    value = await rendered(spec, message=TEXT)
    assert value == {'url': 'Ada', 'n': 1, 'tags': ['a']} and list(value) == ['url', 'n', 'tags']
    assert graph_interface(spec)['outputs'] == [{'name': 'text', 'port': 'JSON', 'node_id': 'out'}]
    # Text stays the default.
    assert graph_interface(graph({'text': '{{ v }}'}))['outputs'][0]['port'] == 'TEXT'


async def test_a_json_parser_whose_text_is_not_json_fails():
    built = build(copy.deepcopy(graph({'text': 'plain {{ v }}', 'port': 'JSON'})), message='words')
    events = [event async for event in run_agent(built)]
    (failure,) = [event['content'] for event in events if event.get('type') == 'debug'
                  and isinstance(event.get('content'), dict) and event['content'].get('error_type')]
    assert failure['node_id'] == 'p' and 'not JSON' in failure['error_message']
    assert built.nodes['out'].inputs.get('handle_flow_input') is None


async def test_a_parser_port_is_text_or_json():
    from magic_agents.spec.errors import GraphValidationError
    with pytest.raises(GraphValidationError):
        build(copy.deepcopy(graph({'text': '{{ v }}', 'port': 'IMAGE'})), message='x')
