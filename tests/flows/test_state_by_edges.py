"""State is values on edges: nodes read a structured value, write a new one, and a
custom node receives it from its parent and returns its update by named ports.

There is no separate state store: every read and write is an edge the graph
shows. Built with build() and run with run_agent(); no provider is called.
"""
import copy

from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.util.aio import wait_for
from tests.support.openai_wire import edge, node


def counter():
    """A custom node: named JSON input ``state`` -> named JSON output ``state`` with ``count`` + 1."""
    return {
        'schema_version': 2,
        'nodes': [
            node('state', 'user_input', {'input': 'state', 'port': 'JSON'}),
            node('bump', 'python_exec', {'code': (
                'def run(handler):\n'
                '    state = dict(handler["state"])\n'
                '    state["count"] = state["count"] + 1\n'
                '    return state\n')}),
            node('out', 'end', {'output': 'state'}),
        ],
        'edges': [edge('a', 'state', 'value', 'bump', 'state'), edge('b', 'bump', 'result', 'out', 'input')],
    }


async def test_a_custom_node_reads_the_parents_state_and_returns_its_update():
    spec = {
        'schema_version': 2,
        'nodes': [
            node('start', 'user_input', {'input': 'state', 'port': 'JSON'}),
            node('step', 'inner', {'flow': counter()}),
            node('again', 'inner', {'flow': counter()}),
            node('greet', 'parser', {'text': 'hello {{ s.user }}'}),
            node('report', 'parser', {'text': '{{ s.user }}: {{ s.count }}'}),
            node('out', 'end', {'output': 'report'}),
            node('out2', 'end', {'output': 'greeting'}),
        ],
        'edges': [
            # The same state value is read by a node and by a custom node.
            edge('e1', 'start', 'value', 'greet', 's'),
            edge('e2', 'start', 'value', 'step', 'state'),
            # Each update is a new value the next reader is wired to.
            edge('e3', 'step', 'state', 'again', 'state'),
            edge('e4', 'again', 'state', 'report', 's'),
            edge('e5', 'report', 'text', 'out', 'input'),
            edge('e6', 'greet', 'text', 'out2', 'input'),
        ],
    }
    graph = build(copy.deepcopy(spec), inputs={'state': {'user': 'ada', 'count': 1}})
    events = await wait_for(_drain(run_agent(graph)), 20)

    assert not [event for event in events if event.get('type') == 'debug' and event['content'].get('error_type')]
    assert graph.nodes['again'].outputs['handle-inner-output-state']['content'] == {'user': 'ada', 'count': 3}
    assert graph.nodes['out'].inputs == {'handle_flow_input': 'ada: 3'}
    assert graph.nodes['out2'].inputs == {'handle_flow_input': 'hello ada'}


async def _drain(source):
    return [event async for event in source]
