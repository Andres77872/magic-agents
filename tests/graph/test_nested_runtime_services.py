"""Nested JSON graphs retain host runtime services, history and custom handles."""

from magic_agents.agt_flow import build, create_node
from magic_agents.vector_storage import InMemoryVectorDB


def _child_graph():
    return {
        'schema_version': 2,
        'nodes': [
            {'id': 'child-input', 'type': 'user_input'},
            {'id': 'child-memory', 'type': 'memory'},
            {'id': 'child-chat', 'type': 'chat'},
            {'id': 'child-llm', 'type': 'llm'},
            {'id': 'model', 'type': 'client', 'data': {'engine': 'openai', 'model': 'test'}},
        ],
        'edges': [{'source': 'model', 'sourceHandle': 'client', 'target': 'child-llm', 'targetHandle': 'client'}],
    }


def test_inner_graph_inherits_host_dependencies_and_takes_history_by_wire():
    definition = {'schema_version': 2,
        'nodes': [
            {'id': 'input', 'type': 'user_input'},
            {'id': 'inner', 'type': 'inner', 'data': {'flow': _child_graph()}},
        ],
        'edges': [
            {'source': 'input', 'sourceHandle': 'message', 'target': 'inner', 'targetHandle': 'input'},
            {'source': 'input', 'sourceHandle': 'history', 'target': 'inner', 'targetHandle': 'history'},
        ],
    }
    vector_db, embedding = InMemoryVectorDB(), object()
    history = [{'role': 'user', 'content': 'Remember the project context'}]
    graph = build(definition, message='current', history_messages=history, deps={
        'child-memory': {'vector_db': vector_db, 'embedding_client': embedding, 'history_messages': history},
    })
    nested = graph.nodes['inner'].inner_graph
    memory = nested.nodes['child-memory']
    assert memory._vector_db is vector_db
    assert memory._embedding_client is embedding
    assert memory._history_messages == history
    # The child receives history only after the explicit history edge fires.
    assert nested.nodes['child-chat']._history_messages == []
    assert nested.nodes['child-llm']._history_messages == []
    assert [(e.source, e.sourceHandle, e.target, e.targetHandle) for e in graph.edges
            if e.target == 'inner' and e.sourceHandle == 'handle_user_history'] == [('input', 'handle_user_history', 'inner', 'handle_inner_history')]


def test_chat_factory_preserves_json_handle_overrides():
    chat = create_node({
        'id': 'chat', 'type': 'chat',
        'data': {'handles': {'user_message': 'custom-message', 'output': 'custom-chat'}},
    }, load_chat=None)
    assert chat.INPUT_HANDLER_USER_MESSAGE == 'custom-message'
    assert chat.OUTPUT_HANDLE == 'custom-chat'
