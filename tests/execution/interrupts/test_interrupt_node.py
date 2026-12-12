"""The interrupt node: a run stops for an answer and a continuation goes on without repeating work."""
import copy

import pytest

from magic_agents import run_agent
from magic_agents.agt_flow import build
from magic_agents.events import parse_event
from magic_agents.execution.interrupts import InterruptError, pending_interrupts
from magic_agents.execution.storage import ExecutionRecord, ExecutionStorageError
from magic_agents.node_system.NodeParser import NodeParser
from magic_agents.spec import GraphValidationError
from tests.execution.interrupts.support import counting, last, requests, resume, start
from tests.support.openai_wire import OpenAIWire, edge, failures, node, reply


def v2(nodes, edges):
    return {'schema_version': 2, 'nodes': nodes, 'edges': edges}


def drafted(kind_data: dict) -> dict:
    """in -> llm (draft) -> ask (payload: the draft) -> parser using the answer -> end."""
    return v2([node('in', 'user_input'),
               node('model', 'client', {'engine': 'openai', 'model': 'fake', 'api_info': {'api_key': 'test-only'}}),
               node('llm', 'llm', {'stream': False}),
               node('ask', 'interrupt', kind_data),
               node('say', 'parser', {'text': 'answer={{ a }} draft={{ d }}'}),
               node('done', 'end')],
              [edge('e1', 'in', 'message', 'llm', 'message'), edge('e2', 'model', 'client', 'llm', 'client'),
               edge('e3', 'llm', 'content', 'ask', 'payload'), edge('e4', 'ask', 'answer', 'say', 'a'),
               edge('e5', 'llm', 'content', 'say', 'd'), edge('e6', 'say', 'text', 'done', 'input')])


async def test_a_run_stops_at_the_interrupt_and_its_continuation_does_not_repeat_the_model_call(monkeypatch):
    wire = OpenAIWire(reply('the draft')).install(monkeypatch)
    spec = drafted({'message': 'Which title?'})
    parsers = counting(monkeypatch, NodeParser)

    built, events, kept = await start(spec)
    assert failures(events) == [] and kept['state']['status'] == 'blocked'
    [request] = requests(events)
    assert request == {'interrupt_id': request['interrupt_id'], 'node_id': 'ask', 'node_path': ['ask'],
                       'kind': 'input', 'message': 'Which title?', 'schema': {'type': 'string'},
                       'payload': 'the draft'}
    assert parse_event(last(events)).content.interrupts[0].interrupt_id == request["interrupt_id"]
    assert pending_interrupts(ExecutionRecord.model_validate(kept)) == [request]
    # Nothing that depends on the interrupt ran; the run did not fail.
    assert parsers == [] and built.nodes['done'].inputs == {}
    assert [e['content']['data'] for e in events if e['type'] == 'debug'
            and e['content'].get('event_type') == 'INTERRUPTED'] == [request]
    assert len(wire.requests) == 1

    built, events, done = await resume(spec, kept, {request['interrupt_id']: 'Dawn'})
    assert failures(events) == [] and last(events)['type'] == 'run.completed'
    assert done['state']['status'] == 'completed'
    assert built.nodes['done'].inputs == {'handle_flow_input': 'answer=Dawn draft=the draft'}
    # The model's reply was replayed from the record, not asked again.
    assert len(wire.requests) == 1 and parsers == ['say']


async def test_an_approval_decision_routes_through_a_conditional(monkeypatch):
    OpenAIWire(reply('the draft'), reply('the draft')).install(monkeypatch)
    spec = drafted({'kind': 'approval', 'message': 'Publish?'})
    spec['nodes'] += [node('route', 'conditional', {'condition': '{{ decision }}'}),
                      node('yes', 'parser', {'text': 'published'}), node('no', 'parser', {'text': 'held'}),
                      node('out-yes', 'end', {'output': 'yes'}), node('out-no', 'end', {'output': 'no'})]
    spec['edges'] += [edge('r1', 'ask', 'decision', 'route', 'decision'),
                      edge('r2', 'route', 'approved', 'yes', 'v'), edge('r3', 'route', 'rejected', 'no', 'v'),
                      edge('r4', 'yes', 'text', 'out-yes', 'input'), edge('r5', 'no', 'text', 'out-no', 'input')]
    _, events, kept = await start(spec)
    [request] = requests(events)
    assert request['kind'] == 'approval' and request['schema']['required'] == ['approved']

    built, events, _ = await resume(spec, kept, {request['interrupt_id']: {'approved': False, 'message': 'not yet'}})
    assert failures(events) == []
    assert built.nodes['out-no'].inputs == {'handle_flow_input': 'held'} and built.nodes['out-yes'].inputs == {}
    assert built.nodes['say'].outputs['handle_parser_output']['content'] == (
        "answer={'approved': False, 'message': 'not yet'} draft=the draft")


def child_asking() -> dict:
    """A flow that drafts with its own llm, then asks for a title."""
    return v2([node('args', 'user_input'),
               node('model', 'client', {'engine': 'openai', 'model': 'fake', 'api_info': {'api_key': 'test-only'}}),
               node('llm', 'llm', {'stream': False}),
               node('ask', 'interrupt', {'kind': 'choice', 'message': 'Pick one', 'choices': ['short', 'long']}),
               node('say', 'parser', {'text': '{{ draft }} ({{ pick }})'}), node('done', 'end')],
              [edge('c1', 'args', 'message', 'llm', 'message'), edge('c2', 'model', 'client', 'llm', 'client'),
               edge('c3', 'llm', 'content', 'ask', 'payload'), edge('c4', 'ask', 'answer', 'say', 'pick'),
               edge('c5', 'llm', 'content', 'say', 'draft'), edge('c6', 'say', 'text', 'done', 'input')])


async def test_an_interrupt_inside_an_inner_flow_resumes_inside_it(monkeypatch):
    wire = OpenAIWire(reply('child draft')).install(monkeypatch)
    spec = v2([node('in', 'user_input'), node('sub', 'inner', {'flow': child_asking()}),
               node('after', 'parser', {'text': 'got {{ r }}'}), node('side', 'parser', {'text': 'side {{ m }}'}),
               node('done', 'end'), node('done-side', 'end', {'output': 'side'})],
              [edge('e1', 'in', 'message', 'sub', 'input'), edge('e2', 'sub', 'content', 'after', 'r'),
               edge('e3', 'after', 'text', 'done', 'input'), edge('e4', 'in', 'message', 'side', 'm'),
               edge('e5', 'side', 'text', 'done-side', 'input')])
    parsers = counting(monkeypatch, NodeParser)

    built, events, kept = await start(spec)
    [request] = requests(events)
    assert request['node_path'] == ['sub', 'ask'] and request['payload'] == 'child draft'
    assert request['schema'] == {'type': 'string', 'enum': ['short', 'long']}
    # A branch that does not depend on the interrupt finished; the one that does waits.
    assert parsers == ['side'] and built.nodes['done'].inputs == {}

    built, events, done = await resume(spec, kept, {request['interrupt_id']: 'short'})
    assert failures(events) == [] and done['state']['status'] == 'completed'
    assert built.nodes['done'].inputs == {'handle_flow_input': 'got child draft (short)'}
    assert len(wire.requests) == 1 and parsers == ['side', 'say', 'after']


def looping() -> dict:
    """A loop asking once per item; the aggregate joins the answers."""
    return v2([node('in', 'user_input'), node('items', 'text', {'text': '["a", "b", "c"]'}),
               node('loop', 'loop'),
               node('ask', 'interrupt', {'message': 'Rename this item'}),
               node('tag', 'parser', {'text': '{{ item }}={{ name }}'}),
               node('join', 'parser', {'text': "{{ all | join(',') }}"}), node('done', 'end')],
              [edge('e0', 'in', 'message', 'items', 'input'), edge('e1', 'items', 'text', 'loop', 'list'),
               edge('e2', 'loop', 'item', 'ask', 'payload'), edge('e3', 'ask', 'answer', 'tag', 'name'),
               edge('e4', 'loop', 'item', 'tag', 'item'), edge('e5', 'tag', 'text', 'loop', 'loop'),
               edge('e6', 'loop', 'end', 'join', 'all'), edge('e7', 'join', 'text', 'done', 'input')])


async def test_an_interrupt_in_a_loop_body_resumes_the_same_iteration(monkeypatch):
    spec = looping()
    parsers = counting(monkeypatch, NodeParser)
    built, events, kept = await start(spec)
    seen = []
    for answer in ('A', 'B', 'C'):
        [request] = requests(events)
        seen.append((request['payload'], request['interrupt_id']))
        built, events, kept = await resume(spec, kept, {request['interrupt_id']: answer})
        assert failures(events) == []
    assert [payload for payload, _ in seen] == ['a', 'b', 'c']
    assert len({key for _, key in seen}) == 3
    assert last(events)['type'] == 'run.completed' and kept['state']['status'] == 'completed'
    assert built.nodes['done'].inputs == {'handle_flow_input': 'a=A,b=B,c=C'}
    # Each item's parser ran once, in the continuation that answered it.
    assert parsers == ['tag', 'tag', 'tag', 'join']


def parallel() -> dict:
    return v2([node('in', 'user_input'), node('first', 'interrupt', {'message': 'First?'}),
               node('second', 'interrupt', {'message': 'Second?'}),
               node('both', 'parser', {'text': '{{ x }}+{{ y }}'}), node('done', 'end')],
              [edge('e1', 'in', 'message', 'first', 'payload'), edge('e2', 'in', 'message', 'second', 'payload'),
               edge('e3', 'first', 'answer', 'both', 'x'), edge('e4', 'second', 'answer', 'both', 'y'),
               edge('e5', 'both', 'text', 'done', 'input')])


async def test_parallel_interrupts_are_one_list_and_may_be_answered_one_at_a_time():
    spec = parallel()
    _, events, kept = await start(spec)
    pending = {request['node_id']: request['interrupt_id'] for request in requests(events)}
    assert set(pending) == {'first', 'second'}

    _, events, kept = await resume(spec, kept, {pending['first']: 'one'})
    assert [request['node_id'] for request in requests(events)] == ['second']
    assert requests(events)[0]['interrupt_id'] == pending['second']

    # The first answer was used: giving it again is refused, the record unchanged.
    with pytest.raises(InterruptError) as refused:
        await resume(spec, kept, {pending['first']: 'one'})
    assert refused.value.code == 'interrupt_already_answered'

    built, events, done = await resume(spec, kept, {pending['second']: 'two'})
    assert done['state']['status'] == 'completed'
    assert built.nodes['done'].inputs == {'handle_flow_input': 'one+two'}

    # A finished run cannot be continued again.
    with pytest.raises(ExecutionStorageError) as refused:
        await resume(spec, done, {pending['second']: 'two'})
    assert refused.value.code == 'execution_terminal'


async def test_an_answer_that_does_not_match_the_schema_or_an_unknown_id_is_refused_before_the_record_changes():
    spec = v2([node('in', 'user_input'),
               node('ask', 'interrupt', {'message': 'How many?', 'schema': {
                   'type': 'object', 'properties': {'n': {'type': 'integer'}}, 'required': ['n']}}),
               node('done', 'end')],
              [edge('e1', 'in', 'message', 'ask', 'payload'), edge('e2', 'ask', 'answer', 'done', 'input')])
    _, events, kept = await start(spec)
    [request] = requests(events)
    for answers, code in (({request['interrupt_id']: {'n': 'many'}}, 'interrupt_answer_invalid'),
                          ({'not-an-interrupt': {'n': 1}}, 'interrupt_unknown')):
        record = ExecutionRecord.model_validate(kept)
        from magic_agents.execution.memory_store import MemoryExecutionStore
        from magic_agents.hooks.runtime_config import RuntimeConfig
        store = MemoryExecutionStore([record])
        with pytest.raises(InterruptError) as refused:
            async for _ in run_agent(build(copy.deepcopy(spec), message='hi'), resume=answers,
                                     hooks=RuntimeConfig(execution_store=store, execution_snapshot=record.snapshot,
                                                         execution_restore=record)):
                pass
        assert refused.value.code == code
        assert (await store.load(record.snapshot.identity)).version == record.version

    built, _, done = await resume(spec, kept, {request['interrupt_id']: {'n': 3}})
    assert done['state']['status'] == 'completed' and built.nodes['done'].inputs == {'handle_flow_input': {'n': 3}}


async def test_without_an_execution_store_a_graph_that_can_interrupt_is_refused_before_any_node_runs(monkeypatch):
    wire = OpenAIWire(reply('never')).install(monkeypatch)
    with pytest.raises(InterruptError) as refused:
        async for _ in run_agent(build(drafted({'message': 'Title?'}), message='hi')):
            pass
    assert refused.value.code == 'interrupt_requires_execution_store'
    assert wire.requests == []


async def test_answers_need_the_record_they_continue():
    with pytest.raises(InterruptError) as refused:
        async for _ in run_agent(build(parallel(), message='hi'), resume={'any': 'x'}):
            pass
    assert refused.value.code == 'interrupt_resume_requires_record'


async def test_a_coordinated_run_refuses_an_interrupt_before_any_node_runs(monkeypatch):
    from magic_agents.coordination.service import CoordinationError
    from tests.execution.loop.test_loop_scheduling import coordinated

    spec = coordinated(participant_in_body=False)
    spec['nodes'].append({'id': 'ask', 'type': 'interrupt', 'data': {'message': 'ok?'}})
    spec['edges'].append({'id': 'to-ask', 'source': 'input', 'target': 'ask',
                          'sourceHandle': 'handle_user_message', 'targetHandle': 'handle_interrupt_payload'})
    started = counting(monkeypatch, NodeParser)
    with pytest.raises(CoordinationError) as refused:
        async for _ in run_agent(build(spec, message='Hello')):
            pass
    assert refused.value.code == 'unsupported_coordination_capability'
    assert "'ask' can interrupt the run" in str(refused.value)
    assert started == []


async def test_an_interrupt_inside_an_inner_tool_is_refused():
    from tests.support.openai_wire import llm_graph, lookup_tool
    tool = lookup_tool()
    flow = tool['data']['flow']
    flow['nodes'].append(node('ask', 'interrupt', {'message': 'ok?'}))
    flow['edges'].append(edge('c3', 'args', 'message', 'ask', 'payload'))
    with pytest.raises(InterruptError) as refused:
        async for _ in run_agent(build(llm_graph({}, tools=[tool]), message='hi')):
            pass
    assert refused.value.code == 'interrupt_inside_tool_unsupported'


@pytest.mark.parametrize('data, problem', [
    ({'kind': 'choice', 'message': 'Pick', 'choices': ['only']}, 'at least two distinct'),
    ({'kind': 'approval', 'message': 'Ok?', 'schema': {'type': 'string'}}, "schema is for kind 'input' only"),
    ({'kind': 'input', 'message': 'Ok?', 'choices': ['a', 'b']}, "choices is for kind 'choice' only"),
    ({'message': 'Ok?', 'schema': {'type': 'no-such-type'}}, 'Invalid JSON Schema'),
    ({'kind': 'later'}, 'kind'),
])
def test_an_interrupt_with_inconsistent_data_is_a_build_error(data, problem):
    spec = v2([node('in', 'user_input'), node('ask', 'interrupt', data), node('done', 'end')],
              [edge('e1', 'in', 'message', 'ask', 'payload'), edge('e2', 'ask', 'answer', 'done', 'input')])
    with pytest.raises(GraphValidationError) as refused:
        build(spec, message='hi')
    assert [error['code'] for error in refused.value.errors] == ['INVALID_DATA']
    assert problem in refused.value.errors[0]['message']


def test_the_decision_output_exists_only_for_approval_and_choice():
    spec = v2([node('in', 'user_input'), node('ask', 'interrupt', {'message': 'Name?'}), node('done', 'end')],
              [edge('e1', 'in', 'message', 'ask', 'payload'), edge('e2', 'ask', 'decision', 'done', 'input')])
    with pytest.raises(GraphValidationError) as refused:
        build(spec, message='hi')
    assert [error['code'] for error in refused.value.errors] == ['UNKNOWN_PORT']
