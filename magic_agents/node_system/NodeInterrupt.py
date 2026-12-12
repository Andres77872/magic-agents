"""The ``interrupt`` node: the run stops here until a person answers.

Without an answer the node records its request (``interrupt_requested``) and
raises ``InterruptPending``: the run ends blocked, listing the request. A
continuation of the record with ``execution_resume={interrupt_id: answer}``
replays the recorded work and runs this node again; it then emits the answer.
docs/nodes/interrupt.md, docs/wiki/RESUMABLE_RUNS.md.
"""
from __future__ import annotations

from typing import Optional

from magic_agents.execution.interrupts import (InterruptError, InterruptPending, answer_schema, make_request,
                                               record_request, stored_answer)
from magic_agents.models.factory.Nodes.InterruptNodeModel import InterruptNodeModel
from magic_agents.node_system.Node import Node
from magic_agents.registry import (NodeDefinition, NodeMode, Port, PortType as T, all_of, field_equals,
                                   field_truthy, register_node)


class NodeInterrupt(Node):
    DEFAULT_INPUT_PAYLOAD = 'handle_interrupt_payload'
    DEFAULT_INPUT_MESSAGE = 'handle_interrupt_message'
    DEFAULT_OUTPUT_ANSWER = 'handle_interrupt_answer'
    DEFAULT_OUTPUT_DECISION = 'handle_interrupt_decision'

    # The run must be recorded (an execution store) for this node to run.
    can_interrupt = True

    def __init__(self, data: InterruptNodeModel, handles: Optional[dict] = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self._data = data
        handles = handles or {}
        self.INPUT_PAYLOAD = handles.get('payload', self.DEFAULT_INPUT_PAYLOAD)
        self.INPUT_MESSAGE = handles.get('message', self.DEFAULT_INPUT_MESSAGE)
        self.OUTPUT_ANSWER = handles.get('answer', self.DEFAULT_OUTPUT_ANSWER)
        self.OUTPUT_DECISION = handles.get('decision', self.DEFAULT_OUTPUT_DECISION)

    async def process(self, chat_log):
        from magic_agents.execution.recorder import current_node, current_scope
        from magic_llm.agent.tool_executor import CURRENT_TOOL_CALL
        scope, invocation = current_scope(), current_node()
        if scope is None or invocation is None:
            raise InterruptError('interrupt_requires_execution_store',
                                 f"Interrupt node '{self.node_id}' needs a recorded run (RuntimeConfig execution_store)")
        if CURRENT_TOOL_CALL.get() is not None:
            raise InterruptError('interrupt_inside_tool_unsupported',
                                 f"Interrupt node '{self.node_id}' ran inside a tool call; declare approval on the tool")
        message = self.inputs.get(self.INPUT_MESSAGE, self._data.message)
        if message is not None and not isinstance(message, str):
            raise ValueError(f"Interrupt node '{self.node_id}': the message input must be text")
        if message is None or not message.strip():
            raise ValueError(f"Interrupt node '{self.node_id}' has no message: set data.message or wire the message input")
        kind = self._data.kind
        request = make_request(scope, self.node_id, invocation.execution_id, kind=kind, message=message,
                               schema=answer_schema(kind, self._data.answer_schema, self._data.choices),
                               payload=self.inputs.get(self.INPUT_PAYLOAD))
        found, answer = stored_answer(scope, request['interrupt_id'])
        if not found:
            await record_request(scope, self.node_id, request)
            raise InterruptPending([request])
        yield self.yield_static(answer, content_type=self.OUTPUT_ANSWER)
        if kind == 'approval':
            yield self.yield_static('approved' if answer['approved'] else 'rejected', content_type=self.OUTPUT_DECISION)
        elif kind == 'choice':
            yield self.yield_static(answer, content_type=self.OUTPUT_DECISION)


_DECISION = Port(NodeInterrupt.DEFAULT_OUTPUT_DECISION, T.TEXT,
                 "The decision a conditional routes on: 'approved' or 'rejected' (approval), the option (choice).",
                 name='decision', rename=('decision',))

register_node(NodeDefinition(
    type='interrupt',
    title='Interrupt',
    category='control',
    description=('Stops the run until a person answers: an approval, a value or a choice. The run ends '
                 'blocked with the request; a continuation with the answer goes on from here.'),
    node_class=NodeInterrupt,
    config_model=InterruptNodeModel,
    inputs=(
        Port(NodeInterrupt.DEFAULT_INPUT_PAYLOAD, T.ANY, 'Context shown with the request (JSON).',
             cardinality='one', name='payload', rename=('payload',)),
        # Context: the question alone never makes the node ask (its payload edge does, when wired).
        Port(NodeInterrupt.DEFAULT_INPUT_MESSAGE, T.TEXT, 'What the person is asked; wins over data.message. '
             'It never makes the node run on its own.',
             cardinality='one', name='message', rename=('message',), context=True),
    ),
    outputs=(
        Port(NodeInterrupt.DEFAULT_OUTPUT_ANSWER, T.TEXT, 'The answer (a string).', name='answer',
             rename=('answer',)),
    ),
    modes=(
        NodeMode('approval', field_equals('kind', 'approval'), "kind 'approval': a yes or no.",
                 outputs=(Port(NodeInterrupt.DEFAULT_OUTPUT_ANSWER, T.JSON,
                               'The answer: {"approved": bool, "message"?: str}.', name='answer',
                               rename=('answer',)), _DECISION)),
        NodeMode('choice', field_equals('kind', 'choice'), "kind 'choice': one of choices.",
                 outputs=(Port(NodeInterrupt.DEFAULT_OUTPUT_ANSWER, T.TEXT, 'The option chosen.', name='answer',
                               rename=('answer',)), _DECISION)),
        NodeMode('schema', all_of(field_equals('kind', 'input', default='input'), field_truthy('schema')),
                 "kind 'input' with schema: the answer is JSON.",
                 outputs=(Port(NodeInterrupt.DEFAULT_OUTPUT_ANSWER, T.JSON, 'The answer, valid for schema.',
                               name='answer', rename=('answer',)),)),
    ),
))
