import json
import logging
import re
from typing import Any, Optional

from magic_llm.model.ModelChatStream import ChatCompletionModel, ChoiceModel
from pydantic import field_validator, model_validator

from magic_agents.models.factory.Nodes.BaseNodeModel import BaseNodeModel
from magic_agents.node_system.Node import Node
from magic_agents.registry import NodeDefinition, NodeMode, Port, PortType as T, field_truthy, register_node

logger = logging.getLogger(__name__)

# The fields of a declared failure (``end`` with ``error: true``).
ERROR_FIELDS = frozenset({'code', 'message', 'type', 'retryable', 'details'})
# A failure's type is a class name: it reaches a model as the "type" of a tool error.
_TYPE_NAME = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')


class EndNodeModel(BaseNodeModel):
    """End node config: ``output`` names the graph output this node delivers;
    ``error: true`` makes it the graph's failure instead (exclusive with ``output``)."""

    output: Optional[str] = None
    error: bool = False

    @field_validator('output')
    @classmethod
    def nonblank_output(cls, value):
        if value is not None and not value.strip():
            raise ValueError('output must be a non-empty name')
        return value

    @model_validator(mode='after')
    def error_or_output(self):
        if self.error and self.output is not None:
            raise ValueError('an error end is the graph\'s failure, not an output: set error or output, not both')
        return self


def declared_failure(value: Any) -> dict:
    """The failure an error end received, checked: ``{code, message, type, retryable, details}``.

    ``value`` is an object, or JSON text of one. Raises ``ValueError`` naming what is wrong.
    """
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError('the failure is text that is not JSON') from None
    if not isinstance(value, dict):
        raise ValueError(f'the failure must be an object, got {type(value).__name__}')
    unknown = sorted(set(value) - ERROR_FIELDS)
    if unknown:
        raise ValueError(f'unknown failure field(s) {unknown}; a failure has {sorted(ERROR_FIELDS)}')
    code, message = value.get('code'), value.get('message')
    if not isinstance(code, str) or not code.strip():
        raise ValueError('the failure needs a code (non-empty text)')
    if not isinstance(message, str) or not message.strip():
        raise ValueError('the failure needs a message (non-empty text)')
    error_type = value.get('type', 'GraphError')
    if not isinstance(error_type, str) or not _TYPE_NAME.match(error_type):
        raise ValueError('the failure type must be a name (letters, digits and _, not starting with a digit)')
    retryable = value.get('retryable', False)
    if type(retryable) is not bool:
        raise ValueError('the failure retryable must be true or false')
    return {'code': code, 'message': message, 'type': error_type, 'retryable': retryable,
            'details': value.get('details')}


class NodeEND(Node):
    """
    END node - output handle names are configurable via JSON data.handles.
    JSON is the source of truth for all handle names.
    """
    # Default output handle name - can be overridden by JSON data.handles
    DEFAULT_OUTPUT_HANDLE = 'handle_end_output'

    def __init__(self, data: Optional[EndNodeModel] = None, handles: Optional[dict] = None, **kwargs) -> None:
        super().__init__(**kwargs)
        # The graph output this node delivers (graph_interface() lists it).
        self.output_name = data.output if data is not None else None
        # An error end: the graph finishes as the failure it receives.
        self.is_error = bool(data is not None and data.error)
        # Allow JSON to override handle names
        handles = handles or {}
        self.OUTPUT_HANDLE = handles.get('output', handles.get('end', self.DEFAULT_OUTPUT_HANDLE))

    async def process(self, chat_log):
        if self.is_error:
            from magic_agents.hooks.invocation_control import GraphFailure, OperationFailure
            try:
                declared = declared_failure(self.inputs.get('handle_flow_input'))
            except ValueError as invalid:
                raise OperationFailure('END_ERROR_INVALID',
                                       f"Error end '{self.node_id}' received no valid failure: {invalid}") from None
            raise GraphFailure(declared['code'], declared['message'], error_type=declared['type'],
                               retryable=declared['retryable'], details=declared['details'])
        logger.info("NodeEND:%s execution completed", self.node_id)
        yield self.yield_static(ChatCompletionModel(id='', model='', choices=[ChoiceModel()]), content_type=self.OUTPUT_HANDLE)

    def _capture_internal_state(self):
        """Capture END-specific internal state for debugging."""
        state = super()._capture_internal_state()
        
        # Add END-specific marker
        state['is_terminal_node'] = True
        
        return state


register_node(NodeDefinition(
    type='end',
    title='End',
    category='input_output',
    description='Terminal node. build() routes its output to the internal void sink.',
    node_class=NodeEND,
    config_model=EndNodeModel,
    inputs=(
        Port('handle_flow_input', T.ANY, 'Terminal values; alternate paths may converge here.',
             cardinality='many', merge_policy='collect', name='input'),
    ),
    outputs=(
        Port(NodeEND.DEFAULT_OUTPUT_HANDLE, T.TEXT, 'An empty completion chunk marking the end.',
             rename=('output', 'end'), name='end'),
    ),
    modes=(
        NodeMode('error', field_truthy('error'),
                 'error true: the graph fails with the failure it receives, {code, message, type?, retryable?, '
                 'details?} (an object or its JSON text). An inner node running the graph fails with that '
                 'code; as a tool, the model gets {"error": message, "type": type}.',
                 inputs=(Port('handle_flow_input', T.JSON, 'The failure: {code, message, type (a name, default '
                              'GraphError), retryable (default false), details}; an object or its JSON text. '
                              'Alternate failure paths may converge here.',
                              cardinality='many', merge_policy='collect', name='input'),)),
    ),
))
