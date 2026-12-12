import logging
import uuid
from typing import Optional

from magic_agents.models.factory.Nodes.UniqueIdNodeModel import UniqueIdNodeModel
from magic_agents.node_system.Node import Node
from magic_agents.registry import NodeDefinition, Port, PortType as T, register_node

logger = logging.getLogger(__name__)


class NodeUniqueId(Node):
    """Emits a new random UUID (version 4) each time it runs."""

    DEFAULT_OUTPUT_HANDLE = 'handle_unique_id_output'

    def __init__(self, data: UniqueIdNodeModel, handles: Optional[dict] = None, **kwargs) -> None:
        super().__init__(**kwargs)
        handles = handles or {}
        self.OUTPUT_HANDLE = handles.get('output', handles.get('id', self.DEFAULT_OUTPUT_HANDLE))

    async def process(self, chat_log):
        value = str(uuid.uuid4())
        logger.info("NodeUniqueId:%s yielding a new id", self.node_id)
        yield self.yield_static(value, content_type=self.OUTPUT_HANDLE)


register_node(NodeDefinition(
    type='unique_id',
    title='Unique ID',
    category='values',
    description='A new random UUID (version 4) each time the node runs, in its 36-character text form '
                '(for example a message id a protocol requires).',
    node_class=NodeUniqueId,
    config_model=UniqueIdNodeModel,
    inputs=(
        Port('handle_flow_input', T.ANY, 'Optional trigger; its value is not used.', cardinality='one',
             name='input'),
    ),
    outputs=(
        Port(NodeUniqueId.DEFAULT_OUTPUT_HANDLE, T.TEXT, 'The id, for example '
             '"0f8fad5b-d9cb-4d4d-a7a9-1c37c5e2f4d1".', rename=('output', 'id'), name='id'),
    ),
))
