import json
import logging
from typing import Optional

from magic_agents.models.factory.Nodes import ParserNodeModel
from magic_agents.node_system.Node import Node
from magic_agents.registry import NodeDefinition, Port, PortFamily, PortType as T, register_node
from magic_agents.util.template_parser import template_parse

logger = logging.getLogger(__name__)


class NodeParser(Node):
    """
    Parser node - output handle names are configurable via JSON data.handles.
    JSON is the source of truth for all handle names.
    """
    # Default output handle name - can be overridden by JSON data.handles
    DEFAULT_OUTPUT_HANDLE = 'handle_parser_output'

    def __init__(self, data: ParserNodeModel, handles: Optional[dict] = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.text = data.text
        # The variables whose text value is parsed as JSON (data.parse_json, plus
        # the ones build() found fed by a JSON-typed output).
        self.parse_json = frozenset(data.parse_json)
        # port JSON: the output is the value the rendered text is.
        self.output_json = data.port == 'JSON'
        # Allow JSON to override handle names
        handles = handles or {}
        self.OUTPUT_HANDLE = handles.get('output', handles.get('result', self.DEFAULT_OUTPUT_HANDLE))

    async def process(self, chat_log):

        def safe_json_parse(value):
            try:
                return json.loads(value)
            except (json.JSONDecodeError, TypeError):
                return value

        rp_inputs = {
            k: safe_json_parse(v) if k in self.parse_json else v
            for k, v in self.inputs.items()
        }
        
        logger.debug("NodeParser:%s parsing template with %d inputs", self.node_id, len(rp_inputs))
        output = template_parse(template=self.text, params=rp_inputs)
        logger.info("NodeParser:%s template parsed successfully (output_len=%d)", self.node_id, len(str(output)))
        if self.output_json:
            try:
                output = json.loads(output)
            except ValueError as exc:
                raise ValueError(f"Parser '{self.node_id}' has port JSON, but its template rendered text that is "
                                 f"not JSON ({exc})") from None
        yield self.yield_static(output, content_type=self.OUTPUT_HANDLE)

    def _capture_internal_state(self):
        """Capture Parser-specific internal state for debugging."""
        state = super()._capture_internal_state()
        
        # Add Parser-specific variables
        state['template'] = self.text[:500] if len(self.text) > 500 else self.text  # Truncate long templates
        state['template_length'] = len(self.text)
        
        return state


register_node(NodeDefinition(
    type='parser',
    title='Template',
    category='values',
    description=('Renders a Jinja template. Every input is a template variable named after its '
                 'port, used as it arrives; a variable fed by a JSON-typed output, or listed in '
                 'parse_json, has its text parsed as JSON first.'),
    node_class=NodeParser,
    config_model=ParserNodeModel,
    inputs=(
        # Version 1 default variable name; in version 2 every input is a
        # variable named by the graph (the family below).
        Port('handle_parser_input', T.ANY, 'Template variable.', cardinality='many', v2=False),
    ),
    input_families=(
        PortFamily('variables', T.ANY, 'Template variables: each input is a variable named after its port.',
                   prefix='handle_parser_input_', open=True, shares='handle_parser_input'),
    ),
    outputs=(
        Port(NodeParser.DEFAULT_OUTPUT_HANDLE, T.TEXT, 'The rendered template (port JSON: the value it is).',
             rename=('output', 'result'), name='text', type_field='port'),
    ),
    field_aliases={'content': 'text', 'template': 'text'},
))
