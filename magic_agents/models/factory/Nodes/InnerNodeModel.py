from typing import Any, Optional, Union

from pydantic import Field, field_validator, model_validator

from magic_agents.models.factory.Nodes.BaseNodeModel import BaseNodeModel
from magic_agents.models.factory.Nodes.ToolApprovalModel import ToolApproval


class InnerNodeModel(BaseNodeModel):
    """
    Node model for nested graph execution.
    The JSON definition is the source of truth.

    The child graph is embedded (``flow``; version 1 aliases ``magic_flow``,
    ``graph``, ``subgraph``) or a saved graph build() loads by reference
    (``ref``, optional ``revision``; see magic_agents.spec.refs).
    """
    magic_flow: Optional[dict[str, Any]] = None
    flow: Optional[dict[str, Any]] = None  # alias for magic_flow
    graph: Optional[dict[str, Any]] = None  # alias for magic_flow
    subgraph: Optional[dict[str, Any]] = None  # alias for magic_flow
    # A saved graph, loaded at build time by build(..., graphs=resolver).
    ref: Optional[str] = None
    revision: Optional[Union[int, str]] = None
    # Forward the child's content and reasoning events to the run even when
    # this node's stream / reasoning_stream outputs are not wired (what graph
    # JSON version 1 always did; migrate_v1_to_v2 sets it).
    forward_streams: bool = False
    # Set by build(): whether the child's content (reasoning) events are
    # forwarded. None (a node built without build()) forwards them.
    forward_content: Optional[bool] = None
    forward_reasoning: Optional[bool] = None
    tool_mode: bool = False
    tool_name: str = "run_flow"
    tool_description: str = "Run the configured flow with structured arguments and return its terminal result."
    tool_parameters: Optional[dict[str, Any]] = None
    tool_timeout: float = Field(default=30.0, gt=0, allow_inf_nan=False)
    approval: Optional[ToolApproval] = Field(default=None, description=(
        "Tool mode only: every call waits for a person's approval (the run must be recorded)."))

    @field_validator('ref')
    @classmethod
    def nonblank_ref(cls, value):
        if value is not None and not value.strip():
            raise ValueError('ref must be a non-empty graph id')
        return value

    @field_validator('revision', mode='before')
    @classmethod
    def revision_value(cls, value):
        if isinstance(value, bool):
            raise ValueError('revision must be a string or an integer')
        return value

    @model_validator(mode='after')
    def resolve_aliases(self):
        """Resolve fields from alternative names (JSON-first approach)."""
        if self.magic_flow is None:
            if self.flow is not None:
                self.magic_flow = self.flow
            elif self.graph is not None:
                self.magic_flow = self.graph
            elif self.subgraph is not None:
                self.magic_flow = self.subgraph
        if self.revision is not None and self.ref is None:
            raise ValueError("revision names a revision of a saved graph and needs 'ref'")
        if self.approval is not None and not self.tool_mode:
            raise ValueError('approval is for tool_mode: a graph step runs no tool call')
        if self.tool_mode:
            from magic_agents.models.tool_schema import function_tool_schema
            function_tool_schema(self.tool_name, self.tool_description, self.tool_parameters)
            graph = self.magic_flow
            if graph is None and self.ref is not None:
                return self  # a saved graph not loaded yet: checked once build() loads it
            if isinstance(graph, dict) and isinstance(graph.get('content'), dict):
                graph = graph['content']
            if not isinstance(graph, dict) or not any(
                node.get('type') == 'end' for node in graph.get('nodes', []) if isinstance(node, dict)
            ):
                raise ValueError("An Inner tool requires a child graph with an End node for its result")
            def check_server_tools(definition):
                if isinstance(definition.get('content'), dict):
                    definition = definition['content']
                nodes = {node.get('id'): node for node in definition.get('nodes', []) if isinstance(node, dict)}
                for edge in definition.get('edges', []):
                    if (nodes.get(edge.get('source'), {}).get('type') == 'node_tool'
                            and nodes.get(edge.get('target'), {}).get('type') == 'llm'):
                        raise ValueError("Inner tools require executable server tools; schema-only client tools cannot resume inside a tool call")
                for node in nodes.values():
                    if node.get('type') != 'inner':
                        continue
                    data = node.get('data', {})
                    child = next((data[key] for key in ('magic_flow', 'flow', 'graph', 'subgraph') if data.get(key) is not None), None)
                    if isinstance(child, dict):
                        check_server_tools(child)
            check_server_tools(graph)
        return self
