from typing import Literal, Optional

from pydantic import Field

from magic_agents.models.factory.Nodes.BaseNodeModel import BaseNodeModel


class ParserNodeModel(BaseNodeModel):
    """Jinja template and the types of its inputs and output."""
    text: Optional[str] = ""
    parse_json: list[str] = Field(
        default_factory=list,
        description="Template variables whose text value is parsed as JSON before rendering (a text that is "
                    "not JSON stays the text). A variable fed by a JSON-typed output is parsed without being "
                    "listed; any other value is used as it arrives.")
    port: Literal['TEXT', 'JSON'] = Field(
        default='TEXT',
        description="The type of the output: TEXT (the rendered text) or JSON (the value the rendered text is, "
                    "parsed as JSON: an object stays an object for every consumer, a tool's result included; "
                    "text that is not JSON fails the node).")
