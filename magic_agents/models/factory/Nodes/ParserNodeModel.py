from typing import Literal, Optional

from pydantic import Field, model_validator

from magic_agents.models.factory.Nodes.BaseNodeModel import BaseNodeModel


class ParserNodeModel(BaseNodeModel):
    """
    Parser node model - accepts 'text', 'content', or 'template' from JSON.
    The JSON definition is the source of truth.
    """
    text: Optional[str] = None
    content: Optional[str] = None
    template: Optional[str] = None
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

    @model_validator(mode='after')
    def resolve_text_content(self):
        """Resolve text from 'text', 'content', or 'template' field (JSON-first approach)."""
        if self.text is None:
            if self.content is not None:
                self.text = self.content
            elif self.template is not None:
                self.text = self.template
            else:
                self.text = ""
        return self
