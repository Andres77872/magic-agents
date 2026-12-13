from typing import Optional

from magic_agents.models.factory.Nodes.BaseNodeModel import BaseNodeModel


class TextNodeModel(BaseNodeModel):
    """Text supplied by the graph author."""
    text: Optional[str] = ""
