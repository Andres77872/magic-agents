from typing import Optional

from magic_agents.models.factory.Nodes.BaseNodeModel import BaseNodeModel


class SendMessageNodeModel(BaseNodeModel):
    """Send text and optional extra data to the caller."""
    message: Optional[str] = ''
