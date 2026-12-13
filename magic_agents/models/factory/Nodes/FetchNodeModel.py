from typing import Optional, Any

from pydantic import Field, model_validator

from magic_agents.models.factory.Nodes.BaseNodeModel import BaseNodeModel
from magic_agents.models.factory.Nodes.ToolApprovalModel import ToolApproval


class FetchNodeModel(BaseNodeModel):
    """HTTP request settings and optional tool exposure."""
    url: Optional[str] = None
    method: str = "GET"
    headers: Optional[dict[str, Any] | str] = None
    params: Optional[dict[str, Any] | str] = None
    data: Optional[dict[str, Any] | str] = None
    json_data: Optional[dict[str, Any] | str] = None
    # Bytes: a binary value {"content_type", "base64"} or a data: URI (a string is a template).
    binary: Optional[dict[str, Any] | str] = Field(default=None, description=(
        'The raw request body as bytes: a binary value {content_type, base64} or a data: URI; sent with its '
        'content type unless headers set one. Excludes json_data, data and files.'))
    files: Optional[dict[str, Any]] = Field(default=None, description=(
        'multipart/form-data file parts: field name -> binary value {content_type, base64, filename?} or data: '
        'URI. data (an object) gives the text fields.'))

    # Tool mode fields
    tool_mode: bool = False
    tool_name: Optional[str] = None
    tool_description: Optional[str] = None
    tool_parameters: Optional[dict[str, Any]] = None
    approval: Optional[ToolApproval] = Field(default=None, description=(
        "Tool mode only: every call waits for a person's approval (the run must be recorded)."))

    @model_validator(mode='after')
    def validate_approval(self):
        if self.approval is not None and not self.tool_mode:
            raise ValueError('approval is for tool_mode: a request step runs no tool call')
        return self
