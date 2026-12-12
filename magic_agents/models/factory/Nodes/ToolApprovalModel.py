from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class ToolApproval(BaseModel):
    """``data.approval`` of a tool: every call waits for a person's approval (docs/wiki/RESUMABLE_RUNS.md).

    The llm's agent loop stops before a turn with such a call; the run ends
    blocked with one ``approval`` request per call (payload ``{tool,
    tool_call_id, arguments}``). Approved, the call runs; rejected, the model
    reads the person's message, or ``rejection`` when they gave none.
    """

    model_config = ConfigDict(extra='forbid')

    message: Optional[str] = Field(default=None, min_length=1,
                                   description='What the person is asked about each call.')
    rejection: str = Field(min_length=1, description=(
        'The tool result the model reads when a call is rejected without a message of its own.'))
