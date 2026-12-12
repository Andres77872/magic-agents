from typing import Literal, Optional

from pydantic import Field, field_validator, model_validator

from magic_agents.models.factory.Nodes.BaseNodeModel import BaseNodeModel
from magic_agents.models.factory.Nodes.ToolApprovalModel import ToolApproval


class PythonExecNodeModel(BaseNodeModel):
    """Pydantic model for Python execution node configuration.

    Dual-mode: tool mode (code=None) yields a PythonExecutor callable as an LLM tool.
    Node mode (code=string) executes user-provided Python via the run(handler) contract.
    """

    safety_mode: str = Field(default="subprocess", description="Safety mode for code execution: subprocess, restricted_builtins, or in_process")
    timeout: float = Field(default=30.0, description="Maximum execution time in seconds (applies to subprocess mode)")
    # Protects the model's context window: a tool result goes back to the model.
    max_output_chars: int = Field(
        default=8000,
        description="Size limit, in characters, of the tool's result (tool mode: the printed output, or the "
                    "result of run()). It keeps tool results within the model's context window. Over it the "
                    "output is never cut: see output_limit. A graph step (code without tool_mode) delivers "
                    "run()'s value whole.")
    output_limit: Literal['error', 'preview'] = Field(
        default='error',
        description="A tool result over max_output_chars: 'error' (the model gets a ToolOutputLimitError "
                    "result with the output's size and the limit, and asks again for less) or 'preview' (a "
                    "labelled preview: the first and last characters, with the sizes and a line saying how "
                    "much was left out).")

    @field_validator('max_output_chars')
    @classmethod
    def _fits_the_limit_result(cls, value: int) -> int:
        from magic_agents.util.tool_output import check_tool_output_limit
        return check_tool_output_limit(value)

    # NEW: User's Python source containing run(handler) entrypoint for node mode
    code: Optional[str] = Field(
        default=None,
        description="Python code with run(handler) function for node mode execution. "
                    "When set, the node executes user-defined Python as a graph node. "
                    "When omitted (None), the node provides PythonExecutor as an LLM tool."
    )

    # NEW: Custom tool name for tool mode (defaults to 'execute_python' when None)
    tool_name: Optional[str] = Field(
        default=None,
        description="Custom tool name for tool mode. Defaults to 'execute_python' when None."
    )
    # None retains legacy inference: configured code is a graph node, otherwise
    # expose the general Python executor. True with code creates a fixed tool.
    tool_mode: Optional[bool] = None
    tool_description: str = "Run the configured Python function with structured arguments."
    tool_parameters: Optional[dict] = None
    approval: Optional[ToolApproval] = Field(default=None, description=(
        "Tool mode only: every call waits for a person's approval (the run must be recorded)."))

    @model_validator(mode='after')
    def validate_execution_mode(self):
        if self.approval is not None and self.code and self.code.strip() and self.tool_mode is not True:
            raise ValueError('approval is for tools: a graph step (code without tool_mode) runs no tool call')
        if self.tool_mode is False and not (self.code and self.code.strip()):
            raise ValueError("Python node mode requires code defining run(handler)")
        if self.tool_mode is True and self.code and self.code.strip():
            from magic_agents.models.tool_schema import function_tool_schema
            function_tool_schema(self.tool_name or "execute_python", self.tool_description, self.tool_parameters)
        return self

    # NEW: Handle name overrides (standard pattern, see ChatNodeModel)
    handles: Optional[dict[str, str]] = Field(
        default=None,
        description="Handle name overrides for custom edge routing. "
                    "Supports keys: safety_mode, timeout, max_output_chars, output."
    )
