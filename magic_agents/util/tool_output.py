"""The size limit of a tool result.

Every tool result goes back to the model as a message of the conversation, so
its size is bounded to protect the model's context window. An output over its
limit is never cut: by default the model gets magic-llm's
``ToolOutputLimitError`` result (the output's size, the limit and a request for
a narrower call; ``ToolResult.output_limit_exceeded`` is set). A node may
declare ``output_limit: "preview"`` instead: a labelled preview (the first and
last characters, with the sizes) that says the middle was left out.
"""
from __future__ import annotations

from functools import lru_cache

from magic_llm.exception.ChatException import ToolOutputLimitError
from magic_llm.util.python_executor import OUTPUT_LIMIT_MODES

__all__ = ['OUTPUT_LIMIT_MODES', 'smallest_tool_output_limit', 'check_tool_output_limit', 'limit_tool_output']


@lru_cache(maxsize=1)
def smallest_tool_output_limit() -> int:
    """The smallest tool-result limit magic-llm's ToolExecutor accepts.

    Its ``ToolOutputLimitError`` result (what the model gets instead of an
    over-limit output) must itself fit within the limit; a smaller limit is a
    configuration error that magic-llm raises (``ValueError``) only when a tool
    result first goes over it. Computed from ``ToolExecutor.output_limit_result``
    so the number stays magic-llm's.
    """
    from magic_llm.agent.tool_executor import ToolExecutor
    from magic_llm.agent.types import CanonicalToolCall
    call = CanonicalToolCall(id='limit', name='limit', arguments={})

    def fits(limit: int) -> bool:
        try:
            ToolExecutor.output_limit_result(call, limit + 1, limit)
        except ValueError:
            return False
        return True

    low, high = 1, 1 << 16
    while low < high:
        middle = (low + high) // 2
        if fits(middle):
            high = middle
        else:
            low = middle + 1
    return low


def check_tool_output_limit(value: int, field: str = 'max_output_chars') -> int:
    """``value`` when it can be a tool-result limit, else ``ValueError`` naming why."""
    smallest = smallest_tool_output_limit()
    if type(value) is not int or value < smallest:
        raise ValueError(
            f"{field} must be an integer of at least {smallest}: the limit keeps tool results within the "
            f"model's context window, and the ToolOutputLimitError result the model gets instead of an "
            f"over-limit output takes {smallest} characters")
    return value


def limit_tool_output(tool_name: str, content: str, limit: int, mode: str = 'error') -> str:
    """``content`` (a tool result as the model reads it) within ``limit`` characters.

    The limit protects the model's context window. Whole when it fits; else
    ``mode == "preview"`` gives magic-llm's labelled preview (``PythonExecutor``'s
    format: a header with the sizes, the first and last characters, and a line
    with how many characters were left out), and ``"error"`` (or a limit too
    small for a preview) raises ``ToolOutputLimitError``, which the tool
    executor turns into the result the model reads, with
    ``output_limit_exceeded``.
    """
    if mode not in OUTPUT_LIMIT_MODES:
        raise ValueError(f"output_limit must be one of {OUTPUT_LIMIT_MODES}, got {mode!r}")
    if len(content) <= limit:
        return content
    if mode == 'preview':
        from magic_llm.util.python_executor import PythonExecutor
        preview = PythonExecutor._preview(content, limit)
        if preview is not None:
            return preview
    raise ToolOutputLimitError(tool_name, len(content), limit)
