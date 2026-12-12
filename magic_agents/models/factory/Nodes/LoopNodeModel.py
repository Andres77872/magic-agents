from typing import Optional

from pydantic import Field, field_validator

from magic_agents.models.factory.Nodes.BaseNodeModel import BaseNodeModel


class LoopNodeModel(BaseNodeModel):
    """
    Node model for loop control.

    List mode (default): the ``list`` input is a JSON or Python list; the body
    runs once per item, and what is fed back on ``loop`` is aggregated on
    ``end``. ``max_iterations`` is the longest list the loop accepts; unset,
    every item runs. A longer list fails the loop with
    ``LOOP_MAX_ITERATIONS_EXCEEDED`` before any item runs; no item is dropped.

    Until mode (``until`` set): the ``start`` input is the first item, each
    later item is the value fed back by the previous iteration, and the loop
    ends after the first iteration whose fed-back value meets ``until`` (a
    Jinja expression over ``value``, ``item`` and ``iteration``). It needs a
    bound: ``max_iterations`` here or on its input (graph validation refuses
    an until loop with neither). Running ``max_iterations`` iterations without
    meeting the condition fails the loop with ``LOOP_MAX_ITERATIONS_EXCEEDED``.

    ``delay`` (seconds) is waited before every iteration after the first, in
    both modes. Cancelling the run interrupts the wait.
    """
    max_iterations: Optional[int] = Field(default=None, ge=1, strict=True)
    until: Optional[str] = Field(default=None, description=(
        'Until mode: a Jinja expression over value (what the iteration fed back), item and iteration (its '
        '0-based index); the loop ends after the first iteration for which it is true.'))
    delay: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False, description=(
        'Seconds to wait before every iteration after the first.'))

    @field_validator('until')
    @classmethod
    def _compiles(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        if not value.strip():
            raise ValueError('until must be a Jinja expression, for example "value.status == \'COMPLETED\'"')
        from jinja2 import TemplateSyntaxError

        from magic_agents.util.template_parser import compile_expression
        try:
            compile_expression(value)
        except TemplateSyntaxError as exc:
            raise ValueError(f'until is not a valid Jinja expression: {exc.message}') from None
        return value
