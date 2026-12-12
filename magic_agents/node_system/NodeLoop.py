import json
import logging
import math
from typing import Any, Optional

from magic_agents.node_system.Node import Node
from magic_agents.models.factory.Nodes import LoopNodeModel
from magic_agents.registry import (NodeDefinition, NodeMode, Port, PortType as T, field_nonblank,
                                   register_node)

logger = logging.getLogger(__name__)


class NodeLoop(Node):
    """
    Loop node: runs its body once per item, then aggregates what was fed back.

    The executor runs the body (``magic_agents.execution.reactive_executor``);
    this class holds the loop's settings and reads its inputs.

    List mode (default): the items are the ``list`` input (a list, or a JSON
    string of one). Until mode (``until`` set): the first item is the
    ``start`` input, each later item is the value the previous iteration fed
    back, and the loop ends after the first iteration whose fed-back value
    meets ``until``; ``max_iterations`` bounds it. ``delay`` seconds are
    waited before every iteration after the first.

    Inputs (configurable via data.handles, version 1 graphs only):
      - 'handle_list' (default): JSON string or Python list of items to iterate.
      - 'handle_start': the first item of an until loop.
      - 'handle_loop' (default): Optional per-iteration result to aggregate.
      - 'handle_max_iterations', 'handle_delay': the settings for this run.

    Outputs (configurable via data.handles):
      - 'handle_item' (default): Each item during iteration
      - 'handle_end' (default): Aggregated results after iteration
    """
    # Default handle names - can be overridden by JSON data.handles
    DEFAULT_INPUT_HANDLE_LIST = 'handle_list'
    DEFAULT_INPUT_HANDLE_START = 'handle_start'
    DEFAULT_INPUT_HANDLE_LOOP = 'handle_loop'
    DEFAULT_INPUT_HANDLE_MAX_ITERATIONS = 'handle_max_iterations'
    DEFAULT_INPUT_HANDLE_DELAY = 'handle_delay'
    DEFAULT_OUTPUT_HANDLE_ITEM = 'handle_item'
    DEFAULT_OUTPUT_HANDLE_END = 'handle_end'

    # Failure codes of a loop that cannot iterate (not retryable: the same input fails again).
    INPUT_MISSING = 'LOOP_INPUT_MISSING'
    INPUT_NOT_A_LIST = 'LOOP_INPUT_NOT_A_LIST'
    MAX_ITERATIONS_EXCEEDED = 'LOOP_MAX_ITERATIONS_EXCEEDED'
    SETTING_INVALID = 'LOOP_SETTING_INVALID'
    UNBOUNDED = 'LOOP_UNBOUNDED'
    UNTIL_FAILED = 'LOOP_UNTIL_FAILED'

    def __init__(self, handles: Optional[dict] = None, max_iterations: Optional[int] = None,
                 until: Optional[str] = None, delay: Optional[float] = None, **kwargs):
        super().__init__(**kwargs)
        # Authored bound: in list mode the longest list the loop accepts
        # (cost of one body run per item), in until mode the most iterations
        # it runs. Never a cut: a longer list, or a condition still unmet
        # after this many iterations, fails the loop.
        if max_iterations is not None and not _positive_int(max_iterations):
            raise ValueError(
                f"Loop node '{self.node_id}': max_iterations must be a positive integer, got {max_iterations!r}"
            )
        if delay is not None and not _seconds(delay):
            raise ValueError(f"Loop node '{self.node_id}': delay must be a finite number of seconds >= 0")
        self.max_iterations = max_iterations
        self.delay = delay
        self.until = until
        self._until = None
        if until is not None:
            from magic_agents.util.template_parser import compile_expression
            self._until = compile_expression(until)
        # Allow JSON to override handle names
        handles = handles or {}
        self.INPUT_HANDLE_LIST = handles.get('input_list', handles.get('list', self.DEFAULT_INPUT_HANDLE_LIST))
        self.INPUT_HANDLE_START = handles.get('start', self.DEFAULT_INPUT_HANDLE_START)
        self.INPUT_HANDLE_LOOP = handles.get('input_loop', handles.get('loop', self.DEFAULT_INPUT_HANDLE_LOOP))
        self.INPUT_HANDLE_MAX_ITERATIONS = handles.get('max_iterations', self.DEFAULT_INPUT_HANDLE_MAX_ITERATIONS)
        self.INPUT_HANDLE_DELAY = handles.get('delay', self.DEFAULT_INPUT_HANDLE_DELAY)
        self.OUTPUT_HANDLE_ITEM = handles.get('output_item', handles.get('item', self.DEFAULT_OUTPUT_HANDLE_ITEM))
        self.OUTPUT_HANDLE_END = handles.get('output_end', handles.get('end', self.DEFAULT_OUTPUT_HANDLE_END))

    # ── settings for this run ──────────────────────────────────────────

    def _setting(self, handle: str, name: str, check, configured):
        """The value on the setting's input when one arrived (not null), else the configured one."""
        if self.inputs.get(handle) is None:
            return configured
        value = self.inputs[handle]
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass
        if not check(value):
            from magic_agents.hooks.invocation_control import OperationFailure
            expected = 'a positive integer' if name == 'max_iterations' else 'a finite number of seconds >= 0'
            raise OperationFailure(self.SETTING_INVALID,
                                   f"Loop node '{self.node_id}': its {name} input must be {expected}",
                                   details={'setting': name, 'received_type': type(value).__name__})
        return value

    def run_settings(self) -> tuple[Optional[int], float]:
        """``(max_iterations, delay)`` for this run: an input that delivered overrides the data.

        Raises ``OperationFailure`` ``LOOP_SETTING_INVALID`` for an input value
        of the wrong kind.
        """
        bound = self._setting(self.INPUT_HANDLE_MAX_ITERATIONS, 'max_iterations', _positive_int,
                              self.max_iterations)
        delay = self._setting(self.INPUT_HANDLE_DELAY, 'delay', _seconds, self.delay)
        return bound, float(delay or 0)

    def items_to_iterate(self, max_iterations: Optional[int] = None) -> list:
        """The items of the ``list`` input (a list, or a JSON string of one), checked.

        Raises ``OperationFailure``: ``LOOP_INPUT_MISSING`` (no list arrived),
        ``LOOP_INPUT_NOT_A_LIST``, or ``LOOP_MAX_ITERATIONS_EXCEEDED``.
        """
        from magic_agents.hooks.invocation_control import OperationFailure
        raw = self.inputs.get(self.INPUT_HANDLE_LIST)
        if raw is None:
            raise OperationFailure(self.INPUT_MISSING,
                                   f"Loop node '{self.node_id}' did not receive input on handle '{self.INPUT_HANDLE_LIST}'")
        items = raw
        if isinstance(raw, str):
            try:
                items = json.loads(raw)
            except json.JSONDecodeError:
                items = raw
        if not isinstance(items, list):
            raise OperationFailure(self.INPUT_NOT_A_LIST,
                                   f"Loop node '{self.node_id}' expects a list, got {type(items).__name__}",
                                   details={'received_type': type(items).__name__})
        self.check_items(items, self.max_iterations if max_iterations is None else max_iterations)
        return items

    def check_items(self, items: list, max_iterations: Optional[int] = None) -> None:
        """Refuse a list longer than ``max_iterations`` before any item runs.

        Raises ``OperationFailure`` with code ``LOOP_MAX_ITERATIONS_EXCEEDED``
        (not retryable: the same list fails again). No item is dropped.
        """
        limit = self.max_iterations if max_iterations is None else max_iterations
        if limit is None or len(items) <= limit:
            return
        from magic_agents.hooks.invocation_control import OperationFailure
        raise OperationFailure(
            self.MAX_ITERATIONS_EXCEEDED,
            f"Loop node '{self.node_id}' received {len(items)} items; its max_iterations is {limit}",
            retryable=False,
            details={'items': len(items), 'max_iterations': limit},
        )

    # ── until mode ─────────────────────────────────────────────────────

    def start_value(self, max_iterations: Optional[int]) -> Any:
        """The first item of an until loop, once its bound is known.

        Raises ``OperationFailure``: ``LOOP_UNBOUNDED`` (no max_iterations in
        data nor on its input) or ``LOOP_INPUT_MISSING`` (no start arrived).
        """
        from magic_agents.hooks.invocation_control import OperationFailure
        if max_iterations is None:
            raise OperationFailure(self.UNBOUNDED,
                                   f"Loop node '{self.node_id}' repeats until a condition holds and has no "
                                   f"max_iterations (in its data or on its input)")
        if self.INPUT_HANDLE_START not in self.inputs:
            raise OperationFailure(self.INPUT_MISSING,
                                   f"Loop node '{self.node_id}' did not receive input on handle '{self.INPUT_HANDLE_START}'")
        return self.inputs[self.INPUT_HANDLE_START]

    def until_met(self, value: Any, item: Any, iteration: int) -> bool:
        """Whether ``until`` holds for what iteration ``iteration`` fed back.

        Raises ``OperationFailure`` ``LOOP_UNTIL_FAILED`` when the expression
        cannot be evaluated on these values.
        """
        try:
            return bool(self._until(value=value, item=item, iteration=iteration))
        except Exception as exc:
            from magic_agents.hooks.invocation_control import OperationFailure
            raise OperationFailure(self.UNTIL_FAILED,
                                   f"Loop node '{self.node_id}': its until condition failed at iteration "
                                   f"{iteration} ({type(exc).__name__})",
                                   details={'iteration': iteration, 'exception_type': type(exc).__name__}) from None

    def unmet(self, iterations: int):
        """The failure of an until loop that ran its bound without meeting its condition."""
        from magic_agents.hooks.invocation_control import OperationFailure
        return OperationFailure(
            self.MAX_ITERATIONS_EXCEEDED,
            f"Loop node '{self.node_id}' ran {iterations} iterations, its max_iterations, and its until "
            f"condition did not hold",
            retryable=False,
            details={'iterations': iterations, 'max_iterations': iterations, 'until': self.until},
        )

    async def process(self, chat_log):
        raw = self.get_input(self.INPUT_HANDLE_LIST, required=False)
        
        # Validate input exists
        if raw is None:
            yield self.yield_debug_error(
                error_type="InputError",
                error_message=f"NodeLoop requires input '{self.INPUT_HANDLE_LIST}' with a list of items to iterate.",
                context={
                    "available_inputs": list(self.inputs.keys()),
                    "required_input": self.INPUT_HANDLE_LIST
                }
            )
            return
        
        # parse JSON string or accept list directly
        if isinstance(raw, str):
            try:
                items = json.loads(raw)
            except json.JSONDecodeError as e:
                yield self.yield_debug_error(
                    error_type="JSONParseError",
                    error_message=f"Invalid JSON list: {str(e)}",
                    context={
                        "input_value_preview": raw[:200] if len(raw) > 200 else raw,
                        "input_length": len(raw),
                        "error_position": getattr(e, 'pos', None)
                    }
                )
                return
        else:
            items = raw
        
        if not isinstance(items, list):
            yield self.yield_debug_error(
                error_type="ValidationError",
                error_message=f"NodeLoop expects a list, got {type(items).__name__}",
                context={
                    "received_type": type(items).__name__,
                    "value_preview": str(items)[:200] if len(str(items)) > 200 else str(items)
                }
            )
            return
        
        logger.info("NodeLoop:%s iterating over %d items", self.node_id, len(items))
        # yield each item for downstream processing - use configured output handle
        for idx, item in enumerate(items):
            if self.debug and idx < 5:
                logger.debug("NodeLoop:%s yielding item index=%d", self.node_id, idx)
            yield self.yield_static(item, content_type=self.OUTPUT_HANDLE_ITEM)
        # after iteration, aggregate any loop inputs collected
        agg = self.inputs.get(self.INPUT_HANDLE_LOOP, [])
        if self.debug:
            try:
                agg_len = len(agg)
            except Exception:
                agg_len = 1 if agg else 0
            logger.debug("NodeLoop:%s yielding aggregation length=%d", self.node_id, agg_len)
        yield self.yield_static(agg, content_type=self.OUTPUT_HANDLE_END)

    def _capture_internal_state(self):
        """Capture Loop-specific internal state for debugging."""
        state = super()._capture_internal_state()
        
        # Add Loop-specific variables as documented
        state['iterate'] = True  # Loop nodes always iterate
        
        # Capture handle configuration
        state['input_handle_list'] = self.INPUT_HANDLE_LIST
        state['input_handle_loop'] = self.INPUT_HANDLE_LOOP
        state['output_handle_item'] = self.OUTPUT_HANDLE_ITEM
        state['output_handle_end'] = self.OUTPUT_HANDLE_END
        
        return state



def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _seconds(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            and value >= 0)


def _create_loop(data, extra, context):
    # Validate like every other node (unknown fields fail); handles are in ``extra``.
    config = LoopNodeModel(**data)
    return NodeLoop(**extra, max_iterations=config.max_iterations, until=config.until, delay=config.delay)


_LOOP_FEEDBACK = Port(NodeLoop.DEFAULT_INPUT_HANDLE_LOOP, T.ANY, 'Per-iteration result to aggregate.',
                      cardinality='many', merge_policy='collect', rename=('input_loop', 'loop'), name='loop')
# Settings for this run. Context inputs: they never make the loop run on their own.
_LOOP_SETTINGS = (
    Port(NodeLoop.DEFAULT_INPUT_HANDLE_MAX_ITERATIONS, T.JSON,
         'max_iterations for this run (a positive integer); overrides data.max_iterations.',
         cardinality='one', rename=('max_iterations',), setting='max_iterations', name='max_iterations',
         context=True),
    Port(NodeLoop.DEFAULT_INPUT_HANDLE_DELAY, T.JSON,
         'delay for this run (seconds before every iteration after the first); overrides data.delay.',
         cardinality='one', rename=('delay',), setting='delay', name='delay', context=True),
)

register_node(NodeDefinition(
    type='loop',
    title='Loop',
    category='control',
    description=('Runs its body once per item of a list, or (until mode) again and again on the value it fed '
                 'back until a condition holds; then emits the values fed back during the iterations.'),
    node_class=NodeLoop,
    config_model=LoopNodeModel,
    factory=_create_loop,
    child_call='orchestration',
    inputs=(
        Port(NodeLoop.DEFAULT_INPUT_HANDLE_LIST, T.JSON, 'The list to iterate (a list, or a JSON string).',
             required=True, cardinality='one', rename=('input_list', 'list'), name='list'),
        _LOOP_FEEDBACK,
        *_LOOP_SETTINGS,
    ),
    outputs=(
        Port(NodeLoop.DEFAULT_OUTPUT_HANDLE_ITEM, T.ANY, 'The current item.', rename=('output_item', 'item'),
             name='item'),
        Port(NodeLoop.DEFAULT_OUTPUT_HANDLE_END, T.JSON, 'The aggregated results, as a list.',
             rename=('output_end', 'end'), name='end'),
    ),
    modes=(
        NodeMode('until', field_nonblank('until'),
                 'until: the loop repeats on the value it fed back until the condition holds.',
                 inputs=(
                     Port(NodeLoop.DEFAULT_INPUT_HANDLE_START, T.ANY,
                          'The first item; each later item is the value fed back by the previous iteration.',
                          required=True, cardinality='one', rename=('start',), name='start'),
                     _LOOP_FEEDBACK,
                     *_LOOP_SETTINGS,
                 )),
    ),
))
