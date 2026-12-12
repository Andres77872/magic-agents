import functools
from contextlib import aclosing
import inspect
import time
import logging

logger = logging.getLogger(__name__)

SENSITIVE_KEYS = {"api_key", "private_key", "authorization", "password", "token", "bearer", "secret"}

def _redact(value):
    """Recursively redact sensitive keys in nested structures."""
    try:
        from magic_agents.skills import SkillPromptBundle, strip_ephemeral_skills_history
        from magic_llm.model import ModelChat
        if isinstance(value, SkillPromptBundle):
            return value.safe_summary()
        if isinstance(value, ModelChat):
            return {'type': 'ModelChat', 'messages_count': len(value.messages)}
        if isinstance(value, list) and value and all(isinstance(item, dict) and 'role' in item for item in value):
            value = strip_ephemeral_skills_history(value)
        if isinstance(value, dict):
            return {k: ("***" if str(k).lower() in SENSITIVE_KEYS else _redact(v)) for k, v in value.items()}
        if isinstance(value, list):
            return [_redact(v) for v in value]
        if isinstance(value, tuple):
            return tuple(_redact(v) for v in value)
    except Exception:
        # If anything goes wrong during redaction, fallback to original value
        return value
    return value


def magic_telemetry(func):
    """Log a node's ``process`` start, duration and (in debug) redacted I/O.

    Only logs: node timings never enter the event stream as content. Consumers
    read them from the lifecycle hooks (``on_node_end``/``on_node_error``
    ``duration_ms``) or, with debug on, the observer's NODE_END events.
    """
    qualname = func.__qualname__.split('.')[0]
    if not inspect.isasyncgenfunction(func):
        raise TypeError(f"Function {qualname} is not an async generator. "
                        f"magic_telemetry can only be applied to async generator functions.")

    @functools.wraps(func)
    async def wrapper(self, chat_log, *args, **kwargs):
        debug = self.get_debug()
        start_time = time.monotonic()
        logger.info(f"Executing {qualname}:{self.node_id}...")
        if debug:
            logger.debug("Node %s:%s inputs: %s", qualname, self.node_id, _redact(getattr(self, 'inputs', {})))

        async with aclosing(func(self, chat_log, *args, **kwargs)) as source:
            async for i in source:
                yield i
        execution_time = time.monotonic() - start_time
        logger.info(f"{qualname}:{self.node_id} execution time: {execution_time:.4f} seconds")
        if debug:
            logger.debug("Node %s:%s outputs: %s", qualname, self.node_id, _redact(getattr(self, 'response', None)))

    return wrapper
