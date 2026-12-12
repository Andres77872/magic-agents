"""Interrupts: a run stops to ask a person, and a later run continues with the answer.

An ``interrupt`` node (or a tool that declares ``approval``) that has no answer
records its request in the run's execution record and raises
``InterruptPending``. The executor stops only what depends on it: its
descendants never start, every other branch finishes. The run ends with status
``blocked`` and its pending requests (``run.interrupted``, ``result['interrupts']``,
``pending_interrupts(record)``). A continuation of that record with
``execution_resume={interrupt_id: answer}`` replays the work already recorded
and runs the asking node again, which now finds its answer.

Answers are checked against the schema of their request before the
continuation claims the record (``InterruptError``). docs/wiki/RESUMABLE_RUNS.md.
"""
from __future__ import annotations

import copy
import hashlib
from typing import Any, Iterable, Mapping, Optional

from .storage import ExecutionStorageError, canonical_bytes

INTERRUPT_KINDS = ('approval', 'input', 'choice')

# The answer of an approval: approved or not, with an optional message.
APPROVAL_SCHEMA = {
    'type': 'object',
    'properties': {'approved': {'type': 'boolean'}, 'message': {'type': 'string'}},
    'required': ['approved'],
    'additionalProperties': False,
}


class InterruptPending(BaseException):
    """A node is waiting for an answer: the run stops what depends on it.

    A ``BaseException``: it is not a node failure, so error policies
    (``on_error``), ``on_node_error`` hooks and retries never see it.
    ``requests`` are the public requests (``interrupt_id``, ``node_id``,
    ``node_path``, ``kind``, ``message``, ``schema``, ``payload``).
    """

    def __init__(self, requests: Iterable[dict] = ()):
        self.requests = tuple(requests)
        super().__init__(f"{len(self.requests)} interrupt(s) waiting for an answer")


class InterruptError(ExecutionStorageError):
    """A typed refusal about interrupts; ``code`` says which.

    ``interrupt_unknown``: no request of the record has this id.
    ``interrupt_already_answered``: the request was answered by an earlier continuation.
    ``interrupt_answer_invalid``: the answer does not match the request's schema.
    ``interrupt_resume_requires_record``: answers were given without a record to continue.
    ``interrupt_requires_execution_store``: the graph can interrupt but the run is not recorded.
    ``interrupt_payload_invalid``: the request's payload is not JSON.
    ``interrupt_inside_tool_unsupported``: an interrupt node ran inside a tool call.
    """


def interrupt_id(scope: Any, execution_id: str, key: Optional[str] = None) -> str:
    """The id of a request: stable across continuations of the same node invocation."""
    return hashlib.sha256(canonical_bytes([scope.instance_id, execution_id, key])).hexdigest()[:32]


def answer_schema(kind: str, schema: Optional[dict] = None, choices: Optional[list] = None) -> dict:
    """The JSON Schema every answer to a request of this kind must match."""
    if kind == 'approval':
        return copy.deepcopy(APPROVAL_SCHEMA)
    if kind == 'choice':
        return {'type': 'string', 'enum': list(choices or ())}
    return copy.deepcopy(schema) if schema is not None else {'type': 'string'}


def check_schema(schema: Any) -> None:
    """Raise ValueError when ``schema`` is not a valid JSON Schema."""
    from jsonschema import validators
    if not isinstance(schema, dict):
        raise ValueError('schema must be a JSON Schema object')
    try:
        validators.validator_for(schema).check_schema(schema)
    except Exception as error:
        raise ValueError(f'Invalid JSON Schema: {getattr(error, "message", error)}') from None


def answer_problem(value: Any, schema: dict) -> Optional[str]:
    """Why ``value`` does not answer a request with ``schema`` (None when it does)."""
    try:
        canonical_bytes(value)
    except (TypeError, ValueError):
        return 'the answer is not JSON'
    from jsonschema import validators
    error = next(validators.validator_for(schema)(schema).iter_errors(value), None)
    if error is None:
        return None
    path = '.'.join(str(part) for part in error.absolute_path) or 'answer'
    return f'{path}: {error.message}'


def recorded_interrupts(record: Any) -> dict:
    """Every request of an execution record by id: the request, its status and answer."""
    checkpoint = getattr(getattr(record, 'state', None), 'checkpoint', None) or {}
    return checkpoint.get('interrupts', {}) if isinstance(checkpoint, dict) else {}


def pending_interrupts(record: Any) -> list[dict]:
    """The public requests a record waits on (status ``pending``), in the order they were made."""
    return [copy.deepcopy(entry['request']) for entry in recorded_interrupts(record).values()
            if entry.get('status') == 'pending']


def check_answers(record: Any, answers: Optional[Mapping[str, Any]]) -> None:
    """Refuse answers that cannot continue ``record``, before anything is claimed or run."""
    if not answers:
        return
    if not isinstance(answers, Mapping):
        raise InterruptError('interrupt_answer_invalid', 'Answers are a mapping of interrupt_id to answer')
    known = recorded_interrupts(record)
    for key, value in answers.items():
        entry = known.get(key)
        if entry is None:
            raise InterruptError('interrupt_unknown', f"The record has no interrupt '{key}'")
        if entry.get('status') != 'pending':
            raise InterruptError('interrupt_already_answered', f"Interrupt '{key}' was already answered")
        problem = answer_problem(value, entry['request']['schema'])
        if problem is not None:
            raise InterruptError('interrupt_answer_invalid', f"Answer to interrupt '{key}' is invalid ({problem})")


def stored_answer(scope: Any, key: str) -> tuple[bool, Any]:
    """(True, answer) when the run's record holds an answer to request ``key``."""
    entry = ((scope.recorder.state.checkpoint or {}).get('interrupts') or {}).get(key)
    if entry is not None and entry.get('status') == 'answered':
        return True, copy.deepcopy(entry['answer'])
    return False, None


async def record_request(scope: Any, node_id: str, request: dict) -> None:
    """Keep a request in the record (pending) unless the record already has it."""
    entry = ((scope.recorder.state.checkpoint or {}).get('interrupts') or {}).get(request['interrupt_id'])
    if entry is not None and entry.get('request') == request:
        return
    await scope.record('interrupt_requested', {'interrupt_id': request['interrupt_id'], 'kind': request['kind'],
                                               'request_digest': hashlib.sha256(canonical_bytes(request)).hexdigest()},
                       node_id=node_id, private_state={'request': request})


async def record_answers(scope: Any, answers: Optional[Mapping[str, Any]]) -> None:
    """Keep the continuation's answers in the record before any node runs."""
    for key, value in (answers or {}).items():
        await scope.record('interrupt_answered', {'interrupt_id': key,
                                                  'answer_digest': hashlib.sha256(canonical_bytes(value)).hexdigest()},
                           private_state={'answer': copy.deepcopy(value)})


def mark_approval(tool: Any, approval: Any) -> Any:
    """Declare on a tool object that its calls wait for approval (``data.approval``)."""
    if approval is not None:
        tool._tool_approval = approval.model_dump() if hasattr(approval, 'model_dump') else dict(approval)
    return tool


def make_request(scope: Any, node_id: str, execution_id: str, *, kind: str, message: Optional[str],
                 schema: dict, payload: Any, key: Optional[str] = None) -> dict:
    """The public request of one interrupt."""
    try:
        canonical_bytes(payload)
    except (TypeError, ValueError):
        raise InterruptError('interrupt_payload_invalid',
                             f"Interrupt payload of node '{node_id}' is not JSON") from None
    return {'interrupt_id': interrupt_id(scope, execution_id, key), 'node_id': node_id,
            'node_path': [*scope.path, node_id], 'kind': kind, 'message': message,
            'schema': copy.deepcopy(schema), 'payload': copy.deepcopy(payload)}
