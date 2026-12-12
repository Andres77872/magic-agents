"""An execution store held in this process: durable runs without a database.

``MemoryExecutionStore`` implements ``ExecutionStatePort`` (storage.py) with
plain dicts. It is what a caller without a database uses to pause a run at an
``interrupt`` and continue it later: after the run, ``await store.load(identity)``
returns the ``ExecutionRecord``; ``record.model_dump(mode='json')`` is plain JSON
the caller keeps; ``MemoryExecutionStore([ExecutionRecord.model_validate(saved)])``
holds it again for the continuation (docs/wiki/RESUMABLE_RUNS.md).

A record the caller keeps can be changed by whoever holds it. A server that
hands records to its clients must sign them or keep them itself.
"""
from __future__ import annotations

import hashlib
import time
import uuid
from typing import Iterable, Optional

from .storage import (CommitReceipt, ExecutionCause, ExecutionIdentity, ExecutionLease, ExecutionRecord,
                      ExecutionSnapshot, ExecutionState, ExecutionStorageError, ExecutionStorageLimits,
                      ExecutionTransition, ExecutionUsageObservation, ExecutionUsageReceipt, canonical_bytes)

# The records live in this process's memory: these bound what one run may hold there.
DEFAULT_MEMORY_LIMITS = ExecutionStorageLimits(
    max_snapshot_bytes=64 * 1024 * 1024, max_state_bytes=64 * 1024 * 1024,
    max_event_bytes=64 * 1024 * 1024, max_events_per_commit=1024, max_effects=100_000)

_RELEASED = {'completed', 'failed', 'cancelled', 'blocked'}


def execution_snapshot(graph_definition: dict, *, run_id: Optional[str] = None,
                       conversation_id: Optional[str] = None,
                       runtime_revision: str = 'magic-agents') -> ExecutionSnapshot:
    """The snapshot of a run of ``graph_definition`` (the graph JSON as authored)."""
    run_id = run_id or uuid.uuid4().hex
    return ExecutionSnapshot(
        identity=ExecutionIdentity(run_id=run_id, root_execution_id=uuid.uuid4().hex,
                                   conversation_id=conversation_id),
        graph_definition=graph_definition,
        graph_digest=hashlib.sha256(canonical_bytes(graph_definition)).hexdigest(),
        runtime_revision=runtime_revision, cause=ExecutionCause(kind='normal'))


class MemoryExecutionStore:
    """``ExecutionStatePort`` over dicts in this process (one lock-free event loop)."""

    def __init__(self, records: Iterable[ExecutionRecord] = (), *,
                 limits: ExecutionStorageLimits = DEFAULT_MEMORY_LIMITS):
        self.limits = limits
        self._records: dict[tuple, ExecutionRecord] = {}
        self._receipts: dict[str, tuple[str, CommitReceipt]] = {}
        self._usage: dict[tuple, ExecutionUsageReceipt] = {}
        self.events: list = []
        for record in records:
            if not isinstance(record, ExecutionRecord):
                raise TypeError('MemoryExecutionStore holds ExecutionRecord values')
            # A kept record is never owned by the process that kept it.
            self._records[self._key(record.snapshot.identity)] = record.model_copy(
                update={'owner_id': None, 'lease_until_ms': None})

    @staticmethod
    def _key(identity: ExecutionIdentity) -> tuple:
        return identity.run_id, identity.root_execution_id, identity.conversation_id

    def _get(self, identity: ExecutionIdentity) -> ExecutionRecord:
        record = self._records.get(self._key(identity))
        if record is None:
            raise ExecutionStorageError('execution_not_found', 'No execution with this identity')
        return record

    async def create(self, snapshot: ExecutionSnapshot) -> ExecutionRecord:
        if len(canonical_bytes(snapshot.model_dump(mode='json'))) > self.limits.max_snapshot_bytes:
            raise ExecutionStorageError('execution_snapshot_capacity', 'Snapshot exceeds max_snapshot_bytes')
        existing = self._records.get(self._key(snapshot.identity))
        if existing is not None:
            if existing.snapshot != snapshot:
                raise ExecutionStorageError('execution_snapshot_conflict', 'Identity already holds another snapshot')
            return existing
        record = ExecutionRecord(snapshot=snapshot, state=ExecutionState(), version=0, fence=0)
        self._records[self._key(snapshot.identity)] = record
        return record

    async def load(self, identity: ExecutionIdentity) -> Optional[ExecutionRecord]:
        return self._records.get(self._key(identity))

    async def claim(self, identity: ExecutionIdentity, *, expected_version: int,
                    owner_id: str, lease_seconds: float) -> ExecutionLease:
        record = self._get(identity)
        now = int(time.time() * 1000)
        if record.state.status == 'cancelled':
            raise ExecutionStorageError('run_closed', 'A cancelled execution cannot be claimed')
        if record.version != expected_version:
            raise ExecutionStorageError('version_conflict', 'Execution changed since it was read')
        if record.owner_id not in (None, owner_id) and (record.lease_until_ms or 0) > now:
            raise ExecutionStorageError('execution_owned', 'Another owner holds the lease')
        until = now + max(1, int(lease_seconds * 1000))
        record = record.model_copy(update={'version': record.version + 1, 'fence': record.fence + 1,
                                           'owner_id': owner_id, 'lease_until_ms': until})
        self._records[self._key(identity)] = record
        return ExecutionLease(identity=identity, owner_id=owner_id, version=record.version,
                              fence=record.fence, lease_until_ms=until)

    async def commit(self, lease: ExecutionLease, transition: ExecutionTransition) -> CommitReceipt:
        digest = transition.content_digest
        replay = self._receipts.get(transition.operation_id)
        if replay is not None:
            if replay[0] != digest:
                raise ExecutionStorageError('operation_conflict', 'Operation was committed with other content')
            return replay[1]
        record = self._get(lease.identity)
        if record.state.status == 'cancelled':
            raise ExecutionStorageError('run_closed', 'Execution was cancelled')
        if record.owner_id != lease.owner_id or record.fence != lease.fence:
            raise ExecutionStorageError('stale_lease', 'Lease is no longer the current one')
        if record.version != transition.expected_version:
            raise ExecutionStorageError('version_conflict', 'Execution changed since the lease version')
        if len(transition.events) > self.limits.max_events_per_commit:
            raise ExecutionStorageError('execution_event_capacity', 'Commit exceeds max_events_per_commit')
        if any(len(canonical_bytes(event.model_dump(mode='json'))) > self.limits.max_event_bytes
               for event in transition.events):
            raise ExecutionStorageError('execution_event_capacity', 'Event exceeds max_event_bytes')
        if len(canonical_bytes(transition.state.model_dump(mode='json'))) > self.limits.max_state_bytes:
            raise ExecutionStorageError('execution_state_capacity', 'State exceeds max_state_bytes')
        if len(transition.state.effects) > self.limits.max_effects:
            raise ExecutionStorageError('execution_effect_capacity', 'State exceeds max_effects')
        released = transition.state.status in _RELEASED
        record = record.model_copy(update={
            'state': transition.state, 'version': record.version + 1,
            **({'owner_id': None, 'lease_until_ms': None} if released else {})})
        self._records[self._key(lease.identity)] = record
        self.events.extend(transition.events)
        receipt = CommitReceipt(identity=lease.identity, operation_id=transition.operation_id,
                                content_digest=digest, version=record.version, fence=record.fence,
                                status=transition.state.status)
        self._receipts[transition.operation_id] = (digest, receipt)
        return receipt

    async def cancel(self, identity: ExecutionIdentity, *, expected_version: int,
                     operation_id: str, cause: ExecutionCause) -> CommitReceipt:
        record = self._get(identity)
        if record.version != expected_version:
            raise ExecutionStorageError('version_conflict', 'Execution changed since it was read')
        state = record.state.model_copy(update={'status': 'cancelled',
                                                'cancel_generation': record.state.cancel_generation + 1})
        record = record.model_copy(update={'state': state, 'version': record.version + 1,
                                           'owner_id': None, 'lease_until_ms': None})
        self._records[self._key(identity)] = record
        digest = hashlib.sha256(canonical_bytes({'cancel': operation_id})).hexdigest()
        return CommitReceipt(identity=identity, operation_id=operation_id, content_digest=digest,
                             version=record.version, fence=record.fence, status='cancelled')

    async def record_usage(self, identity: ExecutionIdentity,
                           observation: ExecutionUsageObservation) -> ExecutionUsageReceipt:
        self._get(identity)
        key = (*self._key(identity), observation.attempt_id)
        receipt = ExecutionUsageReceipt(identity=identity, attempt_id=observation.attempt_id,
                                        request_digest=observation.request_digest,
                                        usage_digest=observation.usage_digest)
        previous = self._usage.get(key)
        if previous is not None and previous != receipt:
            raise ExecutionStorageError('usage_conflict', 'Usage of this attempt was recorded differently')
        self._usage[key] = receipt
        return receipt
