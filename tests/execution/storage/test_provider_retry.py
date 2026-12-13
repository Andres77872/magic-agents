"""Only a linked provider retry resolves the preceding dispatch."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
from magic_llm.engine.attempt_control import ProviderAttempt, ProviderAttemptOutcome

from magic_agents.execution.llm_storage import CoreAttemptControl
from magic_agents.execution.recorder import CoreRecorder, CoreScope, NodeInvocation
from tests.execution.storage.test_recorder import Store, config


@pytest.mark.asyncio
@pytest.mark.parametrize('status,output,operation,parent,resolved', [
    ('failed', False, 'call', 'first', True),
    ('failed', False, 'other', 'first', False),
    ('failed', False, 'call', None, False),
    ('cancelled', False, 'call', 'first', False),
    ('failed', True, 'call', 'first', False),
    ('completed', True, 'call', 'first', False),
])
async def test_linked_retry(status, output, operation, parent, resolved):
    store = Store()
    snapshot = config(store).execution_snapshot
    core = CoreRecorder(store, snapshot)
    await core.start()
    scope = CoreScope(core, SimpleNamespace(nodes={}), (), snapshot.identity.run_id,
                      snapshot.identity.root_execution_id, 'scope', True)
    attempt = ProviderAttempt(request_operation_id='call', provider_attempt_id='first',
        parent_attempt_id=None, provider='openai', model='example', stream=True,
        attempt_index=1, retry_index=1, is_fallback=False, messages=(), generation_options={})
    node = NodeInvocation('llm', 'span', snapshot.cause)
    control = CoreAttemptControl(scope, node)
    try:
        await scope.record('graph_start', {'status': 'running'}, status='running')
        await control.before_attempt(attempt)
        await control.after_attempt(attempt, ProviderAttemptOutcome(status=status, semantic_output=output,
                                    usage_uncertain=True))
        initial = 'succeeded' if status == 'completed' else 'unknown'
        assert store.record.state.effects[0].status == initial
        await control.before_attempt(replace(attempt, request_operation_id=operation,
            provider_attempt_id='second', parent_attempt_id=parent, retry_index=2, attempt_index=2))
        state = store.record.state
        assert {e.attempt_id: e.status for e in state.effects} == {
            'first': 'failed' if resolved else initial, 'second': 'dispatched'}
        saved = state.checkpoint['graphs']['scope']['nodes']['llm']
        assert ('first' in saved.get('confirmed_attempts', {})) == resolved
    finally:
        await core.close()
