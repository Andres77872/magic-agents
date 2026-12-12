"""The ``store`` node: get, put, delete or list keys in the conversation's key-value store."""
import json
import logging
from typing import Optional

from magic_agents.hooks.invocation_control import OperationFailure
from magic_agents.models.factory.Nodes.StoreNodeModel import StoreNodeModel
from magic_agents.node_system.Node import Node
from magic_agents.registry import NodeDefinition, NodeMode, Port, PortType as T, field_equals, register_node

logger = logging.getLogger(__name__)


class NodeStore(Node):
    """One operation on the host's key-value store (magic_agents.kv_store), scoped to the run's conversation."""

    INPUT_KEY = 'handle_store_key'
    INPUT_VALUE = 'handle_store_value'
    INPUT_PREFIX = 'handle_store_prefix'
    OUTPUT_VALUE = 'handle_store_value_output'
    OUTPUT_MISSING = 'handle_store_missing'
    OUTPUT_KEY = 'handle_store_key_output'
    OUTPUT_DELETED = 'handle_store_deleted'
    OUTPUT_KEYS = 'handle_store_keys'
    OUTPUT_ENTRIES = 'handle_store_entries'

    def __init__(self, data: StoreNodeModel, backend=None, handles: Optional[dict] = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self._data = data
        self._backend = backend

    def _failure(self, code: str, message: str, **kwargs) -> OperationFailure:
        return OperationFailure(code, f"Store node '{self.node_id}': {message}", **kwargs)

    def _key(self) -> str:
        key = self.inputs.get(self.INPUT_KEY)
        if not isinstance(key, str) or not key:
            raise self._failure('STORE_KEY_INVALID', f'the key must be non-empty text, got {type(key).__name__}')
        return key

    async def process(self, chat_log):
        backend = self._backend
        if backend is None:
            raise self._failure('STORE_UNBOUND', 'build() was given no store backend (build(..., store=...))')
        scope = getattr(chat_log, 'id_chat', None)
        if scope is None or scope == '':
            raise self._failure('STORE_NO_CONVERSATION',
                                'the run has no conversation id (run_agent(id_chat=...)) to scope the store to')
        scope = str(scope)
        operation = self._data.operation
        if operation in ('list', 'entries'):
            prefix = self.inputs.get(self.INPUT_PREFIX, '')
            if prefix is None:
                prefix = ''
            if not isinstance(prefix, str):
                raise self._failure('STORE_KEY_INVALID', f'the prefix must be text, got {type(prefix).__name__}')
            keys = sorted(await backend.keys(scope, prefix))
            if operation == 'list':
                yield self.yield_static(keys, content_type=self.OUTPUT_KEYS)
                return
            entries = {}
            for key in keys:
                text = await backend.get(scope, key)
                if text is not None:  # expired or deleted since it was listed
                    entries[key] = json.loads(text)
            yield self.yield_static(entries, content_type=self.OUTPUT_ENTRIES)
            return
        key = self._key()
        if operation == 'get':
            text = await backend.get(scope, key)
            if text is None:
                yield self.yield_static(key, content_type=self.OUTPUT_MISSING)
            else:
                yield self.yield_static(json.loads(text), content_type=self.OUTPUT_VALUE)
        elif operation == 'delete':
            yield self.yield_static(bool(await backend.delete(scope, key)), content_type=self.OUTPUT_DELETED)
        else:
            if self.INPUT_VALUE not in self.inputs:
                raise self._failure('STORE_VALUE_MISSING', f"no value arrived to save under '{key}'")
            try:
                text = json.dumps(self.inputs[self.INPUT_VALUE], ensure_ascii=False, allow_nan=False,
                                  separators=(',', ':'))
            except (TypeError, ValueError) as error:
                raise self._failure('STORE_VALUE_NOT_JSON', f'the value is not JSON ({error})') from None
            # The backend's own capacity (for example Redis' 512 MB string): a
            # larger value is refused whole, never cut.
            limit = getattr(backend, 'max_value_bytes', None)
            size = len(text.encode('utf-8'))
            if limit is not None and size > limit:
                raise self._failure('STORE_VALUE_TOO_LARGE',
                                    f"the value is {size} bytes; the store keeps at most {limit}",
                                    details={'bytes': size, 'max_value_bytes': limit})
            await backend.put(scope, key, text, self._data.ttl)
            yield self.yield_static(key, content_type=self.OUTPUT_KEY)


def _create(data: dict, extra: dict, context) -> NodeStore:
    extra = dict(extra)
    extra.pop('handles', None)
    return NodeStore(data=StoreNodeModel(**data), backend=context.node_deps().get('store_backend'), **extra)


_KEY = Port(NodeStore.INPUT_KEY, T.TEXT, 'The key.', cardinality='one', name='key', required=True)

register_node(NodeDefinition(
    type='store',
    title='Store',
    category='values',
    description=('A key-value store that outlives the run: values saved in one run of a conversation are read '
                 'by its later runs and by every tool call of the run, never by another conversation. '
                 "operation 'get' (default), 'put', 'delete', 'list' or 'entries'. The host gives the backend "
                 '(build(..., store=...)); the scope is the run\'s conversation id.'),
    node_class=NodeStore,
    config_model=StoreNodeModel,
    factory=_create,
    inputs=(_KEY,),
    outputs=(
        Port(NodeStore.OUTPUT_VALUE, T.ANY, 'The value saved under the key (when there is one).', name='value'),
        Port(NodeStore.OUTPUT_MISSING, T.TEXT, 'The key, when nothing is saved under it (never saved, deleted or '
             'expired); value is not delivered then.', name='missing'),
    ),
    modes=(
        NodeMode('put', field_equals('operation', 'put'), "operation 'put': save value under key (ttl: expiry).",
                 inputs=(_KEY, Port(NodeStore.INPUT_VALUE, T.ANY, 'The value to save (JSON).', cardinality='one',
                                    name='value', required=True)),
                 outputs=(Port(NodeStore.OUTPUT_KEY, T.TEXT, 'The key, once the value is saved.', name='key'),)),
        NodeMode('delete', field_equals('operation', 'delete'), "operation 'delete': remove key.",
                 outputs=(Port(NodeStore.OUTPUT_DELETED, T.JSON, 'Whether there was a value to remove.',
                               name='deleted'),)),
        NodeMode('list', field_equals('operation', 'list'), "operation 'list': the keys that start with prefix.",
                 inputs=(Port(NodeStore.INPUT_PREFIX, T.TEXT, 'The prefix (none: every key).', cardinality='one',
                              name='prefix'),),
                 outputs=(Port(NodeStore.OUTPUT_KEYS, T.JSON, 'The keys, sorted.', name='keys'),)),
        NodeMode('entries', field_equals('operation', 'entries'),
                 "operation 'entries': every value whose key starts with prefix.",
                 inputs=(Port(NodeStore.INPUT_PREFIX, T.TEXT, 'The prefix (none: every key).', cardinality='one',
                              name='prefix'),),
                 outputs=(Port(NodeStore.OUTPUT_ENTRIES, T.JSON, 'The values by key, {key: value}, in key order.',
                               name='entries'),)),
    ),
))
