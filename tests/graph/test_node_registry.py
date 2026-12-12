"""The node registry: one definition per node type, and the sites derived from it.

build() constructs nodes through the registry, the handle and lifecycle tables
are computed from it, the catalog exports it, and edge port types are checked
against it (warnings only).
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from typing import Optional

import pytest
from pydantic import BaseModel, ConfigDict

from magic_agents import run_agent
from magic_agents.agt_flow import build, create_node
from magic_agents.models.factory.Nodes import ModelAgentFlowTypesModel
from magic_agents.node_system.Node import Node
from magic_agents.registry import (
    CATALOG_VERSION,
    PORT_TYPE_MISMATCH,
    NodeDefinition,
    Port,
    PortType,
    catalog,
    get_definition,
    node_types,
    port_compatibility,
    port_type_diagnostics,
    register_node,
    unregister_node,
)
from magic_agents.util import handle_registry, lifecycle_hook_validation

BUILTIN_TYPES = {
    'chat', 'client', 'codex', 'conditional', 'constant', 'end', 'fetch', 'hook', 'inner', 'llm', 'loop',
    'mcp', 'memory', 'node_tool', 'parser', 'python_exec', 'send_message', 'skills', 'text', 'unique_id',
    'user_input', 'void', 'interrupt', 'store',
}

# Minimal valid data for types whose config model has required fields.
REQUIRED_DATA = {
    'parser': {'text': '{{ x }}'},
    'conditional': {'condition': "{{ 'a' }}"},
    'mcp': {'servers': [{'command': 'server'}]},
    'node_tool': {'tool': {'type': 'function', 'function': {
        'name': 'lookup', 'description': 'd', 'parameters': {'type': 'object', 'properties': {}}}}},
    'skills': {'schema_version': 1, 'skills': [
        {'id': 's', 'name': 'S', 'description': 'd', 'prompt': 'p', 'props': {}}]},
}


def edge(identifier, source, target, source_handle, target_handle):
    return {'id': identifier, 'source': source, 'target': target,
            'sourceHandle': source_handle, 'targetHandle': target_handle}


# ── every type is registered and constructs through the registry ──────────

def test_every_builtin_type_is_registered_with_a_constant():
    assert set(node_types()) == BUILTIN_TYPES
    constants = {name: getattr(ModelAgentFlowTypesModel, name)
                 for name in dir(ModelAgentFlowTypesModel) if name.isupper()}
    assert set(constants.values()) == BUILTIN_TYPES
    assert ModelAgentFlowTypesModel.TOOL == 'node_tool'
    assert ModelAgentFlowTypesModel.LLM == 'llm'
    with pytest.raises(AttributeError):
        ModelAgentFlowTypesModel.NOT_A_NODE_TYPE


@pytest.mark.parametrize('node_type', sorted(BUILTIN_TYPES))
def test_every_type_constructs_through_its_definition(node_type):
    definition = get_definition(node_type)
    node = {'id': f'n-{node_type}', 'type': node_type, 'data': REQUIRED_DATA.get(node_type, {})}

    built = definition.create(node)
    via_build = create_node(node, load_chat=None)

    assert isinstance(built, definition.resolve_node_class())
    assert type(via_build) is type(built)
    assert built.node_id == f'n-{node_type}'
    assert definition.category and definition.title


def test_config_model_still_rejects_unknown_fields():
    with pytest.raises(ValueError):
        create_node({'id': 't', 'type': 'text', 'data': {'text': 'x', 'unknown_field': 1}}, load_chat=None)


def test_unknown_type_fails_and_lists_registered_types():
    with pytest.raises(ValueError, match='Unsupported node type: nope') as error:
        create_node({'id': 'n', 'type': 'nope'}, load_chat=None)
    for node_type in BUILTIN_TYPES:
        assert node_type in str(error.value)


# ── catalog ───────────────────────────────────────────────────────────────

def test_catalog_is_json_and_stable():
    first, second = catalog(), catalog()

    text = json.dumps(first)
    assert json.loads(text) == first
    assert json.dumps(second) == text
    assert first['catalog_version'] == CATALOG_VERSION
    # Nodes come in category order, then by type.
    category_order = [category['slug'] for category in first['categories']]
    keys = [(category_order.index(node['category']), node['type']) for node in first['nodes']]
    assert keys == sorted(keys)
    assert {p['name'] for p in first['port_types']} >= {
        'TEXT', 'JSON', 'MESSAGES', 'MODEL', 'TOOL', 'SKILL', 'SCHEMA', 'CONTEXT', 'IMAGE', 'AUDIO', 'FILE', 'ANY'}
    by_type = {node['type']: node for node in first['nodes']}
    assert set(by_type['end']['config_schema']['properties']) == {'output', 'error', 'policy'}
    assert by_type['void']['config_schema'] is None
    assert by_type['llm']['config_schema']['type'] == 'object'
    # Ports are listed by their graph JSON version 2 names, never internal handles.
    llm_inputs = {port['name']: port for port in by_type['llm']['inputs']}
    assert llm_inputs['client']['port'] == 'MODEL'
    assert llm_inputs['tools']['multiple'] is True
    assert by_type['llm']['input_families'] == []
    assert not any('handle' in json.dumps(port) for node in first['nodes'] for port in node['inputs'] + node['outputs'])


def test_catalog_cli_prints_the_catalog():
    result = subprocess.run([sys.executable, '-m', 'magic_agents.registry', '--compact'],
                            capture_output=True, text=True, check=True, timeout=60)
    printed = json.loads(result.stdout)
    assert printed['catalog_hash'] == catalog()['catalog_hash']
    assert len(printed['nodes']) == len(BUILTIN_TYPES)


# ── port types ────────────────────────────────────────────────────────────

def test_port_compatibility_rules():
    assert port_compatibility('TEXT', 'TEXT').compatible
    assert port_compatibility('MODEL', 'ANY').compatible and port_compatibility('ANY', 'TOOL').compatible
    assert port_compatibility('TEXT', 'JSON').coercion == 'parse'
    assert port_compatibility('JSON', 'TEXT').coercion == 'stringify'
    assert port_compatibility('SCHEMA', 'JSON').coercion == 'subtype'
    assert port_compatibility('CONTEXT', 'TEXT').coercion == 'subtype'
    assert not port_compatibility('TEXT', 'MODEL')
    assert not port_compatibility('JSON', 'TOOL')
    assert not port_compatibility('MESSAGES', 'TEXT')
    # A custom type string connects only to itself and to ANY.
    assert port_compatibility('VECTOR', 'VECTOR').compatible
    assert port_compatibility('VECTOR', 'ANY').compatible
    assert not port_compatibility('VECTOR', 'JSON')


def test_mismatched_edge_warns_with_edge_and_both_port_types():
    graph = {
        'nodes': [
            {'id': 'input', 'type': 'user_input'},
            {'id': 'label', 'type': 'text', 'data': {'text': 'gpt'}},
            {'id': 'llm', 'type': 'llm', 'data': {}},
            {'id': 'end', 'type': 'end'},
        ],
        'edges': [
            edge('input-llm', 'input', 'llm', 'handle_user_message', 'handle_user_message'),
            edge('label-llm', 'label', 'llm', 'handle_text_output', 'handle-client-provider'),
            edge('llm-end', 'llm', 'end', 'handle_generated_content', 'handle_flow_input'),
        ],
    }

    model = build(graph, message='hi')

    warnings = [d for d in model.get_contract_warnings() if d['code'] == PORT_TYPE_MISMATCH]
    assert len(warnings) == 1
    warning = warnings[0]
    assert warning['severity'] == 'warning'
    assert warning['edge_id'] == 'label-llm'
    assert (warning['source_port_type'], warning['target_port_type']) == ('TEXT', 'MODEL')
    for part in ('label-llm', 'TEXT', 'MODEL', 'handle_text_output', 'handle-client-provider'):
        assert part in warning['error_message']
    # Warning only: it never blocks the graph.
    assert not any(e.get('code') == PORT_TYPE_MISMATCH for e in (model._validation_errors or []))


def test_version_1_contract_mode_off_no_longer_hides_port_type_warnings():
    # Graph JSON version 2 has no contract_config; the migration drops it.
    graph = {
        'contract_config': {'mode': 'off'},
        'nodes': [{'id': 'input', 'type': 'user_input'}, {'id': 'label', 'type': 'text', 'data': {'text': 'x'}},
                  {'id': 'llm', 'type': 'llm', 'data': {}}],
        'edges': [edge('label-llm', 'label', 'llm', 'handle_text_output', 'handle-client-provider')],
    }
    warnings = build(graph, message='hi').get_contract_warnings()
    assert [d['edge_id'] for d in warnings if d['code'] == PORT_TYPE_MISMATCH] == ['label-llm']


def test_port_types_follow_renames_and_modes():
    nodes = [
        {'id': 'label', 'type': 'text', 'data': {'text': 'x', 'handles': {'output': 'label_out'}}},
        {'id': 'api', 'type': 'fetch', 'data': {'url': 'https://example.test'}},
        {'id': 'api_tool', 'type': 'fetch', 'data': {'url': 'https://example.test', 'tool_mode': True}},
        {'id': 'json_llm', 'type': 'llm', 'data': {'json_output': True}},
        {'id': 'llm', 'type': 'llm', 'data': {'handles': {'tool_prefix': 'tools-'}}},
        {'id': 'codex', 'type': 'codex', 'data': {}},
    ]
    edges = [
        edge('renamed', 'label', 'codex', 'label_out', 'handle_codex_input'),          # TEXT -> TEXT
        edge('data-as-tool', 'api', 'llm', 'handle_fetch_output', 'tools-0'),        # JSON -> TOOL
        edge('tool', 'api_tool', 'llm', 'handle_fetch_output', 'tools-1'),           # TOOL -> TOOL
        edge('json-text', 'json_llm', 'codex', 'handle_generated_content', 'handle_codex_input'),  # JSON -> TEXT
    ]

    diagnostics = port_type_diagnostics(nodes, edges)

    assert [(d['edge_id'], d['source_port_type'], d['target_port_type']) for d in diagnostics] == [
        ('data-as-tool', 'JSON', 'TOOL')]


# ── derived tables equal the hand-written tables they replace ─────────────
# The values below are the literals handle_registry.py and
# lifecycle_hook_validation.py held before they were computed from the registry.

OLD_OUTPUT_HANDLES = {
    'chat': {'handle_chat_output'}, 'client': {'handle-client-provider'}, 'codex': {'handle_user_message'},
    'conditional': set(), 'constant': {'handle_constant_output'}, 'end': {'handle_end_output'},
    'fetch': {'handle-tool-definition', 'handle_fetch_output'},
    'hook': {'handle-debug-output', 'handle-feedback-output', 'handle-user-output'},
    'inner': {'handle_content_stream', 'handle_execution_content', 'handle_execution_extras'},
    'llm': {'handle-tool-calls', 'handle_generated_content', 'handle_streaming_content'},
    'loop': {'handle_end', 'handle_item'}, 'mcp': {'handle-tool-definition'}, 'memory': {'handle_memory_output'},
    'node_tool': {'handle-tool-definition'}, 'parser': {'handle_parser_output'},
    'python_exec': {'handle-python_exec-result', 'handle-tool-definition'},
    'send_message': {'content', 'handle_message_output'}, 'skills': {'handle-skills'},
    'text': {'handle_text_output'},
    'user_input': {'handle_client_extras', 'handle_user_files', 'handle_user_images', 'handle_user_message'},
    'void': set(),
}
OLD_INPUT_HANDLES = {
    'chat': set(), 'client': {'handle-client-engine', 'handle-client-model'}, 'codex': {'handle_codex_input'},
    'conditional': {'handle-client-provider', 'handle_input'}, 'constant': set(), 'end': {'handle_flow_input'},
    'fetch': {'handle-fetch-data', 'handle-fetch-headers', 'handle-fetch-json_data', 'handle-fetch-method',
              'handle-url', 'handle_fetch_input'},
    'hook': {'handle-hook-context'}, 'inner': {'handle_client_extras', 'handle_user_message'},
    'llm': {'handle-chat', 'handle-client-provider', 'handle-llm-reasoning_effort', 'handle-skills',
            'handle-system-context', 'handle-tool-definition', 'handle_user_message'},
    'loop': {'handle_list', 'handle_loop'}, 'mcp': set(), 'memory': {'handle-client-provider', 'handle_memory_input'},
    'node_tool': set(), 'parser': {'handle_parser_input'},
    'python_exec': {'handle-python_exec-max_output_chars', 'handle-python_exec-safety_mode',
                    'handle-python_exec-timeout'},
    'send_message': {'handle_send_extra'}, 'skills': set(), 'text': {'handle_flow_input'}, 'user_input': set(),
    'void': set(),
}
_ONE = ('one', True, 'first-wins', False)
OLD_PORT_CARDINALITY = {
    'chat': {}, 'client': {'handle-client-engine': _ONE, 'handle-client-model': _ONE},
    'codex': {'handle_codex_input': _ONE},
    'conditional': {'handle-client-provider': _ONE, 'handle_input': ('many', False, 'merge', True)},
    'constant': {}, 'end': {'handle_flow_input': ('many', False, 'collect', True)},
    'fetch': {h: _ONE for h in ('handle-fetch-data', 'handle-fetch-headers', 'handle-fetch-json_data',
                                'handle-fetch-method', 'handle-url', 'handle_fetch_input')},
    'hook': {'handle-hook-context': _ONE},
    'inner': {'handle_client_extras': _ONE, 'handle_user_message': _ONE},
    'llm': {'handle-chat': _ONE, 'handle-client-provider': _ONE, 'handle-llm-reasoning_effort': _ONE,
            'handle-skills': ('many', False, 'collect', True), 'handle-system-context': _ONE,
            'handle-tool-definition': ('many', False, 'collect', True), 'handle_user_message': _ONE},
    'loop': {'handle_list': _ONE, 'handle_loop': ('many', False, 'collect', True)},
    'mcp': {}, 'memory': {'handle_memory_input': _ONE}, 'node_tool': {},
    'parser': {'handle_parser_input': ('many', False, 'first-wins', True)},
    'python_exec': {h: _ONE for h in ('handle-python_exec-max_output_chars', 'handle-python_exec-safety_mode',
                                      'handle-python_exec-timeout')},
    'send_message': {'handle_send_extra': _ONE}, 'text': {'handle_flow_input': _ONE}, 'user_input': {},
    'void': {'handle-void': ('many', False, 'first-wins', True)},
}
OLD_DYNAMIC_HANDLE_PATTERNS = ['handle-tool-definition-', 'handle_parser_input_', 'handle-tool-']
OLD_EXECUTABLE_TYPES = BUILTIN_TYPES - {'hook', 'skills'}
_LLM_SETTINGS = ('temperature', 'top_p', 'max_tokens', 'reasoning_effort', 'stream', 'iterate')
OLD_INPUT_ALIASES = {
    'llm': {'handle-client-provider': ('client_provider', 'client'), 'handle-chat': ('chat',),
            'handle-system-context': ('system_context', 'system'), 'handle_user_message': ('user_message', 'message'),
            **{f'handle-llm-{key}': (key,) for key in _LLM_SETTINGS},
            'handle-llm-json_output': ('json_output', 'json_mode')},
    'fetch': {'handle-url': ('url',), 'handle-fetch-method': ('method',), 'handle-fetch-data': ('data',),
              'handle-fetch-json_data': ('json_data',), 'handle-fetch-headers': ('headers',),
              'handle_fetch_input': ('input',)},
    'chat': {'handle-system-context': ('system_context', 'system'), 'handle_user_message': ('user_message', 'message'),
             'handle_messages': ('messages',), 'handle_user_files': ('user_files', 'files'),
             'handle_user_images': ('user_images', 'images')},
    'conditional': {'handle_input': ('input', 'context'), 'handle-client-provider': ('client_provider', 'client')},
    'memory': {'handle_memory_input': ('input',), 'handle-client-provider': ('client',)},
    'loop': {'handle_list': ('input_list', 'list'), 'handle_loop': ('input_loop', 'loop')},
    'inner': {'handle_user_message': ('input', 'user_message'), 'handle_client_extras': ('client_extras',)},
    'python_exec': {f'handle-python_exec-{key}': (key,) for key in ('safety_mode', 'timeout', 'max_output_chars')},
    'codex': {'handle_codex_input': ('input',)},
    'send_message': {'handle_send_extra': ('send_extra', 'extra')},
}
OLD_CONFIG_INPUTS = {
    'llm': {f'handle-llm-{key}' for key in (*_LLM_SETTINGS, 'json_output')},
    'python_exec': {f'handle-python_exec-{key}' for key in ('safety_mode', 'timeout', 'max_output_chars')},
}
OLD_RESOURCE_INPUTS = {node_type: {'handle-client-provider'} for node_type in ('llm', 'conditional', 'memory')}

# Real ports the hand-written tables left out.
ADDED_OUTPUTS = {'hook': {'handle-child-call'}, 'inner': {'handle-tool-definition', 'handle_reasoning_stream'},
                 # A named graph input's value and the run's conversation (graph JSON version 2).
                 'user_input': {'handle_input_value', 'handle_user_history'},
                 # Structured output and reasoning.
                 'llm': {'handle_structured_output', 'handle_reasoning_content', 'handle_streaming_reasoning'},
                 # Node types added since.
                 'unique_id': {'handle_unique_id_output'},
                 'interrupt': {'handle_interrupt_answer', 'handle_interrupt_decision'},
                 'store': {'handle_store_value_output', 'handle_store_missing', 'handle_store_key_output',
                           'handle_store_deleted', 'handle_store_keys', 'handle_store_entries'}}
ADDED_INPUTS = {
    'chat': {'handle-system-context', 'handle_user_message', 'handle_messages', 'handle_user_files',
             'handle_user_images'},
    'llm': {f'handle-llm-{key}' for key in ('temperature', 'top_p', 'max_tokens', 'stream', 'iterate', 'json_output',
                                            'schema')},
    'void': {'handle-void'},
    # The conversation an inner graph's chat input and chat nodes receive.
    'inner': {'handle_inner_history'},
    'unique_id': {'handle_flow_input'},
    'interrupt': {'handle_interrupt_payload', 'handle_interrupt_message'},
    'store': {'handle_store_key', 'handle_store_value', 'handle_store_prefix'},
    # The until mode's first item and the loop's settings for one run.
    'loop': {'handle_start', 'handle_max_iterations', 'handle_delay'},
    # Bytes: a raw binary body and multipart file parts.
    'fetch': {'handle-fetch-binary', 'handle-fetch-files'},
}
ADDED_CARDINALITY = {'skills': {}, 'llm': {'handle-llm-schema': _ONE}, 'inner': {'handle_inner_history': _ONE},
                     'unique_id': {'handle_flow_input': _ONE},
                     'interrupt': {'handle_interrupt_payload': _ONE, 'handle_interrupt_message': _ONE},
                     'store': {'handle_store_key': _ONE, 'handle_store_value': _ONE, 'handle_store_prefix': _ONE}}
# Every input declares whether it takes one value or collects; these took the last
# value of several edges without saying so (the conditional's input claimed to merge).
ADDED_CARDINALITY['chat'] = {handle: _ONE for handle in ADDED_INPUTS['chat']}
ADDED_CARDINALITY['llm'].update({f'handle-llm-{key}': _ONE for key in (
    'temperature', 'top_p', 'max_tokens', 'stream', 'iterate', 'json_output')})
ADDED_CARDINALITY['memory'] = {'handle-client-provider': _ONE}
ADDED_CARDINALITY['conditional'] = {'handle_input': _ONE}
ADDED_CARDINALITY['loop'] = {handle: _ONE for handle in ADDED_INPUTS['loop']}
ADDED_CARDINALITY['fetch'] = {handle: _ONE for handle in ADDED_INPUTS['fetch']}
ADDED_ALIASES = {
    'llm': {'handle-skills': ('skills',), 'handle-llm-schema': ('schema',)},
    'client': {'handle-client-model': ('model',), 'handle-client-engine': ('engine',)},
    'hook': {'handle-hook-context': ('hook_context',)},
    'inner': {'handle_inner_history': ('history',)},
    'interrupt': {'handle_interrupt_payload': ('payload',), 'handle_interrupt_message': ('message',)},
    'loop': {'handle_start': ('start',), 'handle_max_iterations': ('max_iterations',), 'handle_delay': ('delay',)},
    'fetch': {'handle-fetch-binary': ('binary',), 'handle-fetch-files': ('files',)},
}
ADDED_CONFIG_INPUTS = {'client': {'handle-client-model', 'handle-client-engine'}, 'llm': {'handle-llm-schema'},
                       'loop': {'handle_max_iterations', 'handle_delay'}}


def _merge(old, added):
    merged = {key: (set(value) if isinstance(value, set) else dict(value)) for key, value in old.items()}
    for key, value in added.items():
        if isinstance(value, set):
            merged[key] = merged.get(key, set()) | value
        else:
            merged[key] = {**merged.get(key, {}), **value}
    return merged


def test_derived_handle_tables_equal_the_old_tables_plus_missing_ports():
    assert {k: set(v) for k, v in handle_registry.CANONICAL_OUTPUT_HANDLES.items()} == _merge(
        OLD_OUTPUT_HANDLES, ADDED_OUTPUTS)
    assert {k: set(v) for k, v in handle_registry.CANONICAL_INPUT_HANDLES.items()} == _merge(
        OLD_INPUT_HANDLES, ADDED_INPUTS)
    derived_cardinality = {
        node_type: {handle: (c.cardinality, c.exclusive, c.merge_policy, c.multi_compatible)
                    for handle, c in ports.items()}
        for node_type, ports in handle_registry.PORT_CARDINALITY.items()
    }
    assert derived_cardinality == _merge(OLD_PORT_CARDINALITY, ADDED_CARDINALITY)
    # Plus the handles of the inner node's derived ports (its subgraph's named inputs and outputs).
    assert list(handle_registry.DYNAMIC_HANDLE_PATTERNS) == [
        'handle-tool-definition-', 'handle-inner-output-', 'handle_parser_input_', 'handle-inner-input-',
        'handle-tool-']
    assert set(OLD_DYNAMIC_HANDLE_PATTERNS) < set(handle_registry.DYNAMIC_HANDLE_PATTERNS)


def test_derived_lifecycle_tables_equal_the_old_tables_plus_missing_ports():
    assert set(lifecycle_hook_validation.EXECUTABLE_TYPES) == OLD_EXECUTABLE_TYPES
    assert {k: dict(v) for k, v in lifecycle_hook_validation.INPUT_ALIASES.items()} == _merge(
        OLD_INPUT_ALIASES, ADDED_ALIASES)
    assert {k: set(v) for k, v in lifecycle_hook_validation.CONFIG_INPUTS.items()} == _merge(
        OLD_CONFIG_INPUTS, ADDED_CONFIG_INPUTS)
    assert {k: set(v) for k, v in lifecycle_hook_validation.RESOURCE_INPUTS.items()} == OLD_RESOURCE_INPUTS


def test_handle_functions_read_the_registry():
    assert handle_registry.get_port_cardinality('llm', 'handle-tool-definition-3').cardinality == 'many'
    assert handle_registry.is_dynamic_handle('handle_parser_input_2')
    assert handle_registry.is_valid_source_handle('handle-tool-definition', 'inner')[0]
    assert not handle_registry.is_valid_source_handle('handle_end_output', 'text')[0]


# ── a node type registered elsewhere needs no other module ────────────────

class UpperNodeModel(BaseModel):
    model_config = ConfigDict(extra='forbid')
    suffix: str = ''


class NodeUpper(Node):
    """Upper-cases its text input."""

    DEFAULT_INPUT = 'handle_upper_input'
    DEFAULT_OUTPUT = 'handle_upper_output'

    def __init__(self, data: UpperNodeModel, handles: Optional[dict] = None, **kwargs):
        super().__init__(**kwargs)
        handles = handles or {}
        self.suffix = data.suffix
        self.INPUT_HANDLE = handles.get('input', self.DEFAULT_INPUT)
        self.OUTPUT_HANDLE = handles.get('output', self.DEFAULT_OUTPUT)

    async def process(self, chat_log):
        text = self.get_input(self.INPUT_HANDLE) or ''
        yield self.yield_static(text.upper() + self.suffix, content_type=self.OUTPUT_HANDLE)


@pytest.fixture
def upper_node_type():
    definition = register_node(NodeDefinition(
        type='test_upper', title='Upper case', category='values', node_class=NodeUpper,
        config_model=UpperNodeModel,
        inputs=(Port(NodeUpper.DEFAULT_INPUT, PortType.TEXT, cardinality='one', rename=('input',)),),
        outputs=(Port(NodeUpper.DEFAULT_OUTPUT, PortType.TEXT, rename=('output',)),),
    ))
    yield definition
    unregister_node('test_upper')


@pytest.mark.asyncio
async def test_registered_node_type_builds_and_runs(upper_node_type):
    assert ModelAgentFlowTypesModel.TEST_UPPER == 'test_upper'
    assert 'test_upper' in {node['type'] for node in catalog()['nodes']}
    assert handle_registry.CANONICAL_INPUT_HANDLES['test_upper'] == {'handle_upper_input'}
    assert 'test_upper' in lifecycle_hook_validation.EXECUTABLE_TYPES

    graph = build({
        'nodes': [
            {'id': 'input', 'type': 'user_input'},
            {'id': 'upper', 'type': 'test_upper', 'data': {'suffix': '!'}},
            {'id': 'send', 'type': 'send_message', 'data': {'message': 'Done'}},
            {'id': 'end', 'type': 'end'},
        ],
        'edges': [
            edge('input-upper', 'input', 'upper', 'handle_user_message', 'handle_upper_input'),
            edge('upper-send', 'upper', 'send', 'handle_upper_output', 'handle_send_extra'),
            edge('send-end', 'send', 'end', 'handle_message_output', 'handle_flow_input'),
        ],
    }, message='hi')

    assert not graph._validation_errors
    assert graph.get_contract_errors() == [] and graph.get_contract_warnings() == []
    events = [event async for event in run_agent(graph)]
    content = [event for event in events if event.get('type') == 'content']
    assert [event['content'].extras for event in content] == [{'text': 'HI!'}]


def test_unregistered_node_type_is_gone(upper_node_type):
    unregister_node('test_upper')
    try:
        assert get_definition('test_upper') is None
        assert 'test_upper' not in handle_registry.CANONICAL_INPUT_HANDLES
        with pytest.raises(AttributeError):
            ModelAgentFlowTypesModel.TEST_UPPER
    finally:
        register_node(upper_node_type)


def test_duplicate_registration_is_rejected():
    with pytest.raises(ValueError, match='already registered'):
        register_node(get_definition('text'))


# ── graph JSON version 2 port names ──────────────────────────────────────

def _catalog_views(node):
    """Every shape of a catalog node: the base ports, then each mode applied."""
    base = {key: node[key] for key in ('inputs', 'outputs')}
    yield None, base
    for mode in node['modes']:
        yield mode['name'], {key: mode.get(key, base[key]) for key in ('inputs', 'outputs')}


@pytest.mark.parametrize('node_type', sorted(BUILTIN_TYPES))
def test_every_port_has_one_short_name_per_node_direction_and_mode(node_type):
    node = next(entry for entry in catalog()['nodes'] if entry['type'] == node_type)
    for mode, view in _catalog_views(node):
        for direction in ('inputs', 'outputs'):
            names = [port['name'] for port in view[direction]]
            assert len(names) == len(set(names)), (node_type, mode, direction, names)
            for name in names:
                assert re.fullmatch(r'[a-z][a-z0-9_]*', name) and not name.startswith('handle'), (node_type, name)


def test_llm_tools_is_one_multi_input_and_tool_providers_share_the_tool_output():
    by_type = {node['type']: node for node in catalog()['nodes']}
    tools = next(port for port in by_type['llm']['inputs'] if port['name'] == 'tools')
    assert (tools['port'], tools['cardinality']) == ('TOOL', 'many')
    tool_outputs = {
        'node_tool': by_type['node_tool']['outputs'],
        'mcp': by_type['mcp']['outputs'],
        'python_exec': by_type['python_exec']['outputs'],
        'fetch (tool_mode)': next(m for m in by_type['fetch']['modes'] if m['name'] == 'tool')['outputs'],
        'inner (tool_mode)': next(m for m in by_type['inner']['modes'] if m['name'] == 'tool')['outputs'],
    }
    assert {kind: [(p['name'], p['port']) for p in ports] for kind, ports in tool_outputs.items()} == {
        kind: [('tool', 'TOOL')] for kind in tool_outputs}


def test_a_definition_with_two_ports_of_the_same_name_is_rejected():
    with pytest.raises(ValueError, match="names two input ports"):
        NodeDefinition(type='twice', title='Twice', category='values', node_class=NodeUpper,
                       inputs=(Port('handle_a', PortType.TEXT, name='text'), Port('handle_b', PortType.TEXT, name='text')))
    with pytest.raises(ValueError, match='lower snake_case'):
        Port('handle_a', PortType.TEXT, name='Bad-Name')


def test_an_unnamed_port_takes_its_name_from_its_first_rename_or_its_handle():
    assert Port('handle_x_output', PortType.TEXT, rename=('output_content', 'x')).name == 'content'
    assert Port('handle-client-model', PortType.TEXT).name == 'client_model'
