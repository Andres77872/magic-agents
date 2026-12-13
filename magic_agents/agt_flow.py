"""
Magic Agents Flow Execution Module

This module provides the core execution engine for agent flow graphs.
Uses a reactive event-based execution model for automatic parallel execution.
"""

import asyncio
import copy
import logging
import time
import uuid
from contextlib import aclosing
from typing import Callable, Dict, Any, AsyncGenerator, Optional, Union

from magic_llm.model.ModelChatStream import ChatCompletionModel

from magic_agents.models.factory.AgentFlowModel import AgentFlowModel
from magic_agents.models.factory.EdgeNodeModel import EdgeNodeModel
from magic_agents.models.factory.Nodes import ModelAgentFlowTypesModel
from magic_agents.node_system import NodeEND, NodeInner, sort_edges
from magic_agents.node_system.NodeInner import _copy_value, set_subgraph_conversation
from magic_agents.registry import get_definition, node_types, port_type_diagnostics
from magic_agents.execution import execute_graph_reactive
from magic_agents.spec import GraphValidationError, is_v2, lower_spec, migrate_v1_to_v2
from magic_agents.spec.validate import validate_with_refs
from magic_agents.spec.tools import TOOL_CAPABLE_TYPES, tool_edge_output, tool_slot_family
from magic_agents.util.const import HANDLE_VOID
from magic_agents.util.env_resolver import resolve_connection_placeholders
from magic_agents.util.lifecycle_hook_validation import validate_lifecycle_hooks
from magic_agents.hooks.runtime_config import RuntimeConfig
from magic_agents.hooks.flow_hooks import FlowHooks
from magic_agents.util.graph_validator import (
    ConditionalEdgeValidator,
    validate_edge_handles,
    run_all_validations,
)
from magic_agents.models.factory.AgentFlowModel import (
    AgentFlowModel,
    ContractConfig,
    GraphContractReport,
)

logger = logging.getLogger(__name__)

# Node types that can provide tools to LLM nodes (registry: a TOOL output in any mode).
_TOOL_CAPABLE_TYPES = TOOL_CAPABLE_TYPES

# Contract-report code of the diagnostic build() adds when it migrated a
# version 1 graph (see _as_v2).
GRAPH_FORMAT_V1_DEPRECATED = 'GRAPH_FORMAT_V1_DEPRECATED'
# build() got a history that ends with tool results, and no node of the graph
# takes the conversation: the results could reach no model.
HISTORY_NOT_CONNECTED = 'HISTORY_NOT_CONNECTED'
# build() got no message (and the chat input has no text of its own) while the
# chat input's message is wired to an llm's message, and the history is not a
# tool continuation: that llm would have nothing to answer.
MESSAGE_NOT_GIVEN = 'MESSAGE_NOT_GIVEN'
# A store node (its own graph or a subgraph's) and no key-value store backend
# given to build(..., store=...).
STORE_UNBOUND = 'STORE_UNBOUND'
# Validation errors version 1 build() did not block on (it dropped the edge,
# warned, or failed at run time); so is a malformed inner flow (GRAPH_INVALID
# with a path). A migrated version 1 graph still builds with them; its
# deprecation diagnostic lists them. A version 2 graph never does.
V1_TOLERATED_ERRORS = frozenset({
    'EDGE_UNKNOWN_NODE', 'UNKNOWN_PORT', 'PORT_TYPE_MISMATCH', 'REQUIRED_INPUT', 'CARDINALITY',
    'DUPLICATE_NODE_ID', 'DUPLICATE_EDGE_ID', 'SELF_LOOP', 'INNER_FLOW_MISSING', 'MCP_SERVER_COUNT',
})


# ─── Task Subagents Integration ─────────────────────────────────────────────
#
# ARCHITECTURE CHANGE (Option 1 stricter boundary):
# - magic-llm owns ALL subagent architecture (definitions, loader, registry,
#   binder, bundle, decorator, config, runtime safeguards)
# - magic-agents is PURE usage layer — no local subagents package
# - Subagent loading happens in NodeLLM where MagicLLM client is available
#
# Feature flag for application-level control:
# - ENABLE_TASK_SUBAGENTS (application-level, not repo-level)
# - Repo-level defaults are in magic_llm/agent/config.py
#
# Migration guide:
# - Import from magic_llm.agent: SubagentManifest, ManifestLoader, etc.
# - Use @subagent decorator from magic_llm.agent.decorator
# - Pass code_registry dict to client.load_subagents()
# - NO reset_depths import — handled by magic-llm internally
#

# Feature flag (application-level control)
ENABLE_TASK_SUBAGENTS: bool = False

def enable_task_subagents() -> None:
    """Enable task subagents feature at application level."""
    global ENABLE_TASK_SUBAGENTS
    ENABLE_TASK_SUBAGENTS = True
    logger.debug("Task subagents feature enabled")

def disable_task_subagents() -> None:
    """Disable task subagents feature at application level."""
    global ENABLE_TASK_SUBAGENTS
    ENABLE_TASK_SUBAGENTS = False
    logger.debug("Task subagents feature disabled")

def is_task_subagents_enabled() -> bool:
    """Check if task subagents feature is enabled at application level."""
    return ENABLE_TASK_SUBAGENTS

# Application-level code registry for @subagent decorator population
# NO global mutable state in magic-llm — this dict is passed explicitly
_code_registry: dict = {}

def get_code_registry() -> dict:
    """Get the application-level code registry for decorator population.
    
    This dict is populated by @subagent decorators and passed to
    MagicLLM.load_subagents() at execution time.
    
    NOTE: This is application-level state, NOT repo-level.
    magic-llm uses instance-scoped registry (no global state).
    """
    return _code_registry


def _assign_tool_handles(nodes: list[dict], edges: list[dict]) -> None:
    """Auto-generate unique targetHandle values for tool->LLM edges.

    For each edge where the source node is tool-capable (fetch with tool_mode=true,
    python_exec, mcp) and the target node is an LLM node, assigns a deterministic unique
    targetHandle: handle-tool-definition-0, handle-tool-definition-1, etc.

    Also sets sourceHandle to the source node's resolved output handle so that
    propagate_outputs() can correctly route tool outputs to LLM inputs.

    The counter is per-LLM-node, so each LLM node gets its own sequence.
    targetHandle is only auto-assigned when not already explicit.
    sourceHandle is ALWAYS overwritten for tool-capable edges (backend is authoritative).
    """
    node_map = {n['id']: n for n in nodes}
    tool_counters: dict[str, int] = {}  # LLM node ID -> counter

    for edge in edges:
        target_node = node_map.get(edge.get('target'))
        source_node = node_map.get(edge.get('source'))
        if not target_node or not source_node:
            continue
        # Targets: node types with a numbered TOOL input family (llm). The
        # source must be a tool provider in tool mode; node-mode python_exec
        # (code without tool_mode: true) is a graph step (see tool_edge_output).
        tool_family = tool_slot_family(target_node)
        tool_output = tool_edge_output(source_node, target_node)
        if tool_output is None:
            continue
        source_data = source_node.get('data', {})

        # Resolve the source node's output handle (data.handles renames it)
        # and backfill sourceHandle. Backend is authoritative: always overwrite.
        edge['sourceHandle'] = tool_output.resolve(source_data.get('handles', {}))

        # Only auto-assign targetHandle when not already explicit
        if not edge.get('targetHandle'):
            llm_id = edge['target']
            idx = tool_counters.get(llm_id, 0)
            # data.handles may rename the family prefix ('handle-tool-' by default);
            # generated names keep the rest ('definition-<n>').
            prefix = tool_family.resolve_prefix(target_node.get('data', {}).get('handles') or {})
            suffix = tool_family.generated_prefix[len(tool_family.prefix or ''):]
            occupied = {e.get('targetHandle') for e in edges if e.get('target') == llm_id}
            while f'{prefix}{suffix}{idx}' in occupied:
                idx += 1
            edge['targetHandle'] = f'{prefix}{suffix}{idx}'
            tool_counters[llm_id] = idx + 1


def create_node(node: dict, load_chat: Callable, debug: bool = False, deps: Optional[dict[str, Any]] = None) -> Any:
    """
    Factory method to create node instances.
    
    JSON is the source of truth - all node configuration comes from JSON.
    Handle names can be customized via data.handles in JSON.

    Args:
        node (dict): Node data from JSON.
        load_chat (Callable): Load chat function.
        debug (bool): Debug mode. Defaults to False.
        deps (Optional[dict[str, Any]]): Constructor dependency injection.
            A dict keyed by node ID. When a node ID matches, the value is
            unpacked as **kwargs into the node constructor. Defaults to None
            for backward compatibility.

    Returns:
        Any: Node instance.
    """
    node_type = node['type']
    definition = get_definition(node_type)
    if definition is None:
        error_msg = (
            f"Unsupported node type: {node_type}. "
            f"Available types: {sorted(node_types())}"
        )
        logger.error("create_node: %s (node_id=%s)", error_msg, node['id'])
        # Hard-fail: unknown node types must not silently become stubs.
        raise ValueError(error_msg)
    # The definition validates data with the type's config model (unknown
    # fields fail), moves data.handles to the constructor and builds the node.
    return definition.create(node, load_chat=load_chat, debug=debug, deps=deps)


async def execute_graph(
    graph: AgentFlowModel,
    id_chat: Optional[Union[int, str]] = None,
    id_thread: Optional[Union[int, str]] = None,
    id_user: Optional[Union[int, str]] = None,
    extras: Optional[dict[str, Any]] = None,
    flow_state: Optional[dict[str, Any]] = None,
    run_id: Optional[str] = None,   # Phase 0: execution tree identity
    parent_run_id: Optional[str] = None,  # Phase 0: parent run identity
    hooks: Optional[RuntimeConfig] = None,  # Phase 8.3: hook runtime config
    debug_callback=None,  # Phase 1: optional async callback for debug events
    lifecycle_events: bool = False,
    result: Optional[dict[str, Any]] = None,
) -> AsyncGenerator[ChatCompletionModel, None]:
    """
    Execute the agent flow graph asynchronously using reactive event-based model.
    
    This function uses the new reactive executor which enables automatic
    parallel execution of independent nodes based on graph topology.

    Args:
        graph (AgentFlowModel): Agent flow graph.
        id_chat (Optional[Union[int, str]]): Chat ID. Defaults to None.
        id_thread (Optional[Union[int, str]]): Thread ID. Defaults to None.
        id_user (Optional[Union[int, str]]): User ID. Defaults to None.
        extras (Optional[dict[str, Any]]): Client-provided contextual data. Defaults to None.
        flow_state (Optional[dict[str, Any]]): Per-flow volatile state (runtime-only). Defaults to None.
        run_id (Optional[str]): Phase 0 execution tree run identity. Defaults to None.
        parent_run_id (Optional[str]): Phase 0 parent run identity. Defaults to None.
        hooks (Optional[RuntimeConfig]): Phase 8.3 hook runtime config.
        lifecycle_events (bool): Also yield the run.* and node.* events (magic_agents.events). Defaults to False.
        result (Optional[dict]): Filled when the run ends: has_errors, failed_nodes, summary, node_errors.

    Yields:
        AsyncGenerator[ChatCompletionModel, None]: ChatCompletionModel results.
    """
    # Phase 8.3: Create hook registry from runtime config
    # Priority order:
    #   1. RuntimeConfig hooks (global + graph) — full priority
    #   2. AgentFlowModel.hooks (graph-level) — fallback
    #   3. No hooks — backward compatible
    if lifecycle_events:
        async with aclosing(_with_run_events(graph, run_id, result, lambda sink: _execute_graph(
                graph, id_chat, id_thread, id_user, extras, flow_state, run_id, parent_run_id, hooks,
                debug_callback, sink, True))) as events:
            async for event in events:
                yield event
        return
    async with aclosing(_execute_graph(graph, id_chat, id_thread, id_user, extras, flow_state, run_id,
                                       parent_run_id, hooks, debug_callback, result, False)) as events:
        async for event in events:
            yield event


async def _execute_graph(graph, id_chat, id_thread, id_user, extras, flow_state, run_id, parent_run_id, hooks,
                         debug_callback, result, node_events):
    _registry = None
    if hooks is not None and hooks.has_configured_hooks():
        _registry = hooks.create_registry()
        # Also register graph-level hooks from AgentFlowModel if present
        if graph.hooks is not None:
            _registry.register_graph(graph.hooks)
    elif graph.hooks is not None:
        from magic_agents.hooks.hook_registry import HookRegistry
        _registry = HookRegistry()
        _registry.register_graph(graph.hooks)

    async with aclosing(execute_graph_reactive(
        graph=graph,
        id_chat=id_chat,
        id_thread=id_thread,
        id_user=id_user,
        extras=extras,
        flow_state=flow_state,
        run_id=run_id,
        parent_run_id=parent_run_id,
        hooks=_registry,
        runtime_config=hooks,
        debug_callback=debug_callback,
        result=result,
        lifecycle_events=node_events,
    )) as events:
        async for result in events:
            yield result


async def _with_run_events(graph: AgentFlowModel, run_id: Optional[str], result: Optional[dict], run):
    """The run's events between ``run.started`` and its terminal ``run.*`` event (magic_agents.events)."""
    from magic_agents.events import timestamp
    from magic_agents.hooks.invocation_control import error_code
    result = {} if result is None else result
    started = time.monotonic()

    def ended(kind: str, **fields) -> dict:
        return {'type': kind, 'content': {'run_id': run_id, 'duration_ms': round((time.monotonic() - started) * 1000, 3),
                                          'timestamp': timestamp(), **fields}}

    yield {'type': 'run.started', 'content': {'run_id': run_id, 'graph_type': getattr(graph, 'type', None),
                                              'timestamp': timestamp()}}
    try:
        async with aclosing(run(result)) as events:
            async for event in events:
                yield event
    except asyncio.CancelledError as error:
        if asyncio.current_task().cancelling() == 0:
            # Stopped from inside (a node's work was cancelled), not by this run's consumer.
            yield ended('run.interrupted', error_type=type(error).__name__)
        raise
    except Exception as error:
        yield ended('run.failed', failed_nodes=list(result.get('failed_nodes') or []), error_type=type(error).__name__,
                    error_code=getattr(error, 'code', None) or error_code(error), error_message=str(error))
        raise
    if result.get('has_errors'):
        yield ended('run.failed', failed_nodes=list(result.get('failed_nodes') or []))
    elif result.get('interrupts'):
        # The run waits for answers (interrupts): it ends here, its record blocked.
        yield ended('run.interrupted', error_type='InterruptPending', interrupts=list(result['interrupts']))
    else:
        yield ended('run.completed')


def validate_graph(nodes: list[dict], edges: list[dict]) -> dict:
    """
    Validate the agent flow graph structure.
    
    Args:
        nodes (list[dict]): List of nodes in the graph.
        edges (list[dict]): List of edges in the graph.
    
    Returns:
        dict: Validation result with 'valid' (bool) and 'errors' (list) keys.
    """
    from magic_agents.util.fetch_template_validation import validate_fetch_templates
    errors = validate_fetch_templates(nodes)
    
    # Validation 1: Only ONE NodeUserInput (start node) is allowed. Named
    # inputs (data.input) are user_input nodes too, but not the chat input; a
    # graph of named inputs only needs no chat input.
    all_user_inputs = [node for node in nodes if node['type'] == ModelAgentFlowTypesModel.USER_INPUT]
    user_input_nodes = [node for node in all_user_inputs if (node.get('data') or {}).get('input') is None]
    if len(user_input_nodes) == 0 and all_user_inputs:
        logger.info("Validation passed: the graph starts from %d named input(s)", len(all_user_inputs))
    elif len(user_input_nodes) == 0:
        errors.append({
            "error_type": "GraphValidationError",
            "error_message": "Graph must contain exactly one USER_INPUT node (start node). Found: 0",
            "context": {"user_input_nodes_count": 0}
        })
    elif len(user_input_nodes) > 1:
        node_ids = [node['id'] for node in user_input_nodes]
        errors.append({
            "error_type": "GraphValidationError",
            "error_message": f"Graph must contain exactly one USER_INPUT node (start node). Found {len(user_input_nodes)} nodes.",
            "context": {
                "user_input_nodes_count": len(user_input_nodes),
                "node_ids": node_ids
            }
        })
    else:
        logger.info("Validation passed: Found single USER_INPUT node (id=%s)", user_input_nodes[0]['id'])
    
    # Validation 2: Check for duplicate edges (same source, target, and handles)
    edge_signatures = set()
    duplicate_edges = []
    
    for edge in edges:
        edge_signature = (
            edge.get('source'),
            edge.get('target'),
            edge.get('sourceHandle'),
            edge.get('targetHandle')
        )
        if edge_signature in edge_signatures:
            duplicate_edges.append({
                'edge_id': edge.get('id'),
                'source': edge.get('source'),
                'target': edge.get('target'),
                'sourceHandle': edge.get('sourceHandle'),
                'targetHandle': edge.get('targetHandle')
            })
        else:
            edge_signatures.add(edge_signature)
    
    if duplicate_edges:
        error_msg = "Found duplicate edges with same source, target, and handles"
        errors.append({
            "error_type": "GraphValidationError",
            "error_message": error_msg,
            "context": {
                "duplicate_edges": duplicate_edges,
                "duplicate_count": len(duplicate_edges)
            }
        })
    else:
        logger.info("Validation passed: No duplicate edges found (total edges: %d)", len(edges))
    
    # Validation 3: Edge connectivity — source and target nodes must exist
    node_ids = {node['id'] for node in nodes}
    for edge in edges:
        source = edge.get('source')
        target = edge.get('target')
        edge_id = edge.get('id', 'unknown')
        
        if source not in node_ids:
            errors.append({
                "error_type": "InvalidEdgeSource",
                "error_message": f"Edge '{edge_id}' references non-existent source node: '{source}'",
                "context": {"edge_id": edge_id, "source": source, "target": target}
            })
        
        if target not in node_ids:
            errors.append({
                "error_type": "InvalidEdgeTarget",
                "error_message": f"Edge '{edge_id}' references non-existent target node: '{target}'",
                "context": {"edge_id": edge_id, "source": source, "target": target}
            })
        
        if source == target:
            errors.append({
                "error_type": "SelfLoopEdge",
                "error_message": f"Edge '{edge_id}' creates a self-loop on node: '{source}'",
                "context": {"edge_id": edge_id, "node_id": source}
            })
    
    # Note: Multiple END nodes are allowed (no validation needed)
    end_nodes = [node for node in nodes if node['type'] == ModelAgentFlowTypesModel.END]
    logger.info("Graph contains %d END node(s) (multiple END nodes are allowed)", len(end_nodes))

    # Task 3.11: JSON NodeHook validation — type: "hook" nodes MUST have function_template
    hook_nodes = [node for node in nodes if node.get('type') == ModelAgentFlowTypesModel.HOOK]
    for hook_node in hook_nodes:
        node_id = hook_node.get('id', 'unknown')
        data = hook_node.get('data', {})
        if data.get('hook_mode') == 'messages':
            continue  # Built-in Hook binding is validated below, not Python.
        # function_template can be in data or at top level
        function_template = data.get('function_template') or hook_node.get('function_template')
        if not function_template:
            errors.append({
                "error_type": "HookValidationError",
                "error_message": f"Hook node '{node_id}' is missing required field 'function_template'.",
                "context": {"node_id": node_id, "missing_field": "function_template"}
            })

    # Task 3.11: EdgeHookConfig validation — hook_node_id must reference a valid node ID
    hook_node_ids = {n.get('id') for n in hook_nodes}
    enabled_edges_by_hook_node: dict[str, list[str]] = {}
    for edge in edges:
        edge_hooks = edge.get('hooks') or {}
        if isinstance(edge_hooks, dict):
            hook_node_ref = edge_hooks.get('hook_node_id')
            if hook_node_ref and hook_node_ref not in node_ids:
                edge_id = edge.get('id', 'unknown')
                errors.append({
                    "error_type": "HookValidationError",
                    "error_message": f"Edge '{edge_id}' references non-existent hook_node_id '{hook_node_ref}'.",
                    "context": {
                        "edge_id": edge_id,
                        "hook_node_id": hook_node_ref,
                        "valid_node_ids": list(node_ids),
                    }
                })
            elif hook_node_ref and hook_node_ref not in hook_node_ids:
                edge_id = edge.get('id', 'unknown')
                referenced_node = next(
                    (node for node in nodes if node.get('id') == hook_node_ref),
                    {},
                )
                errors.append({
                    "error_type": "HookValidationError",
                    "error_message": (
                        f"Edge '{edge_id}' hook_node_id '{hook_node_ref}' must "
                        "reference a node with type 'hook'."
                    ),
                    "context": {
                        "edge_id": edge_id,
                        "hook_node_id": hook_node_ref,
                        "referenced_node_type": referenced_node.get('type'),
                        "valid_hook_node_ids": sorted(hook_node_ids),
                    }
                })

            # Bind each NodeHook to one enabled edge so its scheduling dependency
            # and delivered context are unambiguous. The bound edge may still
            # traverse repeatedly in a loop graph. Disabled references do not
            # participate in this rule.
            if (
                hook_node_ref in hook_node_ids
                and edge_hooks.get('enabled', True) is not False
            ):
                edge_id = edge.get('id', 'unknown')
                enabled_edges_by_hook_node.setdefault(hook_node_ref, []).append(edge_id)

    for hook_node_id, edge_ids in enabled_edges_by_hook_node.items():
        if len(edge_ids) <= 1:
            continue

        errors.append({
            "error_type": "HookValidationError",
            "error_message": (
                f"Hook node '{hook_node_id}' is referenced by multiple enabled edges "
                f"({', '.join(edge_ids)}). A NodeHook may be referenced by at most "
                "one enabled edge."
            ),
            "context": {
                "hook_node_id": hook_node_id,
                "edge_ids": edge_ids,
                "enabled_edge_count": len(edge_ids),
                "max_enabled_edges": 1,
            }
        })
    
    errors.extend(validate_lifecycle_hooks(nodes, edges))

    return {
        "valid": len(errors) == 0,
        "errors": errors
    }


def _as_v2(agt_data: Any) -> tuple[Any, bool]:
    """The version 2 form of a graph, and whether it was migrated from version 1.

    This is the bridge for version 1 graphs and the only call site of
    ``migrate_v1_to_v2``. Removing version 1 support is removing this function
    and the ``migrated`` branches of build() (V1_TOLERATED_ERRORS, the
    deprecation diagnostic and ``keep_v1_handles``).
    """
    if is_v2(agt_data):
        return agt_data, False
    content = agt_data.get('content') if isinstance(agt_data, dict) else None
    if isinstance(agt_data, dict) and any(isinstance(part.get('hooks'), dict)
                                          for part in (agt_data, content) if isinstance(part, dict)):
        # Version 1 ignored a JSON "hooks" object (the migration drops it).
        logger.warning(
            "Graph-level hooks cannot be set from JSON. "
            "Use type: 'hook' nodes or EdgeHookConfig instead. "
            "The 'hooks' key in agent data will be ignored."
        )
    return migrate_v1_to_v2(agt_data), True


def _is_continuation(history_messages: Any) -> bool:
    """Whether a history ends with tool results: the caller continues after running tool calls."""
    return (isinstance(history_messages, list) and bool(history_messages)
            and isinstance(history_messages[-1], dict) and history_messages[-1].get('role') == 'tool')


def _takes_conversation(spec: Any) -> bool:
    """Whether a node of the graph takes its conversation: a chat node (its base is
    the conversation), or an edge from the chat input's ``history`` output."""
    nodes = [node for node in spec.get('nodes', []) if isinstance(node, dict)]
    if any(node.get('type') == ModelAgentFlowTypesModel.CHAT for node in nodes):
        return True
    chat_inputs = {node.get('id') for node in nodes if node.get('type') == ModelAgentFlowTypesModel.USER_INPUT
                   and (node.get('data') or {}).get('input') is None}
    return any(isinstance(edge, dict) and edge.get('source') in chat_inputs and edge.get('sourceHandle') == 'history'
               for edge in spec.get('edges', []))


def _llms_needing_message(spec: Any) -> list[str]:
    """The llm nodes whose ``message`` input is wired from the chat input's ``message`` output."""
    nodes = [node for node in spec.get('nodes', []) if isinstance(node, dict)]
    chat_inputs = {node.get('id') for node in nodes if node.get('type') == ModelAgentFlowTypesModel.USER_INPUT
                   and (node.get('data') or {}).get('input') is None}
    llms = {node.get('id') for node in nodes if node.get('type') == ModelAgentFlowTypesModel.LLM}
    return sorted({edge.get('target') for edge in spec.get('edges', []) if isinstance(edge, dict)
                   and edge.get('source') in chat_inputs and edge.get('sourceHandle') == 'message'
                   and edge.get('target') in llms and edge.get('targetHandle') == 'message'})


def _conventional_text(spec: Any) -> str:
    """The text of the graph's own (chat) user_input node, for build() without a message."""
    for node in spec.get('nodes', []) if isinstance(spec, dict) else []:
        data = node.get('data') or {}
        if node.get('type') == ModelAgentFlowTypesModel.USER_INPUT and data.get('input') is None:
            text = data.get('text')
            return text if isinstance(text, str) else ''
    return ''


def build(agt_data, message: Optional[str] = None, images: list[str] = None, load_chat=None,
          extras: Optional[dict[str, Any]] = None, history_messages: Optional[list[dict[str, Any]]] = None,
          deps: Optional[dict[str, Any]] = None, _node_path: tuple[str, ...] = (),
          files: Optional[list[Any]] = None, *, inputs: Optional[dict[str, Any]] = None,
          clients: Optional[dict[str, Any]] = None, graphs: Optional[Callable[..., Any]] = None,
          store: Any = None) -> AgentFlowModel:
    """Build a runnable graph from graph JSON version 2.

    A graph without ``schema_version`` is version 1: it is migrated with
    ``migrate_v1_to_v2`` first (see ``_as_v2``) and the built graph's contract
    report carries one ``GRAPH_FORMAT_V1_DEPRECATED`` diagnostic.

    The spec is validated before anything is constructed; any error raises
    ``GraphValidationError`` listing every error (see magic_agents.spec.validate).

    Args:
        agt_data: The graph (``{"schema_version": 2, "nodes": [...], "edges": [...]}``).
        message: The chat message the graph's user_input node emits; None keeps
            that node's own ``text``. None when that node has no text, its message is
            wired to an llm's message and the history is not a tool continuation is
            ``MESSAGE_NOT_GIVEN``.
        images, files, extras: The chat input's images, files and client extras.
        load_chat: Deprecated (backend-authoritative history).
        history_messages: The conversation before this turn. The chat input emits it on
            its ``history`` port (an llm has it when that port, or a chat node, is wired
            to its ``chat`` input) and the graph's chat nodes take it as their base;
            subgraphs get only what their inner node's ``history`` input carries. A
            history ending with tool results on a graph where no node takes it is
            ``HISTORY_NOT_CONNECTED``.
        deps: Constructor dependencies keyed by node id (or scoped path tuple).
        inputs: Values of the graph's named inputs (``user_input`` nodes with
            ``data.input``), by name.
        clients: Bindings of the graph's model roles (``client`` nodes with
            ``data.ref``), by role; see magic_agents.spec.bindings.ClientBinding.
        graphs: The saved graphs ``inner`` nodes reference (``data.ref``): a
            callable ``(ref, revision) -> graph`` (revision None when the node
            gives none), called once per reference at build time, recursively;
            see magic_agents.spec.refs (DirectoryGraphResolver, prefetch_graphs).
        store: The key-value store backend of the graph's ``store`` nodes, subgraphs
            included (magic_agents.kv_store.KeyValueStore). A graph with a store node
            and no backend is ``STORE_UNBOUND``.

    Returns:
        AgentFlowModel: the built graph.
    """
    spec, migrated = _as_v2(agt_data)
    errors, expansion = validate_with_refs(spec, inputs={} if inputs is None else inputs,
                                           clients={} if clients is None else clients, graphs=graphs)
    spec = expansion.spec

    def bridged(error) -> bool:
        # Version 1 graphs (the top-level graph, or a saved one an inner node loaded) keep the errors version 1 tolerated.
        path = tuple(error.get('path') or ())
        in_v1 = migrated or any(path[:len(saved)] == saved for saved in expansion.migrated_paths)
        return in_v1 and (error['code'] in V1_TOLERATED_ERRORS or (error['code'] == 'GRAPH_INVALID' and path))

    tolerated = [error for error in errors if bridged(error)]
    blocking = [error for error in errors if error not in tolerated]
    if not blocking and _is_continuation(history_messages) and not _takes_conversation(spec):
        blocking.append({
            'code': HISTORY_NOT_CONNECTED, 'path': [],
            'message': ("The history ends with tool results (a caller-run tool continuation), but no node of the "
                        "graph takes the conversation: connect the chat input's 'history' output to the llm's "
                        "'chat' input, or use a chat node."),
        })
    if (not blocking and message is None and not _conventional_text(spec) and not _is_continuation(history_messages)
            and (needing := _llms_needing_message(spec))):
        blocking.append({
            'code': MESSAGE_NOT_GIVEN, 'path': [],
            'message': (f"build() got no message, and the chat input's message is wired to the message of llm "
                        f"node(s) {needing}: pass message=..., or continue a tool call with a history that ends "
                        f"with tool results."),
        })
    if blocking:
        raise GraphValidationError(blocking)
    graph = lower_spec(spec, inputs=inputs, clients=clients, keep_v1_handles=migrated)
    from magic_agents.util.coordination_validation import require_valid_coordination
    # Coordination scopes are checked before clients are constructed or credentials resolved.
    require_valid_coordination(graph, invocation=True)
    if message is None:
        message = _conventional_text(spec)
    agt = _build_internal(graph, message, images, load_chat, extras, history_messages, deps, _node_path, files,
                          store=store)
    if migrated:
        notice = ("This graph is graph JSON version 1 (no schema_version); build() migrated it with "
                  "migrate_v1_to_v2. Save the migrated graph; version 1 will stop being accepted.")
        if tolerated:
            notice += (f" As version 2 it has {len(tolerated)} error(s) that block build: "
                       + '; '.join(f"[{error['code']}] {error['message']}" for error in tolerated))
        logger.warning(notice)
        agt._contract_report.add_diagnostic({
            'code': GRAPH_FORMAT_V1_DEPRECATED,
            'error_type': GRAPH_FORMAT_V1_DEPRECATED,
            'severity': 'warning' if tolerated else 'info',
            'error_message': notice,
            'v2_errors': tolerated,
        })
    for path in sorted(expansion.migrated_paths):
        agt._contract_report.add_diagnostic({
            'code': GRAPH_FORMAT_V1_DEPRECATED,
            'error_type': GRAPH_FORMAT_V1_DEPRECATED,
            'severity': 'info',
            'error_message': (f"The saved graph inner node '{'/'.join(path)}' references is graph JSON version 1; "
                              f"build() migrated it with migrate_v1_to_v2. Save the migrated graph."),
            'node_path': list(path),
        })
    return agt


def _build_internal(agt_data: dict, message: str, images: list[str] = None, load_chat=None,
                    extras: Optional[dict[str, Any]] = None,
                    history_messages: Optional[list[dict[str, Any]]] = None,
                    deps: Optional[dict[str, Any]] = None, _node_path: tuple[str, ...] = (),
                    files: Optional[list[Any]] = None, store: Any = None) -> AgentFlowModel:
    """Construct the graph from its lowered form (magic_agents.spec.lower: internal
    handles, numbered tool slots, bound clients). Inner flows arrive lowered too.

    CRITICAL FIX: Ensures all edges have unique edge.id for fan-in tracking.
    Edge IDs are assigned before tracker construction.
    """
    # NOTE: Subagent loading moved to NodeLLM.process() where MagicLLM client
    # is available. magic-llm's load_subagents() is async and requires a client.
    # Feature flag checked at execution time via is_task_subagents_enabled().

    # Work on a private copy: the build rewrites nodes and edges in place, and callers
    # reuse definitions (for example once per inner tool invocation).
    agt_data = copy.deepcopy(agt_data)
    # {{env.*}} is resolved only in connection settings; see resolve_connection_placeholders.
    if 'nodes' in agt_data:
        agt_data['nodes'] = resolve_connection_placeholders(agt_data['nodes'])

    from magic_agents.skills import validate_skills_topology
    skills_sources = validate_skills_topology(agt_data['nodes'], agt_data['edges'])

    # Validate the graph structure before building
    validation_result = validate_graph(agt_data['nodes'], agt_data['edges'])
    
    # Store validation errors for later (will be set on model after creation)
    validation_errors = None
    if not validation_result['valid']:
        validation_errors = validation_result['errors']
        logger.error("Graph validation failed with %d error(s)", len(validation_errors))
        for err in validation_errors:
            logger.error("  - %s: %s", err['error_type'], err['error_message'])
    
    # Filter out edges with invalid source/target or self-loops before sort_edges to prevent crashes
    node_ids = {node['id'] for node in agt_data['nodes']}
    valid_edges = [
        e for e in agt_data['edges']
        if e.get('source') in node_ids
        and e.get('target') in node_ids
        and e.get('source') != e.get('target')  # Reject self-loops
    ]
    if len(valid_edges) != len(agt_data['edges']):
        dropped = len(agt_data['edges']) - len(valid_edges)
        logger.warning("Dropped %d edge(s) with invalid references (missing source/target or self-loop)", dropped)
        agt_data['edges'] = valid_edges
    
    # Auto-generate unique targetHandle values for tool->LLM edges
    _assign_tool_handles(agt_data['nodes'], agt_data['edges'])
    
    # CRITICAL: Ensure ALL edges have unique edge.id for fan-in tracking
    # This is the P0 fix - edge.id is the primary key for NodeInputTracker
    for edge in agt_data['edges']:
        if 'id' not in edge or not edge['id']:
            edge['id'] = uuid.uuid4().hex

    # Port types of the authored edges (registry), before build adds its own
    # void and END edges. A version 2 graph with a mismatch never gets here;
    # a version 1 graph keeps the warnings version 1 gave it.
    port_type_warnings = port_type_diagnostics(agt_data['nodes'], agt_data['edges'])

    agt_data['edges'] = sort_edges(agt_data['edges'])
    
    void_id = uuid.uuid4().hex
    agt_data['nodes'].append({'type': ModelAgentFlowTypesModel.VOID, 'id': void_id})
    
    # Prepare graph data
    for edge in agt_data['edges']:
        edge.setdefault('targetHandle', HANDLE_VOID)
        if edge['targetHandle'] == HANDLE_VOID:
            edge['target'] = void_id
    
    for node in agt_data['nodes']:
        if node['type'] == ModelAgentFlowTypesModel.USER_INPUT and (node.get('data') or {}).get('input') is not None:
            continue  # a named input emits the value spec lowering gave it
        if node['type'] in [ModelAgentFlowTypesModel.USER_INPUT, ModelAgentFlowTypesModel.CHAT]:
            node['data'] = node.get('data', {})
            node['data']['text' if node['type'] == ModelAgentFlowTypesModel.USER_INPUT else 'message'] = message
            if node['type'] == ModelAgentFlowTypesModel.USER_INPUT:
                node['data']['images'] = images
                if files is not None:
                    node['data']['files'] = copy.deepcopy(files)
                # Pass extras to UserInput node if provided
                if extras is not None:
                    node['data']['extras'] = extras
            # The graph's conversation: its chat input emits it on ``history``
            # (an llm has it when that port, or a chat node, is wired to its
            # chat input) and its chat nodes take it as their base. Subgraphs
            # are built without it: an inner node gives its subgraph what its
            # own history input carries.
            if history_messages is not None:
                node['data']['history_messages'] = history_messages
        elif node['type'] == ModelAgentFlowTypesModel.END:
            # END edges also get unique ID. Honor a renamed output (data.handles),
            # which NodeEND emits on; a mismatch would hold END until the timeout.
            # These edges are added after the HANDLE_VOID defaulting above, so
            # set it here too; without it the void node receives inputs[None].
            end_handles = (node.get('data') or {}).get('handles') or {}
            agt_data['edges'].append({
                "id": uuid.uuid4().hex,
                "source": node['id'],
                "target": void_id,
                "sourceHandle": end_handles.get('output', end_handles.get('end', NodeEND.DEFAULT_OUTPUT_HANDLE)),
                "targetHandle": HANDLE_VOID,
            })
    
    # Tuple dependency keys identify scoped nodes without assuming globally
    # unique IDs. Legacy string keys remain supported for direct callers.
    local_deps = dict(deps or {})
    for node in agt_data['nodes']:
        if node['type'] in (ModelAgentFlowTypesModel.MEMORY, ModelAgentFlowTypesModel.CHAT):
            path = (*_node_path, node['id'])
            node_deps = dict(local_deps.get(path, local_deps.get(node['id'], {})))
            if _node_path:
                # JSON Pointer escaping distinguishes IDs containing '/' or '~'.
                scope = '/' + '/'.join(part.replace('~', '~0').replace('/', '~1') for part in path)
                node_deps.setdefault('scope_node_id', scope)
            local_deps[node['id']] = node_deps
        elif node['type'] == ModelAgentFlowTypesModel.LLM:
            # A dependency for a root LLM must not authorize an inner node with the same id.
            local_deps[node['id']] = dict(local_deps.get((*_node_path, node['id']), {}))
        elif node['type'] == ModelAgentFlowTypesModel.STORE:
            if store is None:
                raise GraphValidationError([{
                    'code': STORE_UNBOUND, 'path': list(_node_path), 'node_id': node['id'],
                    'message': (f"Store node '{node['id']}' needs a key-value store backend: "
                                f"build(..., store=...) (magic_agents.kv_store)."),
                }])
            node_deps = dict(local_deps.get((*_node_path, node['id']), local_deps.get(node['id'], {})))
            node_deps.setdefault('store_backend', store)
            local_deps[node['id']] = node_deps

    nodes: Dict[str, Any] = {
        node['id']: create_node(node, load_chat, agt_data.get('debug', False), deps=local_deps) for node in agt_data['nodes']
    }
    
    from magic_agents.hooks.messages_hook import bind_messages_hooks
    bind_messages_hooks(nodes)

    from magic_agents.skills import merge_skill_bundles
    for consumer_id, source_ids in skills_sources.items():
        nodes[consumer_id]._skills_source_node_ids = source_ids
        nodes[consumer_id]._skills_source_node_id = source_ids[0] if len(source_ids) == 1 else None
        # Consumer-local conflicts/bounds are static and fail before execution.
        merge_skill_bundles(tuple(nodes[source]._bundle for source in source_ids))

    # Real invocation controls instantiate fresh configured processors per call.
    for definition in agt_data['nodes']:
        prototype = nodes[definition['id']]
        private_definition = copy.deepcopy(definition)
        def invocation_factory(_definition=private_definition):
            fresh = create_node(copy.deepcopy(_definition), load_chat, agt_data.get('debug', False), deps=local_deps)
            hook_id = getattr(nodes[_definition['id']], '_messages_hook_id', None)
            if hook_id is not None:
                nodes[hook_id].bind_target(fresh)
            if _definition['id'] in skills_sources:
                sources = skills_sources[_definition['id']]
                fresh._skills_source_node_ids = sources
                fresh._skills_source_node_id = sources[0] if len(sources) == 1 else None
            if isinstance(fresh, NodeInner) and fresh.magic_flow:
                fresh.inner_graph = _build_internal(copy.deepcopy(fresh.magic_flow), message="", load_chat=load_chat,
                    extras=None, history_messages=None, deps=deps, _node_path=(*_node_path, fresh.node_id),
                    store=store)
            return fresh
        prototype._invocation_factory = invocation_factory

    # Build inner graphs for NodeInner nodes
    for node_id, node_instance in nodes.items():
        if isinstance(node_instance, NodeInner):
            # Skip if magic_flow is missing or empty
            if not node_instance.magic_flow:
                logger.warning(
                    "NodeInner '%s' has no magic_flow — inner graph will not be built. "
                    "Execution will yield a ConfigurationError.",
                    node_id,
                )
                continue
            
            # Validate magic_flow has required keys before building
            if not isinstance(node_instance.magic_flow, dict):
                logger.warning(
                    "NodeInner '%s' magic_flow is not a dict (type=%s) — inner graph will not be built.",
                    node_id,
                    type(node_instance.magic_flow).__name__,
                )
                continue
            
            required_keys = {'nodes', 'edges'}
            child_definition = node_instance.magic_flow
            if isinstance(child_definition.get('content'), dict):
                child_definition = child_definition['content']
            missing_keys = required_keys - set(child_definition.keys())
            if missing_keys:
                logger.warning(
                    "NodeInner '%s' magic_flow is malformed — missing required keys: %s. "
                    "Execution will yield a ConfigurationError.",
                    node_id,
                    sorted(missing_keys),
                )
                continue
            
            # Build the inner graph from the magic_flow dict
            inner_graph = _build_internal(
                node_instance.magic_flow,
                message="",  # Will be overridden by the input at runtime
                images=None,
                load_chat=load_chat,
                extras=None,  # Child flow starts with isolated extras (will be set at runtime)
                history_messages=None,  # the inner node's history input, at run time
                deps=deps,
                _node_path=(*_node_path, node_id),
                store=store,
            )
            # Set the built graph on the NodeInner instance
            node_instance.inner_graph = inner_graph
            if node_instance.tool_mode:
                # Capture the build context, not mutable execution state. Each
                # tool invocation gets fresh nodes, including nested graphs.
                definition = copy.deepcopy(node_instance.magic_flow)
                path = (*_node_path, node_id)
                def build_tool_graph(arguments, tool_extras, *, named=None, history=None, _definition=definition,
                                     _path=path):
                    """A fresh child graph for one call: the chat input gets the arguments, each
                    named input its value in ``named`` (else its default), and the conversation
                    is ``history`` (the inner node's history input; none when not connected)."""
                    child = _build_internal(
                        copy.deepcopy(_definition), message="", images=None, load_chat=load_chat,
                        extras=tool_extras, history_messages=None,
                        deps=deps, _node_path=_path, store=store,
                    )
                    set_subgraph_conversation(child, history)
                    for child_node in child.nodes.values():
                        if getattr(child_node, 'node_type', None) != ModelAgentFlowTypesModel.USER_INPUT:
                            continue
                        name = getattr(child_node, '_input_name', None)
                        if name is not None:
                            if named and name in named:
                                child_node._value = _copy_value(named[name], getattr(child_node, '_input_port', None))
                            continue
                        child_node._text = copy.deepcopy(arguments)
                        child_node._extras = copy.deepcopy(tool_extras)
                    return child
                node_instance._tool_graph_factory = build_tool_graph
    
    # Convert edges to EdgeNodeModel for validation
    edge_models = [EdgeNodeModel(**e) for e in agt_data['edges']]
    
    # Run conditional-specific validation (after nodes are created)
    conditional_errors = ConditionalEdgeValidator.validate(nodes, edge_models)
    if conditional_errors:
        if validation_errors is None:
            validation_errors = []
        validation_errors.extend(conditional_errors)
        
        # Log warnings separately from errors
        for err in conditional_errors:
            if err.get('severity') == 'warning':
                logger.warning("Conditional validation warning: %s", err['error_message'])
            else:
                logger.error("Conditional validation error: %s", err['error_message'])
    
    # Run edge handle validation (clean-break: reject legacy handles)
    handle_errors = validate_edge_handles(nodes, edge_models)
    if handle_errors:
        if validation_errors is None:
            validation_errors = []
        validation_errors.extend(handle_errors)
        
        # Log handle validation errors
        for err in handle_errors:
            if err.get('severity') == 'warning':
                logger.warning("Handle validation warning: %s", err['error_message'])
            else:
                logger.error("Handle validation error: %s", err['error_message'])
    
    agt_data['nodes'] = nodes
    agt = AgentFlowModel(**agt_data)
    
    # Set validation errors on model (private attribute)
    if validation_errors:
        agt._validation_errors = validation_errors
    
    # NEW (Phase 3): Run full contract validation chain and attach report
    # Use contract_config.mode to drive validation behavior (shadow + warn default)
    mode = agt.contract_config.mode
    
    # Skip validation entirely if mode is "off" (rollback path)
    if mode == "off":
        contract_report = GraphContractReport(
            mode=mode,
            edge_count=len(agt.edges),
            node_count=len(agt.nodes),
            diagnostics=[],  # No diagnostics when off
        )
        agt._contract_report = contract_report
        logger.debug("Contract validation disabled (mode=off)")
    else:
        # Run full validation chain
        contract_diagnostics = run_all_validations(agt, mode=mode)
        contract_diagnostics.extend(port_type_warnings)
        
        # Create and attach GraphContractReport
        contract_report = GraphContractReport(
            mode=mode,
            edge_count=len(agt.edges),
            node_count=len(agt.nodes),
            diagnostics=contract_diagnostics,
        )
        agt._contract_report = contract_report
        
        # In warn mode: surface diagnostics as warnings
        if mode == "warn":
            for diag in contract_diagnostics:
                severity = diag.get('severity', 'warning')
                if severity == 'error':
                    # In warn mode, errors become warnings (shadow + warn combined)
                    logger.warning("Contract validation: %s", diag.get('error_message', str(diag)))
                elif severity == 'warning':
                    logger.warning("Contract validation: %s", diag.get('error_message', str(diag)))
                elif severity == 'info':
                    logger.debug("Contract info: %s", diag.get('error_message', str(diag)))
        
        # In shadow mode: diagnostics computed but not surfaced
        # (attached to report only, no logging)
    
    return agt


async def run_agent(
    graph: Union[dict, AgentFlowModel],
    id_chat: Optional[Union[int, str]] = None,
    id_thread: Optional[Union[int, str]] = None,
    id_user: Optional[Union[int, str]] = None,
    extras: Optional[dict[str, Any]] = None,
    hooks: Optional[RuntimeConfig] = None,
    debug_callback=None,  # Phase 1: optional async callback for debug events
    deps: Optional[dict[str, Any]] = None,  # Phase 5: dependency injection
    lifecycle_events: bool = False,
    resume: Optional[dict[str, Any]] = None,
) -> AsyncGenerator[Dict[str, Any], None]:
    """
    Run the agent flow and yield dictionary runtime events as they are generated.

    Args:
        graph (Union[dict, AgentFlowModel]): Agent flow graph. Can be a raw dict
            (built internally if deps are provided) or a pre-built AgentFlowModel.
        id_chat (Optional[Union[int, str]]): Chat ID. Defaults to None.
        id_thread (Optional[Union[int, str]]): Thread ID. Defaults to None.
        id_user (Optional[Union[int, str]]): User ID. Defaults to None.
        extras (Optional[dict[str, Any]]): Client-provided contextual data. Defaults to None.
        hooks (Optional[RuntimeConfig]): Optional hook runtime config for global hooks.
        debug_callback: Optional async callback for debug events (Phase 1).
        deps (Optional[dict[str, Any]]): Constructor dependency injection dict
            keyed by node ID. Forwarded to build() when graph is a raw dict.
            Ignored when graph is a pre-built AgentFlowModel. Defaults to None.
        lifecycle_events (bool): Also yield ``run.started`` first, ``node.started`` /
            ``node.completed`` / ``node.failed`` / ``node.skipped`` as nodes run, and
            ``run.completed`` / ``run.failed`` / ``run.interrupted`` last. Defaults to False.
        resume (Optional[dict]): Answers to the interrupts of the record being continued,
            ``{interrupt_id: answer}``. Needs ``hooks`` with ``execution_restore`` (the record);
            same as ``RuntimeConfig(execution_resume=...)``. docs/wiki/RESUMABLE_RUNS.md.

    Yields:
        AsyncGenerator[Dict[str, Any], None]: Dict events with a ``type`` key, each one of
            the types ``magic_agents.events.RUN_EVENTS`` declares (docs/wiki/RUN_EVENTS.md).
            Streaming ChatCompletionModel chunks are nested under
            ``event["content"]`` when ``event["type"] == "content"``.
    """
    if resume is not None:
        from magic_agents.execution.interrupts import InterruptError
        if hooks is None or getattr(hooks, 'execution_restore', None) is None:
            raise InterruptError('interrupt_resume_requires_record',
                                 'Answers continue a recorded run: pass its record as hooks.execution_restore')
        import copy as _copy
        hooks = _copy.copy(hooks)
        hooks.execution_resume = dict(resume)

    # Phase 5: Auto-build from raw dict when deps are provided
    if deps is not None and isinstance(graph, dict):
        from magic_agents.agt_flow import build

        # Extract existing message from graph's UserInput node data.text
        # to preserve graph-defined runtime input semantics (per user clarification).
        # build() at line 751 overwrites data.text with the message param,
        # so we must pass the graph's own value instead of an empty string.
        msg = ""
        nodes = graph.get("nodes", [])
        # Handle nested {'content': {...}} wrapper (build() normalizes this too)
        if not nodes and 'content' in graph and isinstance(graph.get('content'), dict):
            nodes = graph['content'].get('nodes', [])
        for node in nodes:
            if node.get('type') == ModelAgentFlowTypesModel.USER_INPUT:
                msg = node.get('data', {}).get('text', "")
                break

        graph = build(graph, message=msg, deps=deps)
    elif deps is not None:
        logger.warning(
            "run_agent: deps provided but graph is already a built "
            "AgentFlowModel — deps are ignored."
        )

    async with aclosing(execute_graph(
        graph=graph,
        id_chat=id_chat,
        id_thread=id_thread,
        id_user=id_user,
        extras=extras,
        hooks=hooks,
        debug_callback=debug_callback,
        lifecycle_events=lifecycle_events,
    )) as events:
        async for result in events:
            yield result
