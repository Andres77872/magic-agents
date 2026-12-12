"""Validate lifecycle bindings and declared child capabilities before execution.

This uses raw graph definitions so API imports receive the same scope rules as
the editor. It does not instantiate nodes or execute Hook templates.
"""
from magic_agents.registry import PortType, get_definition, registry
from magic_agents.registry.views import DerivedMapping, DerivedSet


LIFECYCLE_EVENTS = frozenset({"onStart", "onDeliver", "onError", "onFinish", "onCancel"})

# The tables below are computed from the node registry. EXECUTABLE_TYPES: node
# types a lifecycle Hook may target (NodeDefinition.hook_target).
EXECUTABLE_TYPES = DerivedSet(lambda: frozenset(
    definition.type for definition in registry.definitions() if definition.hook_target))

# Input aliases follow node constructor precedence (Port.rename). Output
# aliases must never make an output port look like a permitted child-call input.
INPUT_ALIASES = DerivedMapping(lambda: {
    definition.type: {port.handle: port.rename for port in definition.all_inputs() if port.rename}
    for definition in registry.definitions() if any(port.rename for port in definition.all_inputs())
})
# Inputs that override an execution setting (Port.setting), not data.
CONFIG_INPUTS = DerivedMapping(lambda: {
    definition.type: frozenset(port.handle for port in definition.all_inputs() if port.setting)
    for definition in registry.definitions() if any(port.setting for port in definition.all_inputs())
})
# Inputs that take a live resource: a model client (MODEL ports).
RESOURCE_INPUTS = DerivedMapping(lambda: {
    definition.type: frozenset(port.handle for port in definition.all_inputs() if port.port == PortType.MODEL)
    for definition in registry.definitions()
    if any(port.port == PortType.MODEL for port in definition.all_inputs())
})


def _data(node):
    value = node.get("data")
    return value if isinstance(value, dict) else node


def _handles(node):
    value = _data(node).get("handles")
    return value if isinstance(value, dict) else {}


def _resolve(node, port):
    """The handle the node uses for ``port``: its first string rename, else the default."""
    return port.resolve(_handles(node), strings_only=True)


def child_call_target_error(node, handle):
    """Return a reason for resource/config/output ports, allowing real data inputs."""
    kind = node.get("type")
    definition = get_definition(kind)
    if definition is None or not definition.hook_target or definition.child_call == "resource":
        return "Child calls require an executable data node, not a Hook, annotation, or Client resource."
    if definition.child_call == "orchestration":
        return "Child calls cannot execute Loop orchestration directly; use an Inner Flow containing the Loop."
    if not isinstance(handle, str) or not handle.strip():
        return "Child calls require an explicit target data input handle."
    inputs = definition.all_inputs()
    forbidden = [port for port in inputs if port.setting or port.port == PortType.MODEL]
    if handle in {_resolve(node, port) for port in forbidden}:
        return "Child calls cannot target Client, Tool, or execution-setting inputs."
    if any(port.port == PortType.TOOL and handle == port.handle for port in inputs):
        return "Child calls cannot target Tool definition inputs."
    for family in definition.all_input_families():
        if family.port != PortType.TOOL:
            continue
        tool_prefix = family.resolve_prefix(_handles(node))
        if isinstance(tool_prefix, str) and tool_prefix and handle.startswith(tool_prefix):
            return "Child calls cannot target Tool definition inputs."
    # Nodes that read caller-chosen input names as operation data (parser
    # variables, conditional context, python_exec handler keys in code mode).
    # A name alone (for example 'provider') is not a live-resource semantic port.
    if any(family.any_name for family in definition.ports_for(_data(node)).input_families):
        return None
    if handle in {_resolve(node, port) for port in inputs}:
        return None
    return f"'{handle}' is not a data input of node type '{kind}'."


def _is_orchestration(node_type):
    definition = get_definition(node_type)
    return definition is not None and definition.child_call == "orchestration"


def validate_lifecycle_hooks(nodes, edges):
    """Return structured graph errors; legacy observers retain their own checks."""
    from magic_agents.hooks.messages_hook import messages_hook_bindings, MessagesHookBindingError
    from magic_agents.hooks.target_binding import hook_target_ids
    by_id = {node.get("id"): node for node in nodes}
    enabled = {}
    errors = []

    def error(message, **context):
        errors.append({"error_type": "HookValidationError", "error_message": message,
                       "context": context})

    try:
        messages_hook_bindings(nodes, edges)
    except MessagesHookBindingError as exc:
        error(str(exc))

    for edge in edges:
        binding = edge.get("hooks")
        if isinstance(binding, dict) and binding.get("enabled", True) is not False:
            enabled.setdefault(binding.get("hook_node_id"), []).append(edge)
    for node in nodes:
        if node.get("type") != "hook":
            continue
        node_id, data = node.get("id"), _data(node)
        if data.get('hook_mode') == 'messages':
            continue
        if data.get('hook_mode', 'python') != 'python' or data.get('messaging_by_target') is not None:
            error('Invalid Hook mode or mixed Messages configuration.', node_id=node_id)
        event = data.get("lifecycle_event")
        try:
            targets = hook_target_ids(data)
        except ValueError as exc:
            error(str(exc), node_id=node_id)
            targets = ()
        valid_event = isinstance(event, str) and event in LIFECYCLE_EVENTS
        if event is not None and not valid_event:
            error(f"Hook '{node_id}' has an invalid lifecycle_event.", node_id=node_id, field="lifecycle_event")
        policy = data.get("failure_policy", "preserve")
        if policy not in ("preserve", "fail"):
            error(f"Hook '{node_id}' failure_policy must be preserve or fail.", node_id=node_id, field="failure_policy")
        if targets:
            if event is None:
                error(f"Hook '{node_id}' needs a lifecycle_event to bind target nodes.", node_id=node_id)
            for target in targets:
                if target not in by_id or by_id[target].get('type') not in EXECUTABLE_TYPES:
                    error(f"Hook '{node_id}' target '{target}' must reference an executable non-Hook node.", node_id=node_id, target_node_id=target)
                if _is_orchestration(by_id.get(target, {}).get('type')) and valid_event and event != 'onDeliver':
                    error(f"Hook '{node_id}' cannot target Loop orchestration with {event}; use onDeliver or target a node inside the Loop.", node_id=node_id, target_node_id=target)
            if enabled.get(node_id):
                error(f"Hook '{node_id}' cannot combine node scope with an enabled connection binding.", node_id=node_id, edge_ids=[item.get('id') for item in enabled[node_id]])
        elif event is not None and not enabled.get(node_id):
            error(f"Lifecycle Hook '{node_id}' needs a target node or an enabled connection binding.", node_id=node_id)

        if not targets and valid_event:
            for binding in enabled.get(node_id, []):
                destination = by_id.get(binding.get("target"), {})
                origin = by_id.get(binding.get("source"), {})
                if _is_orchestration(destination.get("type")) and event != "onDeliver":
                    error(f"Hook '{node_id}' cannot intercept Loop orchestration with {event}; use onDeliver or target a node inside the Loop.",
                          node_id=node_id, edge_id=binding.get("id"), field="lifecycle_event")
                if origin.get("type") == "node_tool" and destination.get("type") == "llm":
                    prefix = _handles(destination).get("tool_prefix", "handle-tool-")
                    handle = binding.get("targetHandle") or ""
                    if isinstance(prefix, str) and prefix and handle.startswith(prefix):
                        error(f"Hook '{node_id}' cannot control a Client Tool operation executed outside this server; use node scope to prepare its schema.",
                              node_id=node_id, edge_id=binding.get("id"), field="lifecycle_event")

        child_handle = _handles(node).get("child_call", "handle-child-call")
        for edge in edges:
            if edge.get("source") != node_id or edge.get("sourceHandle") not in (child_handle, "handle-child-call"):
                continue
            edge_id = edge.get("id")
            if not valid_event or edge.get("sourceHandle") != child_handle:
                error(f"Edge '{edge_id}' requires the configured Child call output of a lifecycle Hook.",
                      node_id=node_id, edge_id=edge_id)
                continue
            destination = by_id.get(edge.get("target"))
            reason = child_call_target_error(destination, edge.get("targetHandle")) if destination else "Child call target node does not exist."
            if reason:
                error(f"Edge '{edge_id}': {reason}", edge_id=edge_id, node_id=node_id,
                      target=edge.get("target"), targetHandle=edge.get("targetHandle"))
    return errors
