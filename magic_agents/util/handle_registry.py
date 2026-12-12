"""
Canonical Handle Registry - Maps node types to their valid handles.

This registry is used by graph validation to reject non-canonical handle names
in edge sourceHandle and targetHandle fields. Legacy handles like handle_generated_end
are explicitly rejected.

The registry defines:
- CANONICAL_OUTPUT_HANDLES: Output handles per node type (original)
- CANONICAL_INPUT_HANDLES: Input handles per node type (Phase 1)
- PORT_CARDINALITY: Fan-in cardinality metadata per input port (Phase 2)

Individual node instances may override handles via data.handles in JSON, which
is validated separately after node instantiation.
"""
from typing import Dict, FrozenSet, List, Literal, Mapping, Sequence, Set
from dataclasses import dataclass

from magic_agents.models.factory.Nodes import ModelAgentFlowTypesModel
from magic_agents.registry import registry
from magic_agents.registry.views import DerivedMapping, DerivedSequence


@dataclass
class CardinalityInfo:
    """
    Cardinality metadata for a port (Phase 2).
    
    Defines fan-in semantics for input ports:
    - cardinality: "one" (exclusive) or "many" (multi-compatible)
    - exclusive: True means max one incoming edge
    - merge_policy: How to handle multiple inputs when cardinality="many"
    
    Defaults: implicit cardinality treated as "ambiguous" in warn mode.
    """
    cardinality: Literal["one", "many", "ambiguous"] = "ambiguous"
    exclusive: bool = True  # True = max one edge, False = multi-compatible
    merge_policy: Literal["first-wins", "collect", "merge"] = "first-wins"
    multi_compatible: bool = False  # True = explicit multi-compatibility declaration


def _output_handles() -> Dict[str, FrozenSet[str]]:
    return {
        definition.type: frozenset(port.handle for port in definition.all_outputs())
        for definition in registry.definitions()
    }


def _input_handles() -> Dict[str, FrozenSet[str]]:
    return {
        definition.type: frozenset(port.handle for port in definition.all_inputs())
        for definition in registry.definitions()
    }


def _cardinality(port) -> CardinalityInfo:
    if port.cardinality == 'many':
        return CardinalityInfo(cardinality="many", exclusive=False,
                               merge_policy=port.merge_policy or "first-wins", multi_compatible=True)
    return CardinalityInfo(cardinality="one", exclusive=True)


def _port_cardinality() -> Dict[str, Dict[str, CardinalityInfo]]:
    return {
        definition.type: {
            port.handle: _cardinality(port)
            for port in definition.all_inputs() if port.cardinality is not None
        }
        for definition in registry.definitions()
    }


# The three tables below are computed from the node registry
# (magic_agents.registry): each node type's declared ports, in every mode.
# They are read-only and recompute when a node type is registered.

# Canonical output handles per node type (defaults, not including overrides)
# These are the handles nodes emit by default. Custom handles via data.handles
# are validated against the actual node instance after creation.
CANONICAL_OUTPUT_HANDLES: Mapping[str, FrozenSet[str]] = DerivedMapping(_output_handles)

# Canonical input handles per node type: the handles nodes consume as inputs.
# Port families (llm tool slots, parser variables, conditional context inputs,
# python_exec handler keys) are not listed; see DYNAMIC_HANDLE_PATTERNS.
CANONICAL_INPUT_HANDLES: Mapping[str, FrozenSet[str]] = DerivedMapping(_input_handles)

# Port cardinality metadata: fan-in semantics of the input ports that declare
# a cardinality ('one' is exclusive; 'many' is multi-compatible and carries
# its merge policy). Ports without a declaration default to
# CardinalityInfo(cardinality="ambiguous") in get_port_cardinality().
PORT_CARDINALITY: Mapping[str, Mapping[str, CardinalityInfo]] = DerivedMapping(_port_cardinality)



def get_port_cardinality(node_type: str, handle: str, node_instance=None) -> CardinalityInfo:
    """
    Get cardinality metadata for a port.
    
    NEW function (Phase 2) - returns CardinalityInfo for fan-in validation.
    
    Args:
        node_type: Node type key
        handle: Input handle name
        
    Returns:
        CardinalityInfo for the port, or default ambiguous if not declared
    """
    node_cardinality = PORT_CARDINALITY.get(node_type, {})
    # An input the node collects from every edge (an inner node's TOOL inputs).
    if handle in (getattr(node_instance, 'collected_inputs', None) or ()):
        return CardinalityInfo(cardinality="many", exclusive=False, merge_policy="collect", multi_compatible=True)
    if node_type == ModelAgentFlowTypesModel.LLM and node_instance is not None:
        if handle == getattr(node_instance, 'INPUT_HANDLER_SKILLS', None):
            return node_cardinality['handle-skills']
        tool_prefix = getattr(node_instance, 'INPUT_TOOL_PREFIX', '')
        if tool_prefix and handle.startswith(tool_prefix):
            return node_cardinality['handle-tool-definition']
    if handle in node_cardinality:
        return node_cardinality[handle]
    # Check for dynamic pattern match (handle-tool-definition-0 matches handle-tool-definition)
    for pattern in DYNAMIC_HANDLE_PATTERNS:
        if handle.startswith(pattern.rstrip('-').rstrip('_')):
            # Check if base pattern exists
            base_handle = pattern.rstrip('-').rstrip('_')
            if base_handle in node_cardinality:
                return node_cardinality[base_handle]
    # Default: ambiguous cardinality
    return CardinalityInfo(cardinality="ambiguous", exclusive=False, multi_compatible=False)


def is_multi_compatible_port(node_type: str, handle: str) -> bool:
    """
    Check if a port explicitly declares multi-compatibility for fan-in.
    
    NEW function (Phase 2) - determines if mixed-type fan-in is allowed.
    
    Args:
        node_type: Node type key
        handle: Input handle name
        
    Returns:
        True if port is explicitly multi-compatible
    """
    cardinality = get_port_cardinality(node_type, handle)
    return cardinality.multi_compatible

# Legacy handles that must be rejected (clean-break policy)
LEGACY_REJECTED_HANDLES: Set[str] = {
    'handle_generated_end',
}

def _dynamic_handle_patterns() -> List[str]:
    patterns = set()
    for definition in registry.definitions():
        for family in (*definition.all_input_families(), *definition.all_output_families()):
            patterns.update(p for p in (family.prefix, family.generated_prefix) if p)
    # Longest first, so the most specific prefix is tried first.
    return sorted(patterns, key=lambda pattern: (-len(pattern), pattern))


# Handle patterns that are dynamically generated and should pass validation.
# These are the prefixes of the registry's port families: the llm tool slots
# ('handle-tool-', and 'handle-tool-definition-' that build() assigns) and the
# parser template variables ('handle_parser_input_'). Longest first.
DYNAMIC_HANDLE_PATTERNS: Sequence[str] = DerivedSequence(_dynamic_handle_patterns)


def is_dynamic_handle(handle: str) -> bool:
    """Check if a handle matches a dynamic pattern.
    
    Dynamic handles are auto-generated at runtime and should pass validation
    even if not in the canonical list.
    
    Args:
        handle: Handle name to check
        
    Returns:
        True if handle matches a dynamic pattern
    """
    for pattern in DYNAMIC_HANDLE_PATTERNS:
        if handle.startswith(pattern):
            return True
    return False


def is_legacy_rejected_handle(handle: str) -> bool:
    """Check if a handle is a legacy handle that must be rejected.
    
    Args:
        handle: Handle name to check
        
    Returns:
        True if handle is a legacy rejected handle
    """
    return handle in LEGACY_REJECTED_HANDLES


def get_canonical_output_handles(node_type: str) -> Set[str]:
    """Get canonical output handles for a node type.
    
    Args:
        node_type: Canonical node type key
        
    Returns:
        Set of canonical output handle names, or empty set if unknown type
    """
    return CANONICAL_OUTPUT_HANDLES.get(node_type, set())


def get_canonical_input_handles(node_type: str) -> Set[str]:
    """Get canonical input handles for a node type.
    
    Args:
        node_type: Canonical node type key
        
    Returns:
        Set of canonical input handle names, or empty set if unknown type
    """
    return CANONICAL_INPUT_HANDLES.get(node_type, set())


def is_valid_source_handle(
    source_handle: str,
    source_node_type: str,
    source_node_instance_handles: Set[str] = None
) -> tuple[bool, str]:
    """Validate if a source handle is valid for a node type.
    
    Validation rules:
    1. Legacy rejected handles always fail (handle_generated_end)
    2. Dynamic pattern handles pass (handle-tool-definition-*, handle_parser_input_*)
    3. If node instance handles provided, check against instance handles
    4. Otherwise check against canonical handles for the node type
    5. Conditional nodes: check against declared output_handles or skip
    
    Args:
        source_handle: The sourceHandle from an edge
        source_node_type: The canonical type key of the source node
        source_node_instance_handles: Actual output handles from node instance (optional)
        
    Returns:
        Tuple of (is_valid, reason)
    """
    # Rule 1: Reject legacy handles
    if is_legacy_rejected_handle(source_handle):
        return False, f"Legacy handle '{source_handle}' is rejected. Use canonical handles instead."
    
    # Rule 2: Dynamic pattern handles pass
    if is_dynamic_handle(source_handle):
        return True, "Dynamic pattern handle"
    
    # Rule 3: Check against instance handles if provided
    if source_node_instance_handles is not None:
        if source_handle in source_node_instance_handles:
            return True, "Valid instance handle"
        # For conditional nodes, if output_handles not declared, we can't validate
        if source_node_type == ModelAgentFlowTypesModel.CONDITIONAL:
            if not source_node_instance_handles:
                return True, "Conditional without declared output_handles"
        return False, f"Handle '{source_handle}' not in node's output handles: {list(source_node_instance_handles)}"
    
    # Rule 4: Check against canonical handles
    canonical_handles = get_canonical_output_handles(source_node_type)
    
    # Special case: Conditional nodes have dynamic handles
    if source_node_type == ModelAgentFlowTypesModel.CONDITIONAL:
        # Conditionals emit whatever handle the condition evaluates to
        # Without output_handles declaration, we can't validate statically
        return True, "Conditional dynamic output"
    
    # Special case: Parser nodes accept arbitrary template inputs
    # But for OUTPUT (sourceHandle), they only emit handle_parser_output
    # However, template inputs like handle_parser_input_0 are handled above via dynamic patterns
    
    # Special case: void nodes don't emit
    if source_node_type == ModelAgentFlowTypesModel.VOID:
        return False, f"Void nodes do not emit outputs. Handle '{source_handle}' is invalid."
    
    # Check canonical handles
    if source_handle in canonical_handles:
        return True, "Canonical handle"
    
    # Not in canonical handles and not a dynamic pattern
    return False, (
        f"Handle '{source_handle}' is not valid for node type '{source_node_type}'. "
        f"Valid handles: {list(canonical_handles)}"
    )


def is_valid_target_handle(
    target_handle: str,
    target_node_type: str,
    target_node_instance_handles: Set[str] = None,
    mode: str = "warn"
) -> tuple[bool, str]:
    """Validate if a target handle is valid for a node type.
    
    NEW function (Phase 1) - parallel to is_valid_source_handle() for input side.
    
    Validation rules:
    1. Dynamic pattern handles pass (handle-tool-definition-*, handle_parser_input_*)
    2. If node instance handles provided, check against instance handles
    3. Check against canonical input handles for the node type
    4. VOID nodes: no target validation (sink node)
    5. Legacy synthesis: unknown handles pass with warning in shadow/warn mode
    
    Args:
        target_handle: The targetHandle from an edge
        target_node_type: The canonical type key of the target node
        target_node_instance_handles: Actual input handles from node instance (optional)
        mode: Validation mode ("shadow", "warn", "strict") - affects legacy synthesis
        
    Returns:
        Tuple of (is_valid, reason)
    """
    # Rule 1: Dynamic pattern handles pass
    if is_dynamic_handle(target_handle):
        return True, "Dynamic pattern handle"

    # Conditional nodes support documented custom merge input handles in addition
    # to the primary handle_input port. Runtime merges all populated inputs.
    if target_node_type == ModelAgentFlowTypesModel.CONDITIONAL and target_handle:
        return True, "Conditional custom merge input handle"
    
    # Rule 2: Check against instance handles if provided
    if target_node_instance_handles is not None:
        if target_handle in target_node_instance_handles:
            return True, "Valid instance input handle"
        return False, f"Handle '{target_handle}' not in node's input handles: {list(target_node_instance_handles)}"
    
    # Rule 3: Check against canonical input handles
    canonical_handles = get_canonical_input_handles(target_node_type)
    
    # Rule 4: VOID nodes accept anything (sink node, no validation)
    if target_node_type == ModelAgentFlowTypesModel.VOID:
        return True, "Void sink node - accepts any handle"
    
    # Check canonical handles
    if target_handle in canonical_handles:
        return True, "Canonical input handle"

    # A port family whose names the graph chooses (parser variables,
    # python_exec handler keys...) takes the name as written.
    from magic_agents.registry import get_definition
    definition = get_definition(target_node_type)
    if definition is not None and any(family.derived_from is None and family.matches(target_handle, None)
                                      for family in definition.all_input_families()):
        return True, "Port family member"
    
    # Rule 5: Legacy synthesis - unknown handles pass with warning in shadow/warn mode
    # In strict mode, this would be False (deferred to follow-up)
    if mode in ("shadow", "warn"):
        return True, f"Opaque/legacy handle (not in registry for {target_node_type})"
    
    # Strict mode (deferred): reject unknown handles
    return False, (
        f"Handle '{target_handle}' is not valid input for node type '{target_node_type}'. "
        f"Valid input handles: {list(canonical_handles)}"
    )


def resolve_handle_to_port(handle: str, node_type: str, direction: str) -> str:
    """
    Resolve a handle string to internal port identity.
    
    NEW function (Phase 1) - placeholder for alias resolution.
    
    For shadow/warn mode: handle resolves to itself (identity passthrough).
    Future: map handle aliases to canonical port identifiers (P2 deferred).
    
    Args:
        handle: Handle name to resolve
        node_type: Node type for context
        direction: "input" or "output"
        
    Returns:
        Resolved port identifier (currently returns handle itself)
    """
    # Phase 1: Identity passthrough - handle resolves to itself
    # Phase 2 (deferred): Map handle aliases to canonical port IDs
    return handle


def get_node_output_handles_from_instance(node_instance) -> Set[str]:
    """Extract output handles from a node instance.
    
    Scans the node instance for OUTPUT_HANDLE attributes and returns them.
    This handles nodes with multiple output handles (like NodeLLM).
    
    Args:
        node_instance: A Node subclass instance
        
    Returns:
        Set of output handle names from the instance
    """
    handles: Set[str] = set()
    
    # Check common output handle attribute patterns
    for attr_name in dir(node_instance):
        # Look for OUTPUT_HANDLE attributes
        if 'OUTPUT_HANDLE' in attr_name.upper() or 'OUTPUT' in attr_name.upper():
            attr_value = getattr(node_instance, attr_name, None)
            if isinstance(attr_value, str) and attr_value:
                handles.add(attr_value)
    
    # Also check node.outputs keys (populated after execution, but useful for validation)
    if hasattr(node_instance, 'outputs') and isinstance(node_instance.outputs, dict):
        handles.update(node_instance.outputs.keys())
    
    # For conditionals, check output_handles declaration
    if hasattr(node_instance, 'output_handles') and node_instance.output_handles:
        handles.update(node_instance.output_handles)
    
    return handles


def get_node_input_handles_from_instance(node_instance) -> Set[str]:
    """
    Extract input handles from a node instance.
    
    NEW function (Phase 1) - parallel to get_node_output_handles_from_instance.
    
    Scans the node instance for input handle patterns.
    
    Args:
        node_instance: A Node subclass instance
        
    Returns:
        Set of input handle names from the instance
    """
    handles: Set[str] = set()
    
    # Check common input handle attribute patterns
    for attr_name in dir(node_instance):
        if 'INPUT_HANDLE' in attr_name.upper() or 'INPUT' in attr_name.upper():
            attr_value = getattr(node_instance, attr_name, None)
            if isinstance(attr_value, str) and attr_value:
                handles.add(attr_value)
    
    # Also check node.inputs keys (populated at runtime)
    if hasattr(node_instance, 'inputs') and isinstance(node_instance.inputs, dict):
        handles.update(node_instance.inputs.keys())
    
    return handles
