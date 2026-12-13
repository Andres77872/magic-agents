"""Runtime connections. A stable edge ID distinguishes inputs on fan-in.

The graph JSON adapter resolves public port names to the handles used by
the dispatcher. A hook binding references the node to invoke on traversal.
"""
import uuid
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class EdgeHookConfig(BaseModel):
    """Configuration for edge-level hooks.

    Attached to EdgeNodeModel.hooks field. Defines a NodeHook that
    can be invoked when output propagates through this edge.

    Attributes:
        hook_node_id: NodeHook node ID to invoke when edge is traversed.
        timeout_override: Optional timeout override in seconds.
        enabled: Whether this hook is active (default: True).
    """
    model_config = ConfigDict(extra='forbid')

    hook_node_id: Optional[str] = Field(
        default=None,
        description="NodeHook node ID to invoke when edge is traversed"
    )
    timeout_override: Optional[int] = Field(
        default=None,
        description="Timeout override in seconds"
    )
    enabled: bool = Field(
        default=True,
        description="Whether this hook is active"
    )


class EdgeNodeModel(BaseModel):
    """
    Edge connection model between nodes.

    Attributes:
        id: Unique edge identifier (UUID by default). Required for edge-level
            tracking in NodeInputTracker. Preserved through serialization.
        source: Source node ID
        target: Target node ID (optional for special cases like VOID)
        sourceHandle: Output handle on source node
        targetHandle: Input handle on target node
        sourcePort: Optional stable port identity (authoritative when present)
        targetPort: Optional stable port identity (authoritative when present)
        hooks: Optional EdgeHookConfig for edge-level hook configuration.
    """
    # Unique ID per edge instance - critical for fan-in tracking
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    source: str
    target: Optional[str] = None
    sourceHandle: Optional[str] = None
    targetHandle: Optional[str] = None
    # Internal port identities used by the executor
    sourcePort: Optional[str] = None
    targetPort: Optional[str] = None
    # Phase 8.2: Edge-level hook configuration
    hooks: Optional[EdgeHookConfig] = Field(
        default=None,
        description="Optional edge-level hook configuration"
    )
