from typing import Optional, Any

from pydantic import BaseModel, Field, ConfigDict

from magic_agents.models.factory.Nodes.NodePolicy import NodePolicy


_CONSTANTS = None


def _registry_constants():
    """``{constant: node type}``, recomputed when a node type is registered."""
    global _CONSTANTS
    if _CONSTANTS is None:
        # Imported here: the registry loads the node modules, which import this module.
        from magic_agents.registry import registry
        from magic_agents.registry.views import DerivedMapping
        _CONSTANTS = DerivedMapping(registry.constants)
    return _CONSTANTS


class _NodeTypeConstants(type):
    """Reads the type constants from the node registry (``NodeDefinition.constant_name``)."""

    def __getattr__(cls, name):
        if name.startswith('_'):
            raise AttributeError(name)
        try:
            return _registry_constants()[name]
        except KeyError:
            raise AttributeError(f"No registered node type has the constant '{name}'") from None

    def __dir__(cls):
        return sorted(set(super().__dir__()) | set(_registry_constants()))


class ModelAgentFlowTypesModel(metaclass=_NodeTypeConstants):
    """Node type names by constant, e.g. ``ModelAgentFlowTypesModel.LLM == 'llm'``.

    Each registered node type adds one (``TOOL`` names ``node_tool``); see
    ``magic_agents.registry``. ``magic_agents.registry.node_types()`` lists them.
    """


class BaseNodeModel(BaseModel):
    """
    Base model for all node types.
    Backend-authoritative validation: rejects unknown fields to enforce strict JSON contract.
    Frontend must sync TypeScript interfaces to Pydantic models.
    """
    model_config = ConfigDict(extra='forbid')  # Reject unknown fields - backend authoritative
    
    position: Optional[dict[str, int]] = {'x': 0, 'y': 0}
    extra_data: Optional[dict[str, Any]] = Field(default_factory=dict)
    # Timeout, retry and failure handling (NodePolicy.py); node types that cannot
    # take one are refused by graph validation (POLICY_UNSUPPORTED).
    policy: Optional[NodePolicy] = None
