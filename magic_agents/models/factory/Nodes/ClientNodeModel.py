from typing import Optional, Literal

from pydantic import model_validator

from magic_agents.models.factory.Nodes.BaseNodeModel import BaseNodeModel


class ClientNodeModel(BaseNodeModel):
    """Provider configuration or the name of a model role."""
    engine: Optional[str] = None  # Allow any engine string, not just predefined ones
    api_info: Optional[dict | str] = None
    model: Optional[str] = None
    endpoint: Optional[Literal['chat_completions', 'responses']] = None
    # A model role (graph JSON version 2): build(..., clients={ref: binding})
    # replaces the node's config with the binding. Nothing else may be set.
    ref: Optional[str] = None

    @model_validator(mode='after')
    def validate_ref(self):
        if self.ref is None:
            return self
        if not isinstance(self.ref, str) or not self.ref.strip():
            raise ValueError('ref must be a non-empty role name')
        others = sorted(name for name in self.model_fields_set if name != 'ref')
        if others:
            raise ValueError(f"A client with ref '{self.ref}' takes its settings from the role binding; "
                             f"remove {others}")
        return self
