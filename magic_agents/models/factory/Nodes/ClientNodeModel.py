from typing import Optional, Literal

from pydantic import model_validator

from magic_agents.models.factory.Nodes.BaseNodeModel import BaseNodeModel


class ClientNodeModel(BaseNodeModel):
    """
    Client node model - accepts various field names from JSON.
    The JSON definition is the source of truth.
    """
    engine: Optional[str] = None  # Allow any engine string, not just predefined ones
    provider: Optional[str] = None  # alias for engine
    api_info: Optional[dict | str] = None
    config: Optional[dict | str] = None  # alias for api_info
    credentials: Optional[dict | str] = None  # alias for api_info
    model: Optional[str] = None
    model_name: Optional[str] = None  # alias for model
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

    @model_validator(mode='after')
    def resolve_aliases(self):
        """Resolve fields from alternative names (JSON-first approach)."""
        if self.engine is None and self.provider is not None:
            self.engine = self.provider
        if self.api_info is None:
            if self.config is not None:
                self.api_info = self.config
            elif self.credentials is not None:
                self.api_info = self.credentials
        if self.model is None and self.model_name is not None:
            self.model = self.model_name
        return self
