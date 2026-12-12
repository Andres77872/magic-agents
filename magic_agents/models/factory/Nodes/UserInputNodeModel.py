from typing import Optional, Any

from pydantic import field_validator, model_validator

from magic_agents.models.factory.Nodes.BaseNodeModel import BaseNodeModel


class UserInputNodeModel(BaseNodeModel):
    """
    UserInput node model - accepts various field names from JSON.
    The JSON definition is the source of truth.
    
    Session management aligned with backend thread persistence contract.
    """
    template: Optional[str] = None
    text: Optional[str] = None
    content: Optional[str] = None
    message: Optional[str] = None
    files: Optional[list[Any]] = None
    images: Optional[list[Any]] = None
    extras: Optional[dict[str, Any]] = None  # Client-provided contextual data
    
    # Session configuration for thread persistence
    session_id: Optional[str] = None  # External thread/conversation ID (reuse from backend)
    session_required: bool = False  # If True, enforce session presence (auto-create fallback)

    # A named graph input (graph JSON version 2): the node emits the value the
    # caller passes as ``build(..., inputs={input: value})`` on its ``value``
    # port, typed ``port``. ``required`` defaults to true unless ``default`` is set.
    input: Optional[str] = None
    port: Optional[str] = None
    required: Optional[bool] = None
    default: Any = None
    # What the input is for: shown by editors and, when the graph is a custom
    # node used as a tool, the description of its tool parameter.
    description: Optional[str] = None
    # Set by build() from the caller's inputs or the default; not authored.
    value: Any = None
    # The graph's conversation before this turn, emitted on the chat input's
    # ``history`` port: build(..., history_messages=...) for the top graph, the
    # inner node's ``history`` input for a subgraph. Set by build(); not authored.
    history_messages: Optional[list[Any]] = None

    @field_validator('files', 'images', mode='before')
    @classmethod
    def normalize_media_lists(cls, value):
        """Accept legacy scalar media values as one-item lists."""
        if value is None or isinstance(value, list):
            return value
        return [value]

    @model_validator(mode='after')
    def validate_named_input(self):
        named = ('port', 'required', 'default', 'description')
        if self.input is None:
            if any(key in self.model_fields_set for key in named):
                raise ValueError("port, required, default and description declare a named graph input and need 'input'")
            return self
        if not isinstance(self.input, str) or not self.input.strip():
            raise ValueError("input must be a non-empty name")
        if not isinstance(self.port, str) or not self.port.strip():
            raise ValueError(f"Named input '{self.input}' needs its port type in 'port' (for example TEXT or JSON)")
        if self.required is None:
            self.required = 'default' not in self.model_fields_set
        elif self.required and 'default' in self.model_fields_set:
            raise ValueError(f"Named input '{self.input}' is required, so it cannot have a default")
        return self

    @property
    def is_named_input(self) -> bool:
        return self.input is not None

    @model_validator(mode='after')
    def resolve_text_content(self):
        """Resolve text from 'text', 'content', or 'message' field (JSON-first approach)."""
        if self.text is None:
            if self.content is not None:
                self.text = self.content
            elif self.message is not None:
                self.text = self.message
        return self
